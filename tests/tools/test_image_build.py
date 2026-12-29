# Copyright (c) Alibaba, Inc. and its affiliates.
"""Exercise the image entry point without running Docker or publishing tags."""
import io
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[2]


class ImageBuildTest(unittest.TestCase):

    def build(self, image_type, *extra, probe=None):
        script = str(ROOT / 'docker/build_image.py')
        argv = [
            script, '--image_type', image_type, '--modelscope_version',
            '1.41.0', '--modelscope_branch', 'release/1.41', *extra
        ]
        builds = {}
        pushes = []

        def docker(cmd, check, **kwargs):
            self.assertEqual(cmd[0], 'docker')
            if probe is not None and kwargs.get('capture_output'):
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=probe.get(cmd[1], ''))
            if cmd[1] == 'build':
                tag = cmd[cmd.index('-t') + 1]
                self.assertNotIn(tag, builds)
                builds[tag] = Path('Dockerfile').read_text()
            elif cmd[1] == 'push':
                self.assertNotIn(cmd[2], pushes)
                pushes.append(cmd[2])
            return mock.Mock(returncode=0)

        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, DOCKER_REGISTRY='local/ms'), \
                mock.patch.object(sys, 'argv', argv), \
                mock.patch('subprocess.run', side_effect=docker), \
                redirect_stdout(io.StringIO()):
            Path(tmp, 'docker').symlink_to(ROOT / 'docker', True)
            try:
                os.chdir(tmp)
                runpy.run_path(script)
            finally:
                os.chdir(cwd)
        self.assertTrue(set(builds).issubset(pushes))
        return builds

    @unittest.skipUnless(shutil.which('bash'), 'Workflow uses bash')
    def test_dispatch_versions_cannot_be_overridden(self):
        workflow = ROOT / '.github/workflows/docker-image.yml'
        config = yaml.load(workflow.read_text(), Loader=yaml.BaseLoader)
        inputs = config['on']['workflow_dispatch']['inputs']
        step = config['jobs']['build']['steps'][-1]
        env = {}
        for field, value in [('image_type', 'stable'),
                             ('swift_branch', 'v4.6.2'),
                             ('ms_agent_version', '1.7.2')]:
            self.assertIn(field, inputs)
            self.assertEqual(step['env'][field.upper()],
                             '${{ inputs.' + field + ' }}')
            env[field.upper()] = value

        # Capture the arguments instead of starting a build.
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, '.bashrc').write_text('python() { echo "$@"; }\n')

            def dispatch(extra):
                return subprocess.run(
                    [shutil.which('bash'), '-c', step['run']],
                    cwd=tmp,
                    env=dict(env, HOME=tmp, PATH=tmp, OTHER_PARAMS=extra),
                    capture_output=True,
                    text=True)

            result = dispatch('--vllm_version 0.27.1')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('--swift_branch v4.6.2', result.stdout)
            self.assertIn('--ms_agent_version 1.7.2', result.stdout)
            self.assertIn('--vllm_version 0.27.1', result.stdout)
            for extra in ('--swift_branch main', '--ms_agent_version=1.7.0'):
                self.assertNotEqual(dispatch(extra).returncode, 0)

    def test_cpu_and_gpu_parents(self):
        base = self.build('base')
        cpu, gpu = base
        self.assertTrue(cpu.endswith('-cpu-base'))
        self.assertIn('ARG BASE_IMAGE=ubuntu:22.04', base[cpu])
        self.assertIn('ARG BASE_IMAGE=nvidia/cuda:', base[gpu])
        self.assertEqual(self.build('base_cpu'), {cpu: base[cpu]})
        stable = self.build('stable', '--torch_version', '2.13.0',
                            '--ms_agent_version', '1.7.2')
        cpu_file, gpu_file = stable.values()
        self.assertTrue(cpu_file.startswith(f'FROM {cpu}\n'))
        self.assertTrue(gpu_file.startswith('FROM nvidia/cuda:'))
        self.assertIn('gradio>=6,<7', gpu_file)
        self.assertIn('setuptools>=80,<81', gpu_file)
        self.assertIn('Unexpected CUDA in CPU image', cpu_file)
        for content in (cpu_file, gpu_file):
            self.assertIn('ARG MS_AGENT_VERSION=1.7.2', content)
            self.assertNotIn('ms-agent[webui]', content)
            self.assertNotIn('uv pip install', content)

    def test_stable_resolves_swift_before_sdk_and_agent(self):
        cpu, gpu = self.build('stable', '--swift_branch', 'v4.6.2',
                              '--ms_agent_version', '1.7.2').values()
        for doc, numpy in [(cpu, 'numpy>=2.0,<2.6'), (gpu, 'numpy>=2.0,<2.4')]:
            self.assertIn('git clone -b v4.6.2 ', doc)
            swift = doc.index("pip install --no-cache-dir '.[eval]' "
                              "'numpy<2' 'ms-vlmeval!=0.0.20'")
            sdk = doc.index(f"pip install '.[framework,datasets]' '{numpy}'")
            agent = doc.index('"ms-agent==$MS_AGENT_VERSION"')
            self.assertLess(swift, sdk)
            self.assertLess(sdk, agent)
            self.assertLess(agent, doc.index('ms-agent tui --help'))
            self.assertIn('modelscope[framework,datasets]==$sdk_version', doc)
            self.assertIn(f"'mcp==2.1.1' '{numpy}'", doc)
        self.assertNotIn('vllm==', cpu)
        self.assertIn('vllm==0.27.1', gpu)

    def test_stable_uses_the_selected_versions(self):
        images = self.build('stable', '--swift_branch', 'release/4.6',
                            '--ms_agent_version', '1.8.0rc1')
        for content in images.values():
            self.assertIn('git clone -b release/4.6 ', content)
            self.assertIn('ARG MS_AGENT_VERSION=1.8.0rc1', content)
            self.assertNotIn('--mount=type=bind', content)

    def test_stable_requires_an_exact_agent_version(self):
        for args in ((), ('--ms_agent_version',
                          'latest'), ('--ms_agent_version', '>=1.7'),
                     ('--ms_agent_wheel', 'ms_agent-1.7.0-py3-none-any.whl')):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                self.build('stable', *args)

    def test_agent_upgrade_is_stable_only(self):
        for content in self.build('old').values():
            self.assertNotIn('ms-agent', content)
            self.assertNotIn('MS_AGENT_VERSION', content)
        latest, = self.build('latest').values()
        self.assertIn('pip install .[eval]', latest)
        self.assertIn('ARG INSTALL_MS_DEPS=False', latest)
        self.assertIn('ARG MS_AGENT_VERSION=\n', latest)
        self.assertNotIn('.[framework,datasets]', latest)
        upstream = 'pip install ms-agent -U --no-dependencies'
        self.assertEqual(latest.count(upstream), 1)
        self.assertLess(
            latest.index(upstream), latest.index('rm -fr /tmp/ms-swift'))
        self.assertIn('gradio<5.33', latest)
        self.assertNotIn('numpy>=2.0,<2.6', latest)
        for target in ('base', 'base_cpu', 'old', 'amd', 'latest', 'ascend'):
            with self.subTest(target=target), redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                self.build(target, '--ms_agent_version', '1.7.2')

    def test_amd_tag_uses_distribution_and_rocm_sdk_versions(self):
        probe = {
            'run': ('{"ubuntu":"22.04","python":"3.14.10",'
                    '"torch":"2.14.0+rocm10.1.0","torch_hip":"7.16.26385"}'),
            'history': ('LABEL org.opencontainers.image.version=0.36.0\n'
                        'ARG ROCM_SDK_VERSION=10.1.0\n'
                        'LABEL org.opencontainers.image.version=22.04')
        }
        args = ('amd', '--base_image_tag', 'v0.36.0')
        tag, = self.build(*args, probe=probe)
        self.assertEqual(
            tag,
            'local/ms:ubuntu22.04-rocm10.1.0-py314-torch2.14.0-1.41.0-test')

        # The vLLM version label cannot stand in for a missing OS release.
        without_os = dict(probe, run='{"python":"3.14","torch":"2.14.0"}')
        with self.assertRaises(RuntimeError):
            self.build(*args, probe=without_os)

        # HIP has its own version and cannot stand in for a missing SDK.
        probe['history'] = ''
        with self.assertRaises(RuntimeError):
            self.build(*args, probe=probe)

    def test_amd_legacy_rocm_version(self):
        probe = {
            'run': '{"ubuntu":"22.04","python":"3.12","torch":"2.12.0"}',
            'history': 'ARG ROCM_VERSION=7.2.3'
        }
        tag, = self.build('amd', '--base_image_tag', 'v0.28.0', probe=probe)
        self.assertIn('ubuntu22.04-rocm7.2.3-py312-torch2.12.0-', tag)

    def test_old_gpu_tag(self):
        cpu, gpu = self.build('old')
        self.assertIn('-py311-', cpu)
        self.assertIn('-cuda12.1.0-py311-', gpu)
        self.assertTrue(gpu.endswith('-1.41.0-test'))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.build('old', '--python_version', '3.12.13')

    def test_minor_batch_builds_each_parent_once(self):
        tags = 'ubuntu22.04-py312-1.40.0-test,ubuntu22.04-cuda13-py312-1.40.0-test'
        images = self.build('minor', '--base_image', tags)
        self.assertEqual(len(images), 2)
        for tag in images:
            self.assertIn('-1.41.0-', tag)
