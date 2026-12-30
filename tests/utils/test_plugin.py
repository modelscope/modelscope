# Copyright (c) Alibaba, Inc. and its affiliates.
import os
import shutil
import sys
import tempfile
import unittest
import uuid
from contextlib import ExitStack
from importlib import import_module
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace
from unittest import mock

import json

from modelscope.models.builder import MODELS
from modelscope.utils.plugins import (PluginsManager, discover_plugins,
                                      import_all_plugins, import_file_plugins,
                                      import_plugins, pushd)


@unittest.skip('skipping')
class PluginTest(unittest.TestCase):

    def setUp(self):
        self.plugins_root = 'tests/utils/plugins/'
        self.tmp_dir = tempfile.TemporaryDirectory().name
        if not os.path.exists(self.tmp_dir):
            os.makedirs(self.tmp_dir)
        self.package = 'adaseq'
        self.plugins_manager = PluginsManager()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir)
        super().tearDown()

    def test_no_plugins(self):
        available_plugins = set(discover_plugins())
        assert available_plugins == set()

    def test_file_plugins(self):
        with pushd(self.plugins_root):
            available_plugins = set(discover_plugins())
            assert available_plugins == {'dummy'}

            import_file_plugins()
            assert MODELS.get('dummy-model', 'dummy-group') is not None

    def test_custom_plugins(self):
        with pushd(self.plugins_root):
            available_plugins = set(discover_plugins())
            assert available_plugins == {'dummy'}

            import_plugins(['dummy'])
            assert MODELS.get('dummy-model', 'dummy-group') is not None

    def test_all_plugins(self):
        with pushd(self.plugins_root):
            available_plugins = set(discover_plugins())
            assert available_plugins == {'dummy'}

            import_all_plugins()
            assert MODELS.get('dummy-model', 'dummy-group') is not None

    def test_install_plugins(self):
        """
        examples for the modelscope install method
        > modelscope install adaseq ofasys
        > modelscope install git+https://github.com/modelscope/AdaSeq.git
        > modelscope install adaseq -i <url> -f <url>
        > modelscope install adaseq --extra-index-url <url> --trusted-host <hostname>
        """
        install_args = [self.package]
        status_code, install_args = self.plugins_manager.install_plugins(
            install_args)
        self.assertEqual(status_code, 0)

        install_args = ['random_blabla']
        status_code, install_args = self.plugins_manager.install_plugins(
            install_args)
        self.assertEqual(status_code, 1)

        install_args = [self.package, 'random_blabla']
        status_code, install_args = self.plugins_manager.install_plugins(
            install_args)
        self.assertEqual(status_code, 1)

        # move this from tear down to avoid unexpected uninstall
        uninstall_args = [self.package, '-y']
        self.plugins_manager.uninstall_plugins(uninstall_args)

    @unittest.skip
    def test_install_plugins_with_git(self):

        install_args = ['git+https://github.com/modelscope/AdaSeq.git']
        status_code, install_args = self.plugins_manager.install_plugins(
            install_args)
        self.assertEqual(status_code, 0)

        # move this from tear down to avoid unexpected uninstall
        uninstall_args = ['git+https://github.com/modelscope/AdaSeq.git', '-y']
        self.plugins_manager.uninstall_plugins(uninstall_args)

    def test_uninstall_plugins(self):
        """
        examples for the modelscope uninstall method
        > modelscope uninstall adaseq
        > modelscope uninstall -y adaseq
        """
        install_args = [self.package]
        status_code, install_args = self.plugins_manager.install_plugins(
            install_args)
        self.assertEqual(status_code, 0)

        uninstall_args = [self.package, '-y']
        status_code, uninstall_args = self.plugins_manager.uninstall_plugins(
            uninstall_args)
        self.assertEqual(status_code, 0)

    def test_list_plugins(self):
        """
        examples for the modelscope list method
        > modelscope list
        > modelscope list --all
        > modelscope list -a
        # """
        modelscope_plugin = os.path.join(self.tmp_dir, 'modelscope_plugin')
        self.plugins_manager.file_path = modelscope_plugin
        result = self.plugins_manager.list_plugins()
        self.assertEqual(len(result.items()), 0)

        from modelscope.utils.plugins import OFFICIAL_PLUGINS

        result = self.plugins_manager.list_plugins(show_all=True)
        self.assertEqual(len(result.items()), len(OFFICIAL_PLUGINS))


class PluginsManagerTest(unittest.TestCase):

    def test_remove_plugins_from_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            manager = PluginsManager()
            manager.file_path = os.path.join(tmp_dir, '.modelscope_plugins')
            with open(manager.file_path, 'w') as f:
                json.dump({'adaseq': {}, 'a': {}, 'other': {}}, f)

            result = manager.remove_plugins_from_file('adaseq')
            self.assertEqual(json.loads(result), {'a': {}, 'other': {}})
            with open(manager.file_path) as f:
                self.assertEqual(json.load(f), {'a': {}, 'other': {}})

            result = manager.remove_plugins_from_file(['a', 'other'])
            self.assertEqual(json.loads(result), {})


class ModuleNameFromModelDirTest(unittest.TestCase):
    """Regression: snapshot revision paths must not become dotted module names."""

    def test_snapshot_revision_with_dots(self):
        from modelscope.utils.plugins import _module_name_from_model_dir

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        model_dir = os.path.join(tmp, 'models',
                                 'iic--cv_unet_skin_retouching_torch',
                                 'snapshots', 'v1.0.4')
        os.makedirs(model_dir)

        name = _module_name_from_model_dir(model_dir)
        self.assertNotIn('.', name)
        self.assertTrue(
            name.startswith('iic__cv_unet_skin_retouching_torch__v1_0_4'))
        # Old Path(model_dir).stem produced 'v1.0', which importlib treats as
        # package 'v1' → ModuleNotFoundError: No module named 'v1'.
        self.assertNotEqual(name, 'v1.0')
        self.assertFalse(name.startswith('v1'))

    def test_flat_cache_layout_unchanged(self):
        from modelscope.utils.plugins import _module_name_from_model_dir

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        model_dir = os.path.join(tmp, 'iic', 'cv_unet_skin_retouching_torch')
        os.makedirs(model_dir)

        self.assertEqual(
            _module_name_from_model_dir(model_dir),
            'cv_unet_skin_retouching_torch')


class RemoteCodeSecurityTest(unittest.TestCase):
    """Exercise real registration and imports; mock only network, pip, and framework boundaries."""

    def setUp(self):
        from modelscope.models.base import base_model
        from modelscope.pipelines import builder as pipeline_builder
        from modelscope.trainers import builder as trainer_builder

        plugins = import_module('modelscope.utils.plugins')
        self.plugins = plugins
        self.base_model = base_model
        self.pipeline_builder = pipeline_builder
        self.trainer_builder = trainer_builder
        self.root = tempfile.mkdtemp(prefix='ms_remote_code_')
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.name = 'canary_' + uuid.uuid4().hex
        self.repo = os.path.join(self.root, 'damo', self.name)
        self.module_root = os.path.join(self.root, 'modules')
        os.makedirs(self.repo)
        self.marker = os.path.join(self.root, 'executed')
        self.nested_marker = os.path.join(self.root, 'nested_executed')
        self.model_type = self.name + '_model'
        self.pipeline_type = self.name + '_pipeline'
        self.preprocessor_type = self.name + '_preprocessor'
        self.trainer_type = self.name + '_trainer'
        self.stack = ExitStack()
        self.addCleanup(self._cleanup_modules)
        self.addCleanup(self.stack.close)
        self.stack.enter_context(
            mock.patch.object(plugins, 'BASE_MODULE_DIR', self.module_root))
        self.network = self.stack.enter_context(
            mock.patch(
                'requests.sessions.Session.request',
                side_effect=AssertionError('回归测试禁止网络请求')))
        self.pip = self.stack.enter_context(
            mock.patch.object(
                plugins.PluginsManager,
                'pip_command',
                side_effect=AssertionError('回归测试禁止实际安装依赖')))
        self.stack.enter_context(
            mock.patch.object(
                plugins.PluginsManager,
                'check_plugin_installed',
                return_value=(False, '')))
        self._write_config()
        self._write(
            'ms_wrapper.py', f'''
from pathlib import Path
from modelscope.models.base import Model
from modelscope.models.builder import MODELS
from modelscope.pipelines.base import Pipeline
from modelscope.pipelines.builder import PIPELINES
from modelscope.preprocessors.base import Preprocessor
from modelscope.preprocessors.builder import PREPROCESSORS
from modelscope.trainers.base import BaseTrainer
from modelscope.trainers.builder import TRAINERS
Path({self.marker!r}).write_text('executed')

@MODELS.register_module('text-classification', module_name={self.model_type!r})
class CanaryModel(Model):
    def forward(self, inputs, **kwargs):
        return inputs

@PIPELINES.register_module('text-classification', module_name={self.pipeline_type!r})
class CanaryPipeline(Pipeline):
    def preprocess(self, inputs, **kwargs):
        return inputs
    def forward(self, inputs, **kwargs):
        return inputs
    def postprocess(self, inputs, **kwargs):
        return inputs

@PREPROCESSORS.register_module('nlp', module_name={self.preprocessor_type!r})
class CanaryPreprocessor(Preprocessor):
    def __init__(self, model_dir, **kwargs):
        super().__init__(**kwargs)
        self.trust_remote_code = kwargs.get('trust_remote_code', False)
    def __call__(self, inputs):
        return inputs

@TRAINERS.register_module(module_name={self.trainer_type!r})
class CanaryTrainer(BaseTrainer):
    def __init__(self, model, **kwargs):
        self.model = model
        self.trust_remote_code = kwargs.get('trust_remote_code', False)
    def train(self, **kwargs):
        return None
    def evaluate(self, **kwargs):
        return None
''')
        self._write(
            'nested/__init__.py', f'from pathlib import Path\n'
            f'Path({self.nested_marker!r}).write_text("executed")\n')

    def _write(self, relative_path, content):
        path = os.path.join(self.repo, relative_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as source:
            source.write(content)

    def _write_config(self, allow_remote=True, plugins=None):
        self._write(
            'configuration.json',
            json.dumps({
                'framework': None,
                'task': 'text-classification',
                'model': {
                    'type': self.model_type,
                    'trust_remote_code': True
                },
                'pipeline': {
                    'type': self.pipeline_type,
                    'trust_remote_code': True
                },
                'preprocessor': {
                    'type': self.preprocessor_type,
                    'trust_remote_code': True,
                },
                'allow_remote': allow_remote,
                'plugins': plugins,
            }))

    def _cleanup_modules(self):
        for name in list(sys.modules):
            if name in (self.name, self.name
                        + '_absolute') or name.startswith(self.name + '.'):
                sys.modules.pop(name, None)
        for path in (self.module_root, os.path.join(self.module_root,
                                                    self.name)):
            while path in sys.path:
                sys.path.remove(path)
        from modelscope.preprocessors.builder import PREPROCESSORS
        for registry, group, name in ((MODELS, 'text-classification',
                                       self.model_type), (MODELS, 'backbone',
                                                          self.model_type),
                                      (self.pipeline_builder.PIPELINES,
                                       'text-classification',
                                       self.pipeline_type),
                                      (PREPROCESSORS, 'nlp',
                                       self.preprocessor_type),
                                      (self.trainer_builder.TRAINERS,
                                       'default', self.trainer_type)):
            registry.modules.get(group, {}).pop(name, None)

    def _load(self, entry, trust=...):
        kwargs = {} if trust is ... else {'trust_remote_code': trust}
        if entry == 'model':
            return self.base_model.Model.from_pretrained(
                self.repo, device='cpu', use_hf=False, **kwargs)
        if entry == 'pipeline':
            return self.pipeline_builder.pipeline(
                'text-classification', model=self.repo, device='cpu', **kwargs)
        return self.trainer_builder.build_trainer(
            self.trainer_type,
            default_args={
                'model': self.repo,
                'device': 'cpu',
                **kwargs
            })

    def test_default_false_and_none_block_all_registration_entry_points(self):
        for entry in ('model', 'pipeline', 'trainer'):
            for trust in (..., False, None):
                with self.subTest(entry=entry, trust=trust):
                    with self.assertRaises(RuntimeError):
                        self._load(entry, trust)
                    self.assertFalse(os.path.exists(self.marker))
                    self.assertFalse(os.path.exists(self.nested_marker))
                    self.assertFalse(os.path.exists(self.module_root))
        self.pip.assert_not_called()
        self.network.assert_not_called()

    def test_verified_publisher_cannot_override_explicit_or_default_denial(
            self):
        with mock.patch.object(
                self.base_model, 'snapshot_download', return_value=self.repo), \
                mock.patch('modelscope.hub.api.HubApi.get_model', return_value={
                    'Owner': 'damo', 'Name': self.name,
                }) as metadata:
            for trust in (..., False, None):
                kwargs = {} if trust is ... else {'trust_remote_code': trust}
                with self.subTest(
                        trust=trust), self.assertRaises(RuntimeError):
                    self.base_model.Model.from_pretrained(
                        'damo/' + self.name, use_hf=False, **kwargs)
        metadata.assert_not_called()
        self.assertFalse(os.path.exists(self.marker))
        self.pip.assert_not_called()

    def test_plugin_whitelist_does_not_bypass_denial(self):
        self._write_config(allow_remote=False, plugins=['pai-easycv'])
        for entry in ('model', 'pipeline', 'trainer'):
            for trust in (..., False, None):
                with self.subTest(entry=entry, trust=trust):
                    with self.assertRaises(RuntimeError):
                        self._load(entry, trust)
        self.pip.assert_not_called()
        self.assertFalse(os.path.exists(self.marker))

    def test_only_boolean_opt_in_is_accepted_before_any_io(self):
        for value in ('False', 'True', 0, 1, [], {}):
            for entry in ('model', 'pipeline', 'trainer'):
                with self.subTest(value=value, entry=entry):
                    with self.assertRaises(TypeError):
                        self._load(entry, value)
            with self.assertRaises(TypeError):
                self.plugins.register_modelhub_repo(self.repo, value)
        self.assertFalse(os.path.exists(self.module_root))
        self.pip.assert_not_called()
        self.network.assert_not_called()

    def test_direct_registration_also_requires_explicit_boolean_opt_in(self):
        for value in (False, None):
            self.plugins.register_modelhub_repo(self.repo, value)
            self.assertFalse(os.path.exists(self.marker))
        self.plugins.register_modelhub_repo(self.repo, True)
        self.assertTrue(os.path.exists(self.marker))
        self.assertTrue(os.path.exists(self.nested_marker))
        self.pip.assert_not_called()

    def test_explicit_opt_in_preserves_model_pipeline_and_trainer_loading(
            self):
        for entry in ('model', 'pipeline', 'trainer'):
            with self.subTest(entry=entry):
                loaded = self._load(entry, True)
                self.assertTrue(loaded.trust_remote_code)
                if entry == 'pipeline':
                    self.assertTrue(loaded.model.trust_remote_code)
                    self.assertTrue(loaded.preprocessor.trust_remote_code)
        self.assertTrue(os.path.exists(self.marker))
        self.assertTrue(os.path.exists(self.nested_marker))
        self.network.assert_not_called()

    def test_dependency_installation_is_reached_only_after_opt_in(self):
        self._write('requirements.txt', 'canary-test-dependency==1.0\n')
        with self.assertRaises(RuntimeError):
            self._load('model', False)
        self.pip.assert_not_called()
        self.pip.side_effect = None
        self.pip.return_value = (0, None, None)
        self._load('model', True)
        self.pip.assert_called_once_with('install',
                                         ['canary-test-dependency==1.0'])
        self.assertTrue(os.path.exists(self.marker))
        self.network.assert_not_called()

    def test_repository_configuration_cannot_enable_constructor_trust(self):
        self._load('model', True)
        self._write_config(allow_remote=False)
        for entry in ('model', 'pipeline', 'trainer'):
            with self.subTest(entry=entry):
                loaded = self._load(entry, False)
                self.assertFalse(loaded.trust_remote_code)
                if entry == 'pipeline':
                    self.assertFalse(loaded.model.trust_remote_code)
                    self.assertFalse(loaded.preprocessor.trust_remote_code)

    def test_backbone_construction_keeps_the_callers_explicit_trust(self):
        from modelscope.utils.constant import Tasks
        loaded = self._load('model', True)
        MODELS.register_module(
            Tasks.backbone,
            module_name=self.model_type,
            module_cls=type(loaded))
        self._write_config(allow_remote=False)
        for value in (False, True):
            backbone = self.base_model.Model.from_pretrained(
                self.repo,
                task=Tasks.backbone,
                use_hf=False,
                device='cpu',
                trust_remote_code=value)
            self.assertIs(backbone.trust_remote_code, value)

    def test_multiple_models_reuse_only_the_callers_explicit_trust(self):
        self._load('model', True)
        self._write_config(allow_remote=False)
        for value in (False, True):
            loaded = self.pipeline_builder.pipeline(
                'text-classification',
                model=[self.repo, self.repo],
                device='cpu',
                trust_remote_code=value)
            self.assertEqual(
                [model.trust_remote_code for model in loaded.models],
                [value, value])

    def test_default_model_selection_cannot_enable_trust(self):
        self._load('model', True)
        with mock.patch.object(
                self.pipeline_builder,
                'get_default_pipeline_info',
                return_value=(self.pipeline_type, self.repo)):
            with self.assertRaises(RuntimeError):
                self.pipeline_builder.pipeline(
                    'text-classification', device='cpu')

    def test_cached_modules_cannot_bypass_a_later_denial(self):
        self._load('model', True)
        original_scandir = os.scandir

        def guarded_scandir(path):
            # Block only model directory scans, not normal cleanup of temporary Config files.
            if isinstance(path, (str, os.PathLike)):
                candidate = os.path.abspath(path)
                if os.path.commonpath((self.repo, candidate)) == self.repo:
                    raise AssertionError('拒绝授权时不能扫描仓库代码')
            return original_scandir(path)

        with mock.patch('os.scandir', side_effect=guarded_scandir):
            for entry in ('model', 'pipeline', 'trainer'):
                with self.subTest(
                        entry=entry), self.assertRaises(RuntimeError):
                    self._load(entry, False)
        self.pip.assert_not_called()

    def test_opt_in_does_not_force_remote_registration(self):
        self._load('model', True)
        self._write_config(allow_remote=False)
        extra_marker = os.path.join(self.root, 'extra_executed')
        self._write(
            'extra.py', f'from pathlib import Path\n'
            f'Path({extra_marker!r}).write_text("executed")\n')
        self._load('model', True)
        self.assertFalse(os.path.exists(extra_marker))

    def test_relative_and_absolute_imports_remain_available_after_opt_in(self):
        self._write('relative_helper.py', 'value = 20\n')
        self._write(self.name + '_absolute.py', 'other = 22\n')
        self._write(
            'ms_wrapper.py', f'from .relative_helper import value\n'
            f'from {self.name}_absolute import other\n'
            f'from pathlib import Path\n'
            f'Path({self.marker!r}).write_text(str(value + other))\n')
        self.plugins.register_modelhub_repo(self.repo, False)
        self.assertFalse(os.path.exists(self.marker))
        self.plugins.register_modelhub_repo(self.repo, True)
        with open(self.marker, encoding='utf-8') as marker:
            self.assertEqual(marker.read(), '42')

    def test_python_pipeline_config_requires_the_callers_explicit_opt_in(self):
        self._load('model', True)
        self._write_config(allow_remote=False)
        config_marker = os.path.join(self.root, 'config_executed')
        config_path = os.path.join(self.root, 'pipeline_config.py')
        with open(config_path, 'w', encoding='utf-8') as source:
            source.write(f'from pathlib import Path\n'
                         f'Path({config_marker!r}).write_text("executed")\n')
        pipeline_class = self.pipeline_builder.PIPELINES.get(
            self.pipeline_type, 'text-classification')
        with self.assertRaises(RuntimeError):
            pipeline_class(
                model=self.repo,
                config_file=config_path,
                preprocessor=object(),
                device='cpu',
                trust_remote_code=False)
        self.assertFalse(os.path.exists(config_marker))
        pipeline_class(
            model=self.repo,
            config_file=config_path,
            preprocessor=object(),
            device='cpu',
            trust_remote_code=True)
        self.assertTrue(os.path.exists(config_marker))

    def test_python_config_rejects_truthy_non_boolean_authorization(self):
        from modelscope.utils.config import Config
        config_path = os.path.join(self.repo, 'config.py')
        self._write(
            'config.py', f'from pathlib import Path\n'
            f'Path({self.marker!r}).write_text("executed")\n')
        for value in ('False', 'True', 0, 1, [], {}):
            with self.subTest(value=value), self.assertRaises(TypeError):
                Config.from_file(config_path, trust_remote_code=value)
        self.assertFalse(os.path.exists(self.marker))

    def test_preprocessor_configuration_cannot_override_caller(self):
        from modelscope.preprocessors import Preprocessor
        self._load('model', True)
        for value in (False, None, True):
            loaded = Preprocessor.from_pretrained(
                self.repo, trust_remote_code=value)
            self.assertEqual(loaded.trust_remote_code, value is True)

    def test_plain_third_party_constructor_keeps_its_signature(self):
        from modelscope.utils.registry import Registry, build_from_cfg

        class ThirdParty:

            def __init__(self, value):
                self.value = value

        config = {'type': ThirdParty, 'value': 42}
        loaded = build_from_cfg(
            config,
            Registry(self.name),
            default_args={'trust_remote_code': False})
        self.assertEqual(loaded.value, 42)

    def test_hf_model_path_propagates_trust_through_real_intermediate_layers(
            self):
        import modelscope
        self._write('config.json', '{}')
        config_loader = mock.Mock(return_value=SimpleNamespace())
        model_loader = mock.Mock(return_value=SimpleNamespace())
        auto_model = type(
            'AutoModel', (), {
                '_model_mapping': {
                    SimpleNamespace: None
                },
                'from_pretrained': model_loader,
            })
        exports = {
            name: auto_model
            for name in (
                'AutoModel',
                'AutoModelForCausalLM',
                'AutoModelForSeq2SeqLM',
                'AutoModelForTokenClassification',
                'AutoModelForSequenceClassification',
            )
        }
        exports['AutoConfig'] = SimpleNamespace(from_pretrained=config_loader)
        with mock.patch.dict(modelscope.__dict__, exports):
            for value in (False, None, True):
                self.base_model.Model.from_pretrained(
                    self.repo, use_hf=True, trust_remote_code=value)
                self.assertIs(
                    config_loader.call_args.kwargs['trust_remote_code'],
                    value is True)
                self.assertIs(
                    model_loader.call_args.kwargs['trust_remote_code'],
                    value is True)
        self.assertFalse(os.path.exists(self.marker))
        self.pip.assert_not_called()

    def test_hf_pipeline_adapter_propagates_both_true_and_false(self):
        from modelscope.utils.hf_util import pipeline_builder as hf_builder
        transformers = ModuleType('transformers')
        transformers.__spec__ = ModuleSpec('transformers', loader=None)
        transformers.pipeline = mock.Mock(return_value=object())
        model = SimpleNamespace(pipeline={}, model_dir=self.repo)
        with mock.patch.dict(sys.modules, {'transformers': transformers}), \
                mock.patch.object(hf_builder, '_get_hf_pipeline_class',
                                  return_value=object):
            for value in (False, None, True):
                self.pipeline_builder.pipeline(
                    'text-classification',
                    model=model,
                    device='cpu',
                    trust_remote_code=value)
                self.assertIs(
                    transformers.pipeline.call_args.
                    kwargs['trust_remote_code'], value is True)
        self.assertFalse(os.path.exists(self.marker))

    def test_sentence_transformers_adapter_propagates_both_true_and_false(
            self):
        sentence_transformers = ModuleType('sentence_transformers')
        sentence_transformers.SentenceTransformer = mock.Mock()
        model = SimpleNamespace(pipeline={}, model_dir=self.repo)
        with mock.patch.dict(sys.modules, {
                'sentence_transformers': sentence_transformers,
        }):
            for value in (False, None, True):
                self.pipeline_builder.pipeline(
                    'sentence-embedding', model=model, trust_remote_code=value)
                self.assertIs(
                    sentence_transformers.SentenceTransformer.call_args.
                    kwargs['trust_remote_code'], value is True)
        self.assertFalse(os.path.exists(self.marker))


if __name__ == '__main__':
    unittest.main()
