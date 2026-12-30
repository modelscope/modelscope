import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CustomPipelineCMDTest(unittest.TestCase):

    def test_creates_utf8_pipeline_from_custom_template(self):
        cases = [
            ('utf8_template', '# Cost: \u20ac\nname = "$task_name"\n', 'fixture',
             '# Cost: \u20ac\nname = "fixture"\n'),
            ('unicode_substitution', 'name = "$task_name"\n', 'fixture-\U0001f680',
             'name = "fixture-\U0001f680"\n'),
        ]
        env = dict(os.environ, PYTHONUTF8='0')
        for label, source, task, expected in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                template = directory / 'custom.tpl'
                template.write_text(source, encoding='utf-8')

                result = subprocess.run(
                    [
                        sys.executable, '-m', 'modelscope.cli.cli', 'pipeline',
                        '--action', 'create', '--task_name', task,
                        '--tpl_file_path', str(template),
                        '--save_file_path', str(directory),
                    ],
                    capture_output=True,
                    env=env,
                )

                self.assertEqual(result.returncode, 0, result.stderr)
                output = directory / 'ms_wrapper.py'
                self.assertEqual(output.read_text(encoding='utf-8'), expected)


if __name__ == '__main__':
    unittest.main()
