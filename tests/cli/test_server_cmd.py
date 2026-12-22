# Copyright (c) Alibaba, Inc. and its affiliates.
import argparse
import unittest

from modelscope.server.api_server import add_server_args


class ServerArgsTest(unittest.TestCase):

    def setUp(self):
        self.parser = argparse.ArgumentParser()
        add_server_args(self.parser)

    def _parse(self, *extra):
        argv = ['--model_id', 'org/model', '--revision', 'master', *extra]
        return self.parser.parse_args(argv).external_engine_for_llm

    def test_external_engine_for_llm_default(self):
        self.assertIs(self._parse(), True)

    def test_external_engine_for_llm_values(self):
        cases = {
            'True': True,
            'true': True,
            '1': True,
            'False': False,
            'false': False,
            '0': False,
            '': False,
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertIs(
                    self._parse('--external_engine_for_llm', value), expected)


if __name__ == '__main__':
    unittest.main()
