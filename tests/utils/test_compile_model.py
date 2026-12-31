# Copyright (c) Alibaba, Inc. and its affiliates.
import unittest
from unittest.mock import Mock

import torch

from modelscope.utils.torch_utils import compile_model


class CompileModelTest(unittest.TestCase):

    def test_in_place_compile(self):
        model = torch.nn.Identity()
        model.compile = Mock(return_value=None)
        result = compile_model(model, backend='eager')
        model.compile.assert_called_once_with(backend='eager')
        self.assertIs(result, model)
        x = torch.tensor(4.)
        self.assertIs(result(x), x)

    def test_compile_returns_wrapper(self):
        # An empty Sequential is callable but false in a boolean context.
        wrapper = torch.nn.Sequential()
        model = Mock()
        model.compile.return_value = wrapper
        self.assertIs(compile_model(model), wrapper)
        model.compile.assert_called_once_with()

    def test_compile_error_is_propagated(self):
        model = Mock()
        model.compile.side_effect = RuntimeError('compile failed')
        with self.assertRaisesRegex(RuntimeError, 'compile failed'):
            compile_model(model)


if __name__ == '__main__':
    unittest.main()
