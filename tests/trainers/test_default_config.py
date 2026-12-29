# Copyright (c) Alibaba, Inc. and its affiliates.
import unittest

from modelscope.trainers.default_config import (merge_cfg, merge_hooks,
                                                update_cfg)
from modelscope.utils.config import Config


class DefaultConfigTest(unittest.TestCase):

    def test_default_hooks_survive_repeated_training(self):
        for _ in range(2):
            cfg = Config(dict(train={}))
            merge_cfg(cfg)
            update_cfg(cfg)
            self.assertCountEqual(
                merge_hooks(cfg), [
                    dict(type='CheckpointHook', interval=1),
                    dict(type='TextLoggerHook', interval=10),
                    dict(type='IterTimerHook')
                ])

    def test_hook_edits_are_local_to_one_trainer(self):
        first = Config(dict(train={}))
        merge_cfg(first)
        # cfg_modify_fn can add hooks before update_cfg normalizes them.
        evaluation = dict(type='EvaluationHook', interval=2)
        first.train.hooks.append(evaluation)
        update_cfg(first)
        self.assertEqual(first.safe_get('evaluation.period.interval'), 2)
        self.assertEqual(evaluation, dict(type='EvaluationHook', interval=2))

        second = Config(dict(train={}))
        merge_cfg(second)
        update_cfg(second)
        self.assertIsNone(second.safe_get('evaluation.period'))


if __name__ == '__main__':
    unittest.main()
