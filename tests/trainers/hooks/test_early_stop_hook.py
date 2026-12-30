# Copyright (c) Alibaba, Inc. and its affiliates.
import logging
import unittest
from types import SimpleNamespace

from modelscope.trainers.hooks.early_stop_hook import EarlyStopHook


class EarlyStopHookTest(unittest.TestCase):

    def test_min_delta_respects_metric_direction(self):
        for rule, scores, best in [('min', [1., 0.8, 0.82, 0.75], 0.8),
                                   ('max', [1., 1.2, 1.18, 1.25], 1.2)]:
            with self.subTest(rule=rule):
                hook = EarlyStopHook(
                    'score', rule=rule, patience=2, min_delta=0.1)
                trainer = SimpleNamespace(
                    logger=logging.getLogger(__name__), _stop_training=False)
                hook.before_run(trainer)
                for epoch, score in enumerate(scores):
                    trainer.epoch = epoch
                    trainer.metric_values = {'score': score}
                    hook.after_train_epoch(trainer)
                    self.assertEqual(trainer._stop_training, epoch == 3)
                self.assertEqual(hook.best_score, best)
