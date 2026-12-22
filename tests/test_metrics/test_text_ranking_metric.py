import unittest

import torch

from modelscope.metrics.text_ranking_metric import TextRankingMetric


class TestTextRankingMetric(unittest.TestCase):

    def test_distinct_large_logits_keep_their_order(self):
        for low, high in [(20., 21.), (100., 101.), (-1010., -1000.)]:
            with self.subTest(low=low, high=high):
                metric = TextRankingMetric(mrr_k=1, ndcg_k=1)
                metric.add({'logits': torch.tensor([[low], [high]])}, {
                    'labels': torch.tensor([0, 1]),
                    'qid': torch.tensor([42, 42])
                })
                result = metric.evaluate()
                self.assertEqual(result['mrr'], 1.)
                self.assertEqual(result['ndcg'], 1.)
