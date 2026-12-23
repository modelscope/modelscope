# Copyright (c) Alibaba, Inc. and its affiliates.

import unittest
from types import SimpleNamespace

import torch

from modelscope.trainers.nlp.text_ranking_trainer import TextRankingTrainer


class ScoreModel(torch.nn.Module):

    def forward(self, scores):
        return {'logits': scores}


class TestTextRankingScores(unittest.TestCase):

    def test_ndcg_includes_queries_with_one_candidate(self):
        trainer = object.__new__(TextRankingTrainer)
        rows = {
            1: [(0.2, 1)],
            2: [(0.8, 0)],
            3: [(0.1, 0), (0.7, 1)],
        }
        self.assertAlmostEqual(trainer.compute_ndcg(rows, k=1), 2 / 3)

    def test_numeric_relevance(self):
        trainer = object.__new__(TextRankingTrainer)
        rows = {7: [(0.9, 1.0), (0.1, 0.0)], 9: [(0.9, 0), (0.1, 1)]}
        self.assertEqual(trainer.compute_mrr(rows, k=2), 0.75)

    def test_trainer_evaluates_large_logits(self):
        trainer = object.__new__(TextRankingTrainer)
        trainer.model = ScoreModel()
        trainer.cfg = SimpleNamespace(evaluation={})
        trainer.eval_data_collator = None
        trainer.metrics = ['mrr@2', 'ndcg@2']
        trainer.eval_dataset = [
            {
                'scores': torch.tensor([20.]),
                'qid': 7,
                'labels': 0
            },
            {
                'scores': torch.tensor([21.]),
                'qid': 7,
                'labels': 1
            },
        ]
        trainer._build_dataloader_with_dataset = torch.utils.data.DataLoader
        self.assertEqual(trainer.evaluate(), {'mrr@2': 1., 'ndcg': 1.})
