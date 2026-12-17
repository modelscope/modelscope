# Copyright (c) Alibaba, Inc. and its affiliates.

import math
from typing import Dict

import torch

from modelscope.metainfo import Metrics
from modelscope.outputs import OutputKeys
from modelscope.utils.registry import default_group
from .base import Metric
from .builder import METRICS, MetricKeys


@METRICS.register_module(group_key=default_group, module_name=Metrics.PPL)
class PplMetric(Metric):
    """Compute perplexity over all non-ignored tokens across batches."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._loss_fn = torch.nn.CrossEntropyLoss()
        self.avg_loss: float = 0.
        self.token_count: int = 0

    def add(self, outputs: Dict, inputs: Dict):
        labels = inputs[OutputKeys.LABELS].view(-1)
        logits = outputs[OutputKeys.LOGITS].view(labels.shape[0], -1)
        loss = self._loss_fn(logits, labels)
        count = labels.ne(self._loss_fn.ignore_index).sum()
        self._update(loss.item(), count.item())

    def _update(self, loss: float, count: int):
        # Cross entropy returns NaN when every label is ignored.
        if count == 0:
            return
        total_loss = self.avg_loss * self.token_count + loss * count
        self.token_count += count
        self.avg_loss = total_loss / self.token_count

    def evaluate(self) -> Dict[str, float]:
        ppl = math.exp(self.avg_loss) if self.token_count else math.nan
        return {MetricKeys.PPL: ppl}

    def merge(self, other: 'PplMetric'):
        self._update(other.avg_loss, other.token_count)

    def __getstate__(self):
        return self.avg_loss, self.token_count

    def __setstate__(self, state):
        self.__init__()
        self.avg_loss, self.token_count = state
