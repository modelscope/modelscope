# Copyright (c) Alibaba, Inc. and its affiliates.

from typing import Dict

import numpy as np
import torch

from modelscope.metainfo import Metrics
from modelscope.outputs import OutputKeys
from modelscope.utils.registry import default_group
from .base import Metric
from .builder import METRICS, MetricKeys


@METRICS.register_module(
    group_key=default_group, module_name=Metrics.inbatch_recall)
class InbatchRecallMetric(Metric):
    """The metric computation class for in-batch retrieval classes.

    This metric class calculates in-batch image recall@1 for each input batch.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.inbatch_t2i_hitcnts = []
        self.batch_sizes = []

    def add(self, outputs: Dict, inputs: Dict):
        image_features = outputs[OutputKeys.IMG_EMBEDDING]
        text_features = outputs[OutputKeys.TEXT_EMBEDDING]

        assert type(image_features) == torch.Tensor and type(
            text_features) == torch.Tensor

        with torch.no_grad():
            batch_size = image_features.shape[0]
            # Tile only the queries. Every text still competes against all
            # images in the original order, including across block boundaries.
            candidates = image_features.t()
            best_images = torch.cat([(queries @ candidates).argmax(dim=1)
                                     for queries in text_features.split(512)])
            ground_truth = torch.arange(
                batch_size, device=image_features.device)
            inbatch_t2i_hitcnt = (
                best_images == ground_truth).sum().float().item()

            self.inbatch_t2i_hitcnts.append(inbatch_t2i_hitcnt)
            self.batch_sizes.append(batch_size)

    def evaluate(self):
        assert len(self.inbatch_t2i_hitcnts) == len(
            self.batch_sizes) and len(self.batch_sizes) > 0
        return {
            MetricKeys.BatchAcc:
            sum(self.inbatch_t2i_hitcnts) / sum(self.batch_sizes)
        }

    def merge(self, other: 'InbatchRecallMetric'):
        self.inbatch_t2i_hitcnts.extend(other.inbatch_t2i_hitcnts)
        self.batch_sizes.extend(other.batch_sizes)

    def __getstate__(self):
        return self.inbatch_t2i_hitcnts, self.batch_sizes

    def __setstate__(self, state):
        self.__init__()
        self.inbatch_t2i_hitcnts, self.batch_sizes = state
