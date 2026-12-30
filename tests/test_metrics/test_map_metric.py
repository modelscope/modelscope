import unittest

from modelscope.metrics.builder import MetricKeys
from modelscope.metrics.map_metric import AveragePrecisionMetric
from modelscope.outputs import OutputKeys


class TestAveragePrecisionMetric(unittest.TestCase):

    def test_boxes_without_redundant_output_labels(self):
        metric = AveragePrecisionMetric()
        outputs = {OutputKeys.BOXES: [[0, 0, 4, 4], [8, 8, 9, 9]]}
        inputs = {OutputKeys.LABELS: [[0, 0, 4, 4], [0, 0, 4, 4]]}
        metric.add(outputs, inputs)
        self.assertEqual(metric.evaluate()[MetricKeys.mAP], 0.5)

    def test_singular_label_fallback(self):
        metric = AveragePrecisionMetric()
        boxes = {OutputKeys.LABEL: [[0, 0, 4, 4]]}
        metric.add(boxes, boxes)
        self.assertEqual(metric.evaluate()[MetricKeys.mAP], 1.0)
