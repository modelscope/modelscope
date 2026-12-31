# Copyright (c) Alibaba, Inc. and its affiliates.

import unittest

import numpy as np

from modelscope.models.cv.video_summarization.summarizer import (
    generate_summary, knap_sack)


class ShotSelectionTest(unittest.TestCase):

    def test_selection(self):
        # A shot cannot be reused to fill the budget. Backtrack past an
        # oversized shot and prefer earlier shots on equal total scores.
        lengths = np.array([2, 2, 8, 4, 1])
        scores = [0.75, 0.25, 1.0, 1.0, 0.0]
        self.assertEqual(knap_sack(4, lengths, scores, 5), [0, 1])
        self.assertEqual(knap_sack(1, lengths, scores, 5), [])
        self.assertEqual(knap_sack(0, lengths, scores, 5), [])

    def test_summary_mask(self):
        # At 15% of 40 frames the two three-frame shots together beat
        # the highest scoring single shot, which takes the entire budget.
        bounds = np.array([[0, 2], [3, 8], [9, 11], [12, 39]])
        scores = [0.5, 0.875, 0.625, 1.0]
        summary, = generate_summary([bounds], [scores], [40], [bounds[:, 0]])
        np.testing.assert_array_equal(
            np.flatnonzero(summary), [0, 1, 2, 9, 10, 11])


if __name__ == '__main__':
    unittest.main()
