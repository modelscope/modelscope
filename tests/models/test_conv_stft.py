# Copyright (c) Alibaba, Inc. and its affiliates.
import unittest

import torch

from modelscope.models.audio.ans.conv_stft import ConvSTFT


class ConvSTFTTest(unittest.TestCase):

    def test_short_window(self):
        samples = torch.arange(12, dtype=torch.float32).unsqueeze(0)
        stft = ConvSTFT(6, 3, 8, win_type=None, feature_type='complex')
        frames = samples.unfold(1, 6, 3)
        spectrum = torch.fft.rfft(frames, n=8).transpose(1, 2)
        expected = torch.cat((spectrum.real, spectrum.imag), dim=1)
        torch.testing.assert_close(stft(samples), expected)
