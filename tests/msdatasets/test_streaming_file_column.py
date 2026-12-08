# Copyright (c) Alibaba, Inc. and its affiliates.

import unittest
from unittest import mock

from modelscope.msdatasets.dataset_cls.dataset import NativeIterableDataset


class TestStreamingFileColumn(unittest.TestCase):

    def _download_item(self, item):
        dataset = mock.Mock()
        dl_manager = mock.Mock()
        dl_manager.download_and_extract.side_effect = lambda v: [
            '/cache/' + path for path in v
        ]
        dataset._ex_iterable.kwargs = {'dl_manager': dl_manager}
        return NativeIterableDataset._download_item(dataset, item)

    def test_only_file_suffix_is_removed_from_column_name(self):
        for column in ('Image', 'LQ Frame', 'image', 'File'):
            with self.subTest(column=column):
                ret = self._download_item({column + ':FILE': ['a.png']})
                self.assertEqual(ret, {
                    column + ':FILE': ['/cache/a.png'],
                    column: ['a.png']
                })


if __name__ == '__main__':
    unittest.main()
