import hashlib
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from modelscope.utils import file_utils


class TestFileHashLifecycle(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'sample.bin'
        self.data = b'ordinary local sample\n' * 300000
        self.path.write_bytes(self.data)

        self.queues = []
        self.readers = []
        self.handles = []
        self.real_queue = queue.Queue
        self.real_thread = threading.Thread
        self._patch(queue, 'Queue', self._track_queue)
        self._patch(threading, 'Thread', self._track_thread)
        self._patch(file_utils, 'open', self._track_open, create=True)
        self.progress = mock.Mock()
        self.tqdm = mock.Mock(return_value=self.progress)
        import tqdm.auto
        self._patch(tqdm.auto, 'tqdm', self.tqdm)

    def _patch(self, obj, name, value, create=False):
        patcher = mock.patch.object(obj, name, value, create=create)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _track_queue(self, *args, **kwargs):
        value = self.real_queue(*args, **kwargs)
        self.queues.append(value)
        return value

    def _track_thread(self, *args, **kwargs):
        value = self.real_thread(*args, **kwargs)
        self.readers.append(value)
        return value

    def _track_open(self, *args, **kwargs):
        value = open(*args, **kwargs)
        self.handles.append(value)
        return value

    def tearDown(self):
        # Drain the synthetic input on a failing baseline, so the test itself
        # does not leave a blocked thread or open file behind.
        deadline = time.monotonic() + 3
        while (any(reader.is_alive() for reader in self.readers)
               and time.monotonic() < deadline):
            for items in self.queues:
                try:
                    items.get_nowait()
                except queue.Empty:
                    pass
            for reader in self.readers:
                if reader.ident is not None:
                    reader.join(timeout=0.01)

    def _compute(self):
        return file_utils.compute_file_hash(
            self.path, buffer_size_mb=1, async_threshold_mb=0)

    def _assert_reader_closed(self, opened=True):
        self.assertEqual(len(self.readers), 1)
        self.assertFalse(self.readers[0].is_alive())
        if opened:
            self.assertEqual(len(self.handles), 1)
            self.assertTrue(self.handles[0].closed)
        else:
            self.assertFalse(self.handles)
        self.progress.close.assert_called_once()

    def test_hash_success(self):
        result = self._compute()
        self.assertEqual(result['file_hash'],
                         hashlib.sha256(self.data).hexdigest())
        self.assertEqual(result['file_size'], len(self.data))
        self._assert_reader_closed()

    def test_reader_io_error(self):
        error = OSError('cannot open sample')
        self._patch(file_utils, 'open', mock.Mock(side_effect=error))
        with self.assertRaises(OSError) as caught:
            self._compute()
        self.assertIs(caught.exception, error)
        self._assert_reader_closed(opened=False)

    def _check_consumer_error(self, error):
        self.progress.update.side_effect = error
        with self.assertRaises(type(error)) as caught:
            self._compute()
        self.assertIs(caught.exception, error)
        self._assert_reader_closed()

    def test_consumer_io_error_joins_reader(self):
        self._check_consumer_error(OSError('progress output closed'))

    def test_consumer_interrupt_joins_reader(self):
        self._check_consumer_error(KeyboardInterrupt())

    def test_progress_creation_error_does_not_start_reader(self):
        self.tqdm.side_effect = OSError('progress setup failed')
        with self.assertRaisesRegex(OSError, 'progress setup failed'):
            self._compute()
        self.assertFalse(self.readers)
        self.assertFalse(self.handles)

    def test_aigc_metadata_cancels_reader(self):
        from modelscope.hub.utils.aigc import AigcModel

        path = self.path.with_name('local-weights.bin')
        block = b'a' * (1024 * 1024)
        with path.open('wb') as handle:
            for _ in range(65):
                handle.write(block)

        self.progress.update.side_effect = OSError('progress output closed')
        with self.assertRaisesRegex(OSError, 'progress output closed'):
            AigcModel(
                aigc_type='Checkpoint',
                base_model_type='SD_XL',
                model_path=str(path))
        self._assert_reader_closed()

    def test_consumer_error_not_masked_by_progress_close(self):
        self.progress.close.side_effect = OSError('progress close failed')
        self._check_consumer_error(OSError('progress update failed'))

    def test_read_error_not_masked_by_progress_close(self):
        error = OSError('cannot open sample')
        self.progress.close.side_effect = OSError('progress close failed')
        self._patch(file_utils, 'open', mock.Mock(side_effect=error))
        with self.assertRaises(OSError) as caught:
            self._compute()
        self.assertIs(caught.exception, error)
        self._assert_reader_closed(opened=False)

    def test_close_error_on_success_is_propagated(self):
        error = OSError('progress close failed')
        self.progress.close.side_effect = error
        with self.assertRaises(OSError) as caught:
            self._compute()
        self.assertIs(caught.exception, error)
        self._assert_reader_closed()

    def test_start_failure_closes_progress(self):
        error = RuntimeError('reader start failed')

        def failing_thread(*args, **kwargs):
            thread = self._track_thread(*args, **kwargs)
            thread.start = mock.Mock(side_effect=error)
            return thread

        self._patch(threading, 'Thread', failing_thread)
        with self.assertRaises(RuntimeError) as caught:
            self._compute()
        self.assertIs(caught.exception, error)
        self._assert_reader_closed(opened=False)


if __name__ == '__main__':
    unittest.main()
