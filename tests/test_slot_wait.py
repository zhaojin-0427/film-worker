import errno
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from film_worker.protocol import Interrupted
from film_worker.state import instance_lock, slot


class SlotWaitTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_busy_slot_waits_until_lock_is_released(self):
        with ExitStack() as holder:
            holder.enter_context(instance_lock(self.root / 'local-0'))
            with patch('time.sleep', side_effect=lambda _: holder.close()) as pause:
                with slot(self.root, 'local', 1) as index:
                    self.assertEqual(index, 0)
                pause.assert_called_once()

    def test_stop_interrupts_wait_for_busy_slot(self):
        stop = threading.Event()
        with (instance_lock(self.root / 'local-0'),
              patch('time.sleep', side_effect=lambda _: stop.set()) as pause,
              self.assertRaises(Interrupted), slot(self.root, 'local', 1, stop)):
            self.fail('Acquired a busy slot')
        pause.assert_called_once()

    def test_access_denied_before_locking_fails_immediately(self):
        for operation in ('mkdir', 'open'):
            denied = PermissionError(errno.EACCES, 'Access denied')
            with (self.subTest(operation=operation),
                  patch.object(Path, operation, side_effect=denied) as attempt,
                  patch('time.sleep', side_effect=AssertionError('Unexpected slot retry'))):
                with self.assertRaises(PermissionError) as error, slot(self.root, 'local', 1):
                    self.fail('Acquired an inaccessible slot')
                self.assertIs(error.exception, denied)
                attempt.assert_called_once()
