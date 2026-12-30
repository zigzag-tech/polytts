"""A detached model must not outlive its GPU worker."""
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import cosyvoice_lifecycle as lifecycle


@unittest.skipUnless(hasattr(lifecycle.select, "poll"), "requires poll")
class SidecarLifecycleTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.group = Path(directory.name)
        self.events = self.group / "cgroup.events"
        self.events.write_text("populated 1\nfrozen 0\n")

    def test_no_model_without_a_live_owner(self):
        self.events.write_text("populated 0\nfrozen 0\n")
        with self.assertRaises(RuntimeError):
            lifecycle.watch_owner(self.group, Mock())
        self.events.unlink()
        with self.assertRaises(OSError):
            lifecycle.watch_owner(self.group, Mock())

    def test_recycles_on_owner_exit_even_if_the_path_is_reused(self):
        stop = threading.Event()
        poller = Mock()

        def changed():
            self.events.write_text("populated 0\nfrozen 0\n")
            self.events.rename(self.group / "dead")
            self.events.write_text("populated 1\nfrozen 0\n")
            return [(7, 2)]

        poller.poll.side_effect = changed
        with patch.object(lifecycle.select, "poll", return_value=poller):
            lifecycle.watch_owner(self.group, stop.set)
            self.assertTrue(stop.wait(2))
        poller.register.assert_called_once()

    def test_freezing_an_active_worker_is_not_an_eviction(self):
        stop = threading.Event()
        poller = Mock()
        updates = iter(["populated 1\nfrozen 1\n", "populated 0\nfrozen 0\n"])

        def changed():
            self.events.write_text(next(updates))
            return [(7, 2)]

        poller.poll.side_effect = changed
        with patch.object(lifecycle.select, "poll", return_value=poller):
            lifecycle.watch_owner(self.group, stop.set)
            self.assertTrue(stop.wait(2))
        self.assertEqual(poller.poll.call_count, 2)

    def test_socket_activation_is_for_this_process_only(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(lifecycle.activation_fd())
            os.environ.update(LISTEN_FDS="1", LISTEN_PID=str(os.getpid() + 1))
            self.assertIsNone(lifecycle.activation_fd())
            os.environ["LISTEN_PID"] = str(os.getpid())
            self.assertEqual(lifecycle.activation_fd(), 3)
            os.environ["LISTEN_FDS"] = "2"
            with self.assertRaises(RuntimeError):
                lifecycle.activation_fd()
