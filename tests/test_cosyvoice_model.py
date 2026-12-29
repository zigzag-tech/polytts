import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from cosyvoice_model import load_model


class CosyVoiceLoadTest(unittest.TestCase):
    def test_normal_load_without_a_local_snapshot(self):
        factory = Mock()
        with patch.dict(os.environ, {"COSYVOICE_WETEXT_DIR": ""}):
            self.assertIs(load_model(factory, "model"), factory.return_value)
        factory.assert_called_once_with(model_dir="model")

    def test_explicit_snapshot_skips_network_and_restores_resolver(self):
        remote = Mock(side_effect=AssertionError("network access"))
        module = SimpleNamespace(snapshot_download=remote)
        model = SimpleNamespace(frontend=SimpleNamespace(text_frontend="wetext"))

        def factory(model_dir):
            self.assertEqual(model_dir, "model")
            self.assertEqual(module.snapshot_download("pengzhendong/wetext"), "/snapshot")
            return model

        with patch.dict(os.environ, {"COSYVOICE_WETEXT_DIR": "/snapshot"}), \
                patch.dict(sys.modules, {"wetext": SimpleNamespace(wetext=module)}):
            self.assertIs(load_model(factory, "model"), model)
        self.assertIs(module.snapshot_download, remote)
        remote.assert_not_called()

    def test_missing_normalization_is_an_error_in_local_mode(self):
        remote = Mock()
        module = SimpleNamespace(snapshot_download=remote)
        no_frontend = SimpleNamespace(frontend=SimpleNamespace(text_frontend=""))
        with patch.dict(os.environ, {"COSYVOICE_WETEXT_DIR": "/missing"}), \
                patch.dict(sys.modules, {"wetext": SimpleNamespace(wetext=module)}):
            with self.assertRaisesRegex(RuntimeError, "WeText"):
                load_model(Mock(return_value=no_frontend), "model")
        self.assertIs(module.snapshot_download, remote)

    def test_failed_load_does_not_leave_a_patched_resolver(self):
        remote = Mock()
        module = SimpleNamespace(snapshot_download=remote)
        with patch.dict(os.environ, {"COSYVOICE_WETEXT_DIR": "/snapshot"}), \
                patch.dict(sys.modules, {"wetext": SimpleNamespace(wetext=module)}):
            with self.assertRaises(OSError):
                load_model(Mock(side_effect=OSError), "model")
        self.assertIs(module.snapshot_download, remote)
