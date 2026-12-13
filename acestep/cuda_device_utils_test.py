"""Unit tests for shared CUDA device parsing, validation, and UI choice helpers."""

import argparse
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from acestep import cuda_device_utils
from acestep.cuda_device_utils import (
    are_split_cuda_devices,
    build_device_dropdown_choices,
    cuda_device_supports_flash_attn,
    get_cuda_device_index,
    is_cuda_device,
    resolve_lm_device,
    validate_cuda_device_index,
    validate_device_arg,
)


class CudaDeviceUtilsTests(unittest.TestCase):
    """Tests for ``acestep.cuda_device_utils``."""

    def test_is_cuda_device(self) -> None:
        """It identifies valid CUDA strings and torch.device values while rejecting others."""
        self.assertTrue(is_cuda_device("cuda"))
        self.assertTrue(is_cuda_device("cuda:0"))
        self.assertTrue(is_cuda_device("cuda:1"))
        self.assertTrue(is_cuda_device(torch.device("cuda:1")))
        for non_cuda in (None, "auto", "cpu", "mps", "xpu", "cuda:abc", ":0", "cuda:-1"):
            self.assertFalse(is_cuda_device(non_cuda))

    def test_get_cuda_device_index(self) -> None:
        """It parses explicit CUDA indices and returns default otherwise."""
        self.assertEqual(get_cuda_device_index("cuda"), 0)
        self.assertEqual(get_cuda_device_index("cuda:1"), 1)
        self.assertEqual(get_cuda_device_index(torch.device("cuda", 2)), 2)
        self.assertEqual(get_cuda_device_index("cpu", default=0), 0)

    def test_validate_cuda_device_index(self) -> None:
        """It clamps out-of-range indices to cuda:0 and tolerates mocked device_count."""
        with patch("torch.cuda.is_available", return_value=True):
            with patch("torch.cuda.device_count", return_value=2):
                self.assertEqual(validate_cuda_device_index("cuda:1"), "cuda:1")
                self.assertEqual(validate_cuda_device_index("cuda:5"), "cuda:0")
            with patch("torch.cuda.device_count", return_value=MagicMock()):
                self.assertEqual(validate_cuda_device_index("cuda:1"), "cuda:1")

    def test_resolve_lm_device(self) -> None:
        """It resolves None, empty, or 'same' to the DiT device."""
        self.assertEqual(resolve_lm_device(None, "cuda:0"), "cuda:0")
        self.assertEqual(resolve_lm_device("", "cuda:0"), "cuda:0")
        self.assertEqual(resolve_lm_device("same", "cuda:0"), "cuda:0")
        self.assertEqual(resolve_lm_device("SAME", "cuda:0"), "cuda:0")
        self.assertEqual(resolve_lm_device("cuda:1", "cuda:0"), "cuda:1")

    def test_are_split_cuda_devices(self) -> None:
        """It detects distinct CUDA devices including 'auto' -> 'cuda:0'."""
        with patch("torch.cuda.is_available", return_value=True):
            self.assertTrue(are_split_cuda_devices("cuda:0", "cuda:1"))
            self.assertTrue(are_split_cuda_devices("auto", "cuda:1"))
            self.assertFalse(are_split_cuda_devices("cuda:0", "cuda:0"))
            self.assertFalse(are_split_cuda_devices("cpu", "cuda:1"))

    def test_build_device_dropdown_choices(self) -> None:
        """It adds indexed CUDA GPUs on multi-GPU hosts and prepends Same as DiT."""
        with patch("acestep.cuda_device_utils.list_cuda_devices", return_value=[(0, "RTX 4070", 16.0)]):
            single = build_device_dropdown_choices(include_same=False)
            self.assertNotIn("cuda:0", [val for _, val in single])

        multi_list = [(0, "RTX 4070 Ti SUPER", 16.0), (1, "RTX 3060", 12.0)]
        with patch("acestep.cuda_device_utils.list_cuda_devices", return_value=multi_list):
            multi = build_device_dropdown_choices(include_same=True)
            values = [val for _, val in multi]
            self.assertEqual(values[0], "same")
            self.assertIn("cuda:0", values)
            self.assertIn("cuda:1", values)
            props = SimpleNamespace(choices=multi)
            self.assertEqual(len(props.choices), 8)

    def test_validate_device_arg(self) -> None:
        """It validates CLI device strings and rejects malformed names."""
        self.assertEqual(validate_device_arg("auto"), "auto")
        self.assertEqual(validate_device_arg("cuda"), "cuda")
        self.assertEqual(validate_device_arg("cuda:1"), "cuda:1")
        self.assertEqual(validate_device_arg("same", allow_same=True), "same")
        for bad in ("cuda:abc", "tpu"):
            with self.assertRaises(argparse.ArgumentTypeError):
                validate_device_arg(bad)
        with self.assertRaises(argparse.ArgumentTypeError):
            validate_device_arg("same", allow_same=False)

    def test_cuda_device_supports_flash_attn(self) -> None:
        """It probes flash_attn kernels per GPU index, caches results, and handles stubs."""
        cuda_device_utils._FLASH_ATTN_DEVICE_SUPPORT.clear()
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.get_device_capability", return_value=(8, 6)), \
                patch("torch.cuda.device"), \
                patch("torch.cuda.synchronize"), \
                patch("torch.empty", return_value=MagicMock()):
            with patch.dict(sys.modules, {"flash_attn": SimpleNamespace()}):
                self.assertTrue(cuda_device_supports_flash_attn(0))

            ok_mod = SimpleNamespace(flash_attn_func=MagicMock())
            with patch.dict(sys.modules, {"flash_attn": ok_mod}):
                self.assertTrue(cuda_device_supports_flash_attn(0))
                self.assertTrue(cuda_device_supports_flash_attn(0))
                ok_mod.flash_attn_func.assert_called_once()

            bad_mod = SimpleNamespace(
                flash_attn_func=MagicMock(side_effect=RuntimeError("no kernel image"))
            )
            with patch.dict(sys.modules, {"flash_attn": bad_mod}):
                self.assertFalse(cuda_device_supports_flash_attn(1))
                self.assertFalse(cuda_device_supports_flash_attn(1))
                bad_mod.flash_attn_func.assert_called_once()
        cuda_device_utils._FLASH_ATTN_DEVICE_SUPPORT.clear()


if __name__ == "__main__":
    unittest.main()
