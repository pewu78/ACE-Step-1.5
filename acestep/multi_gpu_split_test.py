"""Unit tests for dual-GPU DiT / 5Hz LM splitting and indexed CUDA handling."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from acestep.core.generation.handler.init_service_orchestrator import InitServiceOrchestratorMixin
from acestep.gpu_config import get_lm_gpu_memory_ratio, get_split_gpu_config
from acestep.llm_backend_compat import get_vllm_preflight_warning
from acestep.llm_inference import LLMHandler
from acestep.ui.gradio.events.generation.service_init import init_service_wrapper, on_device_change


class _FakeDitOrchestrator(InitServiceOrchestratorMixin):
    """Minimal host for testing ``initialize_service`` dtype selection."""

    def _resolve_initialize_device(self, requested_device: str) -> str: return requested_device
    def _configure_initialize_runtime(self, *, device: str, compile_model: bool, quantization): return compile_model, quantization, False
    def _validate_quantization_setup(self, **_kwargs) -> None: return None
    def _ensure_models_present(self, **_kwargs) -> None: return None
    def _sync_model_code_if_needed(self, *_args) -> None: return None
    def _load_main_model_from_checkpoint(self, **_kwargs) -> str:
        self.config = SimpleNamespace(_attn_implementation="sdpa")
        return "sdpa"
    def _load_vae_model(self, **_kwargs) -> str: return "vae"
    def _load_text_encoder_and_tokenizer(self, **_kwargs) -> str: return "text"
    def _initialize_mlx_backends(self, **_kwargs): return "disabled", "disabled"
    def _build_initialize_status_message(self, **_kwargs) -> str: return "ok"


class MultiGpuSplitTests(unittest.TestCase):
    """Verify dual-GPU split configuration, dtype/device routing, and UI behavior."""

    def test_get_split_gpu_config_16gb_plus_12gb_reaches_tier6b(self) -> None:
        """Splitting 16 GB DiT + 12 GB LM should resolve to tier6b with 4B LM."""
        mem_map = {0: 16.0, 1: 12.0}
        with patch("acestep.gpu_config.get_gpu_memory_gb", side_effect=lambda idx=0: mem_map[idx]), \
                patch("acestep.gpu_config.is_legacy_cuda_gpu", return_value=False):
            cfg = get_split_gpu_config("cuda:0", "cuda:1")

        self.assertEqual(cfg.tier, "tier6b")
        self.assertFalse(cfg.offload_to_cpu_default)
        self.assertFalse(cfg.offload_dit_to_cpu_default)
        self.assertFalse(cfg.quantization_default)
        self.assertEqual(cfg.max_batch_size_with_lm, 8)
        self.assertIn("acestep-5Hz-lm-4B", cfg.available_lm_models)

    def test_get_lm_gpu_memory_ratio_dedicated_gpu_omits_dit_reserve(self) -> None:
        """Dedicated LM GPU skips the 1.5 GB DiT reserve and queries the target index."""
        gb = 1024**3
        mock_cuda = MagicMock()
        mock_cuda.is_available.return_value = True
        mock_cuda.mem_get_info.return_value = (11 * gb, 12 * gb)
        mock_cuda.memory_allocated.return_value = 0
        mock_torch = MagicMock()
        mock_torch.cuda = mock_cuda

        with patch.dict(sys.modules, {"torch": mock_torch}):
            ratio, target = get_lm_gpu_memory_ratio(
                "acestep-5Hz-lm-4B", 12.0, device_index=1, reserve_for_dit=False
            )

        mock_cuda.mem_get_info.assert_called_once_with(1)
        mock_cuda.memory_allocated.assert_called_once_with(1)
        self.assertEqual(target, 8.0)
        self.assertAlmostEqual(ratio, (8.0 + 1.6 + 0.3) / 12.0, places=3)

    def test_dit_orchestrator_uses_bfloat16_on_indexed_cuda(self) -> None:
        """``initialize_service`` should select bfloat16 (not float32) on ``cuda:1``."""
        host = _FakeDitOrchestrator()
        with patch("acestep.core.generation.handler.init_service_orchestrator.gpu_config.is_rocm_available", return_value=False), \
                patch("acestep.core.generation.handler.init_service_orchestrator.gpu_config.cuda_supports_bfloat16", return_value=True) as bf16_mock:
            _msg, ok = host.initialize_service(project_root="K:/fake", config_path="acestep-v15-turbo", device="cuda:1")

        self.assertTrue(ok)
        self.assertEqual(host.dtype, torch.bfloat16)
        bf16_mock.assert_called_once_with(1)

    def test_vllm_preflight_warning_recognizes_indexed_cuda(self) -> None:
        """Windows Triton preflight should treat ``cuda:1`` identically to ``cuda``."""
        with patch("acestep.llm_backend_compat._has_working_triton_installation", return_value=False):
            warning = get_vllm_preflight_warning(device="cuda:1", platform="win32")
        self.assertIsNotNone(warning)
        self.assertIn("Triton", warning)

    def test_llm_handler_initialize_passes_device_id_to_nanovllm(self) -> None:
        """``LLMHandler.initialize`` on ``cuda:1`` keeps bf16 + vLLM and sets ``device_id=1``."""
        handler = LLMHandler()
        fake_llm_cls = MagicMock()
        fake_nanovllm = types.SimpleNamespace(LLM=fake_llm_cls, SamplingParams=MagicMock())
        fake_config_mod = types.SimpleNamespace(Config=sys.modules["nanovllm.config"].Config if "nanovllm.config" in sys.modules else __import__("nanovllm.config", fromlist=["Config"]).Config)

        with patch("os.path.exists", return_value=True), \
                patch("acestep.llm_inference.AutoTokenizer.from_pretrained", return_value=MagicMock()), \
                patch("acestep.llm_inference.get_global_gpu_config", return_value=SimpleNamespace(max_duration_with_lm=480, tier="tier6b")), \
                patch("acestep.llm_inference.MetadataConstrainedLogitsProcessor"), \
                patch("acestep.llm_inference.get_vllm_preflight_warning", return_value=None), \
                patch("acestep.llm_inference.get_gpu_memory_gb", return_value=12.0), \
                patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=2), \
                patch("torch.cuda.device"), \
                patch("torch.cuda.empty_cache"), \
                patch("torch.cuda.synchronize"), \
                patch("torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 3060"), \
                patch("torch.cuda.mem_get_info", return_value=(11 * 1024**3, 12 * 1024**3)), \
                patch.object(handler, "get_gpu_memory_utilization", return_value=(0.825, False)), \
                patch.dict(sys.modules, {"nanovllm": fake_nanovllm, "nanovllm.config": fake_config_mod}):
            status, ok = handler.initialize(
                checkpoint_dir="K:/fake/checkpoints",
                lm_model_path="acestep-5Hz-lm-4B",
                backend="vllm",
                device="cuda:1",
                dedicated_gpu=True,
            )

        self.assertTrue(ok, status)
        self.assertEqual(handler.dtype, torch.bfloat16)
        self.assertEqual(handler.llm_backend, "vllm")
        self.assertEqual(fake_llm_cls.call_args.kwargs.get("device_id"), 1)

    def test_init_service_wrapper_routes_split_devices_and_non_target_single_gpu(self) -> None:
        """``init_service_wrapper`` passes ``dedicated_gpu=True`` only when split."""
        dit_handler = MagicMock()
        dit_handler.initialize_service.return_value = ("ok", True)
        dit_handler.model = MagicMock()
        dit_handler.is_turbo_model.return_value = True
        llm_handler = MagicMock()
        llm_handler.llm_initialized = True
        llm_handler.initialize.return_value = ("ok", True)

        mem_map = {0: 16.0, 1: 12.0}
        with patch("acestep.gpu_config.get_gpu_memory_gb", side_effect=lambda idx=0: mem_map[idx]), \
                patch("acestep.gpu_config.is_legacy_cuda_gpu", return_value=False), \
                patch("acestep.ui.gradio.events.generation.service_init.set_global_gpu_config"), \
                patch("torch.cuda.is_available", return_value=True):
            result = init_service_wrapper(
                dit_handler, llm_handler, None, "acestep-v15-turbo", "cuda:0",
                True, "acestep-5Hz-lm-4B", "vllm", False, False, False, False, False,
                lm_device="cuda:1",
            )

        self.assertEqual(dit_handler.initialize_service.call_args[0][2], "cuda:0")
        self.assertEqual(llm_handler.initialize.call_args.kwargs["device"], "cuda:1")
        self.assertTrue(llm_handler.initialize.call_args.kwargs["dedicated_gpu"])
        self.assertIn("split_gpus=(DiT=cuda:0, LM=cuda:1)", result[0])

        llm_handler.initialize.reset_mock()
        with patch("acestep.ui.gradio.events.generation.service_init.get_global_gpu_config", return_value=SimpleNamespace(available_lm_models=["acestep-5Hz-lm-1.7B"], lm_backend_restriction="all", tier="tier6a", gpu_memory_gb=16.0, max_duration_with_lm=480, max_duration_without_lm=600, max_batch_size_with_lm=4, max_batch_size_without_lm=8)), \
                patch("torch.cuda.is_available", return_value=True):
            init_service_wrapper(
                dit_handler, llm_handler, None, "acestep-v15-turbo", "cuda",
                True, "acestep-5Hz-lm-1.7B", "vllm", False, True, False, True, True,
                lm_device="same",
            )
        self.assertFalse(llm_handler.initialize.call_args.kwargs["dedicated_gpu"])

    def test_on_device_change_split_and_cpu(self) -> None:
        """``on_device_change`` selects tier6b for dual GPUs and preserves CPU fallback."""
        mem_map = {0: 16.0, 1: 12.0}
        with patch("acestep.gpu_config.get_gpu_memory_gb", side_effect=lambda idx=0: mem_map[idx]), \
                patch("acestep.ui.gradio.events.generation.service_init.get_gpu_memory_gb", side_effect=lambda idx=0: mem_map[idx]), \
                patch("acestep.ui.gradio.events.generation.service_init.get_gpu_device_name", side_effect=lambda idx=0: f"GPU{idx}"), \
                patch("acestep.gpu_config.is_legacy_cuda_gpu", return_value=False), \
                patch("acestep.ui.gradio.events.generation.service_init.set_global_gpu_config"), \
                patch("torch.cuda.is_available", return_value=True):
            updates = on_device_change("cuda:0", "cuda:1", llm_handler=None)
        self.assertFalse(updates[0]["value"])  # offload_to_cpu
        self.assertFalse(updates[3]["value"])  # quantization
        self.assertEqual(updates[-1]["value"], "tier6b")

        with patch("acestep.ui.gradio.events.generation.service_init.set_global_gpu_config"), \
                patch("acestep.gpu_config.is_legacy_cuda_gpu", return_value=False):
            cpu_updates = on_device_change("cpu", "same", llm_handler=None)
        self.assertEqual(cpu_updates[-1]["value"], "tier1")

    def test_load_pytorch_model_loads_in_target_dtype_without_fp32_gpu_transfer(self) -> None:
        """``_load_pytorch_model`` loads in ``self.dtype`` and transfers with ``dtype``."""
        handler = LLMHandler()
        handler.dtype = torch.bfloat16
        handler.offload_to_cpu = False
        mock_model = MagicMock()
        mock_model.to.return_value = mock_model
        with patch("acestep.llm_inference.AutoModelForCausalLM.from_pretrained", return_value=mock_model) as from_pt:
            ok, _msg = handler._load_pytorch_model("K:/fake/lm", "cuda:1")
        self.assertTrue(ok)
        self.assertEqual(from_pt.call_args.kwargs.get("dtype"), torch.bfloat16)
        mock_model.to.assert_called_once_with(device="cuda:1", dtype=torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
