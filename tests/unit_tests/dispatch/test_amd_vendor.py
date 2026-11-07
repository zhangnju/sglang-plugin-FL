# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Tests for the AMD ROCm vendor backend and its fused-MoE patch.
# Only the hardware layer (torch.version.hip, torch.cuda, current_platform) and
# sglang / FlagGems modules are mocked.

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

AMD_OPS = {
    "fused_moe",
    "chunk_gated_delta_rule",
    "fused_recurrent_gated_delta_rule",
    "fused_recurrent_gated_delta_rule_packed_decode",
}


def _platform_modules(vendor_name):
    return {
        "sglang.srt.platforms": MagicMock(
            current_platform=SimpleNamespace(_vendor_name=vendor_name)
        )
    }


@pytest.fixture
def amd_backend_cls():
    from sglang_fl.dispatch.backends.vendor.amd.amd import AmdBackend

    AmdBackend._available = None
    yield AmdBackend
    AmdBackend._available = None


@pytest.mark.parametrize(
    "hip, vendor, expected",
    [("7.2", "amd", True), ("7.2", "hygon", False), (None, "amd", False)],
)
def test_amd_backend_availability(amd_backend_cls, hip, vendor, expected):
    with patch.object(torch.version, "hip", hip), patch(
        "torch.cuda.is_available", return_value=True
    ), patch.dict("sys.modules", _platform_modules(vendor)):
        assert amd_backend_cls().is_available() is expected


def test_register_builtins_wires_availability(amd_backend_cls):
    from sglang_fl.dispatch.backends.vendor.amd.register_ops import register_builtins

    registry = MagicMock()
    register_builtins(registry)
    impls = registry.register_many.call_args.args[0]

    # The radeon_ops-backed ops (gemma_rms_norm, topk) have their own tests in
    # test_amd_radeon_ops.py; here only the ops that need no extra library.
    core = [impl for impl in impls if impl.op_name in AMD_OPS]
    assert {impl.op_name for impl in core} == AMD_OPS
    assert all(impl.impl_id == "vendor.amd" and impl.vendor == "amd" for impl in impls)
    for available in (True, False):
        amd_backend_cls._available = available
        assert all(impl.is_available() is available for impl in core)


# ---------------------------------------------------------------- patch.py


class _StubLike:
    """Mimics an import-only stub: every attribute lookup returns a truthy object."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _StubLike()

    def __call__(self, *args, **kwargs):
        raise RuntimeError("stub called")


@pytest.fixture
def amd_patch(monkeypatch):
    from sglang_fl.dispatch.backends.vendor.amd import patch as amd_patch

    monkeypatch.setattr(amd_patch, "_use_flaggems_cache", {})
    return amd_patch


@pytest.fixture
def fake_triton_utils(monkeypatch):
    pkg = "sglang.srt.layers.moe.moe_runner.triton_utils"
    align = types.ModuleType(f"{pkg}.moe_align_block_size")
    align.sgl_moe_align_block_size = _StubLike()
    fused = types.ModuleType(f"{pkg}.fused_moe")
    fused.silu_and_mul = MagicMock(name="sgl_silu_and_mul")
    fused.gelu_and_mul = MagicMock(name="sgl_gelu_and_mul")
    monkeypatch.setitem(sys.modules, align.__name__, align)
    monkeypatch.setitem(sys.modules, fused.__name__, fused)
    monkeypatch.setattr(torch.version, "hip", "7.2")
    return align, fused


def test_patch_wraps_stub_like_originals_once(amd_patch, fake_triton_utils):
    align, fused = fake_triton_utils
    originals = (align.sgl_moe_align_block_size, fused.silu_and_mul, fused.gelu_and_mul)

    amd_patch.patch()
    wrapped = (align.sgl_moe_align_block_size, fused.silu_and_mul, fused.gelu_and_mul)
    amd_patch.patch()

    assert all(w is not o for w, o in zip(wrapped, originals))
    assert all(getattr(w, "_flagos_amd_patched", False) is True for w in wrapped)
    assert (
        align.sgl_moe_align_block_size,
        fused.silu_and_mul,
        fused.gelu_and_mul,
    ) == wrapped


def test_patch_is_noop_without_hip(amd_patch, fake_triton_utils):
    _align, fused = fake_triton_utils
    original = fused.silu_and_mul
    with patch.object(torch.version, "hip", None):
        amd_patch.patch()
    assert fused.silu_and_mul is original


@pytest.mark.parametrize(
    "arch, expected",
    [("gfx1201", True), ("gfx942:sramecc+:xnack-", False), ("gfx950", False)],
)
def test_use_flaggems_by_arch(amd_patch, arch, expected):
    props = SimpleNamespace(gcnArchName=arch)
    with patch("torch.cuda.get_device_properties", return_value=props):
        assert amd_patch._use_flaggems(torch.device("cuda", 0)) is expected


def test_moe_align_routes_by_arch(amd_patch, monkeypatch):
    from sglang_fl.dispatch.backends.vendor.amd import radeon

    # this one is about FlagGems against sgl_kernel; radeon_ops' kernel has its own tests
    monkeypatch.setattr(radeon, "feature_enabled", lambda name: False)
    gems = MagicMock()
    monkeypatch.setitem(
        sys.modules,
        "flag_gems.fused.moe_align_block_size",
        SimpleNamespace(moe_align_block_size_triton=gems),
    )
    original = MagicMock()
    wrapped = amd_patch._wrap_moe_align_block_size(original)
    topk_ids = SimpleNamespace(device=torch.device("cuda", 0))
    args = (topk_ids, 257, 16, "sorted", "experts", "ntp")

    monkeypatch.setattr(amd_patch, "_use_flaggems", lambda device: True)
    wrapped(*args, "cumsum", True)
    gems.assert_called_once_with(*args)
    original.assert_not_called()

    monkeypatch.setattr(amd_patch, "_use_flaggems", lambda device: False)
    wrapped(*args, "cumsum", True)
    original.assert_called_once_with(*args, "cumsum", True)


def test_silu_and_mul_splits_gate_and_up(amd_patch, monkeypatch):
    gems_out = MagicMock(side_effect=lambda a, b, out: out.copy_(a * b))
    monkeypatch.setitem(
        sys.modules,
        "flag_gems.fused.silu_and_mul",
        SimpleNamespace(silu_and_mul_out=gems_out),
    )
    monkeypatch.setattr(amd_patch, "_use_flaggems", lambda device: True)
    original = MagicMock()
    wrapped = amd_patch._wrap_silu_and_mul(original)

    x = torch.arange(8.0).view(2, 4)
    out = torch.empty(2, 2)
    wrapped(x, out)
    assert torch.equal(out, x[:, :2] * x[:, 2:])

    wrapped(x, out, expert_ids=None)
    original.assert_called_once()


# ------------------------------------------------ packaged MoE kernel configs


@pytest.fixture
def fake_moe_config_module(monkeypatch, tmp_path):
    """A stand-in for sglang's fused_moe_triton_config with a tuned file in tmp_path."""
    from sglang_fl.dispatch.backends.vendor.amd import patch as amd_patch

    module = types.ModuleType("fake_fused_moe_triton_config")
    module.triton = SimpleNamespace(__version__="3.6.0")
    module.get_config_file_name = lambda E, N, dtype, block, pcq, down_moe=False: (
        f"E={E},N={N},device_name=AMD_Radeon_Graphics{'_down' if down_moe else ''}.json"
    )
    calls = []

    def original(E, N, dtype, block_n=0, block_k=0, per_channel_quant=False, down_moe=False):
        calls.append((E, N, down_moe))
        return None

    original.__module__ = module.__name__
    monkeypatch.setitem(sys.modules, module.__name__, module)
    cfg_dir = tmp_path / "triton_3_6_0"
    cfg_dir.mkdir()
    (cfg_dir / "E=256,N=128,device_name=AMD_Radeon_Graphics.json").write_text(
        '{"16": {"BLOCK_SIZE_M": 16}, "4096": {"BLOCK_SIZE_M": 64}}'
    )
    monkeypatch.setattr(amd_patch, "_MOE_CONFIG_DIR", tmp_path)
    monkeypatch.delenv("SGLANG_MOE_CONFIG_DIR", raising=False)
    return amd_patch, original, calls


def _on_arch(arch):
    return patch(
        "torch.cuda.get_device_properties", return_value=SimpleNamespace(gcnArchName=arch)
    ), patch("torch.cuda.current_device", return_value=0)


def test_packaged_moe_config_used_on_gfx1201(fake_moe_config_module):
    amd_patch, original, calls = fake_moe_config_module
    wrapped = amd_patch._wrap_get_moe_configs(original)
    props, dev = _on_arch("gfx1201")
    with props, dev:
        assert wrapped(256, 128, None, 0, 0) == {
            16: {"BLOCK_SIZE_M": 16},
            4096: {"BLOCK_SIZE_M": 64},
        }
        # no file for other shapes or for the down projection: sglang's own lookup runs
        assert wrapped(128, 128, None, 0, 0) is None
        assert wrapped(256, 128, None, 0, 0, False, True) is None
    assert calls == [(128, 128, False), (256, 128, True)]


@pytest.mark.parametrize("arch", ["gfx1100", "gfx942:sramecc+:xnack-"])
def test_packaged_moe_config_skipped_on_other_archs(fake_moe_config_module, arch):
    amd_patch, original, calls = fake_moe_config_module
    wrapped = amd_patch._wrap_get_moe_configs(original)
    props, dev = _on_arch(arch)
    with props, dev:
        assert wrapped(256, 128, None, 0, 0) is None
    assert calls == [(256, 128, False)]


def test_packaged_moe_config_yields_to_user_dir(fake_moe_config_module, monkeypatch):
    amd_patch, original, calls = fake_moe_config_module
    monkeypatch.setenv("SGLANG_MOE_CONFIG_DIR", "/somewhere/else")
    wrapped = amd_patch._wrap_get_moe_configs(original)
    props, dev = _on_arch("gfx1201")
    with props, dev:
        assert wrapped(256, 128, None, 0, 0) is None
    assert calls == [(256, 128, False)]


def test_packaged_moe_config_file_is_valid_and_shipped():
    from sglang_fl.dispatch.backends.vendor.amd import patch as amd_patch

    path = (
        amd_patch._MOE_CONFIG_DIR
        / "triton_3_6_0"
        / "E=256,N=128,device_name=AMD_Radeon_Graphics.json"
    )
    configs = {int(k): v for k, v in __import__("json").loads(path.read_text()).items()}
    assert sorted(configs) == [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    for cfg in configs.values():
        assert {"BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M"} <= set(cfg)


# ------------------------------------------------ radeon_ops moe_align_block_size


def _ids(numel=256, dtype=torch.int32):
    return torch.zeros(numel // 8, 8, dtype=dtype)


def _align_args(topk_ids, num_experts=257):
    return (
        topk_ids,
        num_experts,
        16,
        torch.empty(1),
        torch.empty(1),
        torch.empty(1),
    )


@pytest.fixture
def radeon_align(amd_patch, monkeypatch):
    from sglang_fl.dispatch.backends.vendor.amd import radeon

    calls = []
    monkeypatch.setattr(radeon, "feature_enabled", lambda name: name == "moe_align")
    monkeypatch.setattr(radeon, "run_moe_align_into", lambda *a: calls.append(a))
    return amd_patch, calls


def test_radeon_align_runs_for_small_int32_batches(radeon_align):
    amd_patch, calls = radeon_align
    args = _align_args(_ids())
    assert amd_patch._radeon_align(*args) is True
    assert calls == [args]


@pytest.mark.parametrize(
    "ids, experts",
    [
        (_ids(dtype=torch.int64), 257),  # the kernel reads int32
        (_ids(16 * 1024), 257),  # above the numel cut-off: FlagGems is as fast
        (_ids(), 600),  # more experts than the kernel keeps in LDS
        (torch.zeros(8, 16, dtype=torch.int32)[:, ::2], 257),  # not contiguous
    ],
)
def test_radeon_align_declines_unsupported_inputs(radeon_align, ids, experts):
    amd_patch, calls = radeon_align
    assert amd_patch._radeon_align(*_align_args(ids, experts)) is False
    assert calls == []


def test_radeon_align_off_without_the_feature(amd_patch, monkeypatch):
    from sglang_fl.dispatch.backends.vendor.amd import radeon

    monkeypatch.setattr(radeon, "feature_enabled", lambda name: False)
    assert amd_patch._radeon_align(*_align_args(_ids())) is False


def test_moe_align_wrapper_prefers_radeon_then_flaggems(radeon_align, monkeypatch):
    amd_patch, calls = radeon_align
    gems = MagicMock()
    monkeypatch.setitem(
        sys.modules,
        "flag_gems.fused.moe_align_block_size",
        SimpleNamespace(moe_align_block_size_triton=gems),
    )
    monkeypatch.setattr(amd_patch, "_use_flaggems", lambda device: True)
    wrapped = amd_patch._wrap_moe_align_block_size(MagicMock())

    wrapped(*_align_args(_ids()))
    assert len(calls) == 1
    gems.assert_not_called()

    wrapped(*_align_args(_ids(16 * 1024)))  # out of range for radeon -> FlagGems
    assert len(calls) == 1
    gems.assert_called_once()


# ------------------------------------------------------------- weak_ref_tensor


def test_weak_ref_tensor_shares_memory_without_owning_it(amd_patch):
    t = torch.arange(12.0).view(3, 4)[:, 1:3]  # a view that does not start at its storage
    w = amd_patch._weak_ref_tensor(t)
    assert w.data_ptr() == t.data_ptr() and w.shape == t.shape and w.stride() == t.stride()
    t.add_(100)
    assert torch.equal(w, t)  # same memory
    del w  # dropping the weak reference must leave the original intact
    assert torch.equal(t, torch.arange(12.0).view(3, 4)[:, 1:3] + 100)


def test_weak_ref_tensor_passes_non_tensors_through(amd_patch):
    assert amd_patch._weak_ref_tensor(7) == 7  # symbolic shapes travel between pieces


def test_weak_ref_tensor_falls_back_once_the_stub_raises(amd_patch):
    calls = []

    def stub(tensor):
        calls.append(1)
        raise RuntimeError("stub: sgl_kernel.weak_ref_tensor is unavailable on this GPU")

    wrapped = amd_patch._wrap_weak_ref_tensor(stub)
    t = torch.zeros(4)
    assert wrapped(t).data_ptr() == t.data_ptr()
    wrapped(t)
    assert calls == [1]  # the stub is not asked again

    real = amd_patch._wrap_weak_ref_tensor(lambda tensor: "native")
    assert real(t) == "native"

    other = amd_patch._wrap_weak_ref_tensor(lambda tensor: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        other(t)


# ------------------------------------------------- piecewise graph guard filter


def test_guard_filter_is_added_to_the_compile_call_and_leaves_the_rest(amd_patch):
    seen = {}
    real = SimpleNamespace(
        compile=lambda *a, **k: seen.update(args=a, kwargs=k) or "compiled",
        compiler=SimpleNamespace(skip_guard_on_all_nn_modules_unsafe="filter"),
        nn="torch.nn",
    )
    proxy = amd_patch._TorchWithGuardFilter(real)

    assert proxy.compile("fn", fullgraph=True, backend="b") == "compiled"
    assert seen["args"] == ("fn",)
    assert seen["kwargs"] == {"fullgraph": True, "backend": "b", "options": {"guard_filter_fn": "filter"}}
    assert proxy.nn == "torch.nn"  # everything else is torch itself

    proxy.compile("fn", options={"guard_filter_fn": "mine", "x": 1})
    assert seen["kwargs"]["options"] == {"guard_filter_fn": "mine", "x": 1}  # a caller's choice wins


def test_guard_filter_is_installed_only_when_the_switch_is_on(amd_patch, monkeypatch):
    module = types.ModuleType("sglang.srt.compilation.compile")
    module.torch = torch
    monkeypatch.setitem(sys.modules, "sglang.srt.compilation.compile", module)

    monkeypatch.delenv("SGLANG_FL_AMD_PIECEWISE_CUDA_GRAPH", raising=False)
    amd_patch._patch_piecewise_guards()
    assert module.torch is torch

    monkeypatch.setenv("SGLANG_FL_AMD_PIECEWISE_CUDA_GRAPH", "1")
    amd_patch._patch_piecewise_guards()
    assert isinstance(module.torch, amd_patch._TorchWithGuardFilter)
    first = module.torch
    amd_patch._patch_piecewise_guards()
    assert module.torch is first  # not wrapped twice
