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

"""Piecewise CUDA graphs on AMD: the opt-in switch and the platform's backend class."""

from types import SimpleNamespace

import pytest

pytest.importorskip("sglang")

from sglang_fl.platform import PlatformFL

ENV = "SGLANG_FL_AMD_PIECEWISE_CUDA_GRAPH"


def _args(**over):
    args = dict(
        attention_backend="triton",
        mm_attention_backend=None,
        disable_piecewise_cuda_graph=False,
        enforce_piecewise_cuda_graph=False,
        piecewise_cuda_graph_compiler="inductor",
        piecewise_cuda_graph_tokens=None,
    )
    args.update(over)
    return SimpleNamespace(**args)


def _platform(vendor="amd"):
    platform = PlatformFL.__new__(PlatformFL)
    platform._vendor_name = vendor
    platform._device_type = "cuda"
    return platform


def test_piecewise_graphs_stay_off_without_the_switch(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    args = _args()
    _platform().apply_server_args_defaults(args)
    assert args.enforce_piecewise_cuda_graph is False


def test_switch_enforces_piecewise_graphs_with_the_eager_compiler(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    args = _args()
    _platform().apply_server_args_defaults(args)
    assert args.enforce_piecewise_cuda_graph is True
    assert args.piecewise_cuda_graph_compiler == "eager"
    assert args.piecewise_cuda_graph_tokens == [64, 128, 256, 384, 512, 768, 1024, 1536, 2048]


def test_explicit_token_sizes_are_kept(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    args = _args(piecewise_cuda_graph_tokens=[128, 512])
    _platform().apply_server_args_defaults(args)
    assert args.piecewise_cuda_graph_tokens == [128, 512]


def test_explicit_disable_wins_over_the_switch(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    args = _args(disable_piecewise_cuda_graph=True)
    _platform().apply_server_args_defaults(args)
    assert args.enforce_piecewise_cuda_graph is False


def test_other_vendors_are_not_affected(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    args = _args()
    _platform("metax").apply_server_args_defaults(args)
    assert args.enforce_piecewise_cuda_graph is False


def test_platform_names_the_cuda_piecewise_backend():
    from sglang.srt.compilation.cuda_piecewise_backend import CUDAPiecewiseBackend

    assert _platform().get_piecewise_backend_cls() is CUDAPiecewiseBackend
