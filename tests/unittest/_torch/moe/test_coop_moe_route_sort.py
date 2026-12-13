# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for ``cuda.coop.cutlass`` fused MoE routing and ``MoESortTables`` kernels."""

from __future__ import annotations

import glob
import importlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import types
from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F


def _import_modules():
    """Import TRT-LLM routing + coop kernel modules (with lightweight fallback if C++ bindings are unbuilt)."""
    try:
        from tensorrt_llm._torch import cute_dsl_utils
        from tensorrt_llm._torch.moe.fused_moe import routing as routing_mod
        from tensorrt_llm._torch.moe.kernels import coop_moe_route_sort as coop_mod

        return cute_dsl_utils, coop_mod, routing_mod
    except (ImportError, RuntimeError):
        repo_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
        )
        if "tensorrt_llm" in sys.modules and not hasattr(
            sys.modules["tensorrt_llm"], "__path__"
        ):
            del sys.modules["tensorrt_llm"]

        pkg = types.ModuleType("tensorrt_llm")
        pkg.__path__ = [os.path.join(repo_root, "tensorrt_llm")]
        sys.modules["tensorrt_llm"] = pkg

        ver_mod = types.ModuleType("tensorrt_llm.version")
        ver_mod.__version__ = "1.3.0rc0"
        sys.modules["tensorrt_llm.version"] = ver_mod

        log_mod = types.ModuleType("tensorrt_llm.logger")
        py_logger = logging.getLogger("tensorrt_llm_test")

        class _LoggerShim:
            def __init__(self):
                self._once = set()

            def info(self, msg):
                py_logger.info(msg)

            def debug(self, msg):
                py_logger.debug(msg)

            def warning(self, msg):
                py_logger.warning(msg)

            def warning_once(self, msg, key=None):
                if key not in self._once:
                    self._once.add(key)
                    py_logger.warning(msg)

        log_mod.logger = _LoggerShim()
        sys.modules["tensorrt_llm.logger"] = log_mod

        utils_mod = types.ModuleType("tensorrt_llm._utils")
        utils_mod.get_sm_version = lambda: (
            torch.cuda.get_device_capability()[0] * 10
            + torch.cuda.get_device_capability()[1]
            if torch.cuda.is_available()
            else 0
        )
        utils_mod.is_sm_100f = lambda: (
            torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10
        )
        sys.modules["tensorrt_llm._utils"] = utils_mod

        llmapi_pkg = types.ModuleType("tensorrt_llm.llmapi")
        llmapi_pkg.__path__ = []
        sys.modules["tensorrt_llm.llmapi"] = llmapi_pkg
        llmapi_utils = types.ModuleType("tensorrt_llm.llmapi.utils")
        llmapi_utils.enable_llm_debug = lambda: False
        sys.modules["tensorrt_llm.llmapi.utils"] = llmapi_utils

        for subpkg, rel in (
            ("tensorrt_llm._torch", "tensorrt_llm/_torch"),
            ("tensorrt_llm._torch.moe", "tensorrt_llm/_torch/moe"),
            ("tensorrt_llm._torch.moe.kernels", "tensorrt_llm/_torch/moe/kernels"),
            ("tensorrt_llm._torch.moe.fused_moe", "tensorrt_llm/_torch/moe/fused_moe"),
        ):
            mod = types.ModuleType(subpkg)
            mod.__path__ = [os.path.join(repo_root, rel)]
            sys.modules[subpkg] = mod

        if "tensorrt_llm._torch.moe.fused_moe.impl_contract" not in sys.modules:
            ic_mod = types.ModuleType("tensorrt_llm._torch.moe.fused_moe.impl_contract")

            @dataclass(frozen=True)
            class MoESortTables:
                tile_size: int
                outputs: tuple[torch.Tensor, ...]

            ic_mod.MoESortTables = MoESortTables
            sys.modules["tensorrt_llm._torch.moe.fused_moe.impl_contract"] = ic_mod

        cute_dsl_utils = importlib.import_module("tensorrt_llm._torch.cute_dsl_utils")
        coop_mod = importlib.import_module(
            "tensorrt_llm._torch.moe.kernels.coop_moe_route_sort"
        )
        routing_mod = importlib.import_module(
            "tensorrt_llm._torch.moe.fused_moe.routing"
        )
        return cute_dsl_utils, coop_mod, routing_mod


cute_dsl_utils, coop_mod, routing_mod = _import_modules()

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not coop_mod.is_available(),
    reason="Requires CUDA GPU with nvidia-cutlass-dsl>=4.9 and cuda-coop-cutlass",
)


def _moe_sort_reference(
    token_selected_experts: torch.Tensor,
    local_expert_offset: int,
    local_num_experts: int,
    tile_tokens_dim: int,
) -> list[torch.Tensor]:
    """Exact stable counting-sort reference matching ``MoeSort.reference``."""
    ids = token_selected_experts
    dev = ids.device
    tile = tile_tokens_dim
    num_tokens, width = ids.shape
    num_expanded = num_tokens * width
    local = ids.reshape(-1).long() - local_expert_offset
    is_local = (local >= 0) & (local < local_num_experts)
    counts = torch.bincount(local[is_local], minlength=local_num_experts)
    tiles_per_expert = (counts + tile - 1) // tile
    num_tiles = int(tiles_per_expert.sum())
    first = min(local_num_experts, num_expanded)
    max_tiles = first + (num_expanded - first) // tile

    run_start = (torch.cumsum(tiles_per_expert, 0) - tiles_per_expert) * tile
    tile_expert = torch.repeat_interleave(
        torch.arange(local_num_experts, device=dev), tiles_per_expert
    )
    tile_idx = torch.arange(num_tiles, device=dev)
    mn_limit = torch.minimum(
        (tile_idx + 1) * tile, run_start[tile_expert] + counts[tile_expert]
    )

    expanded = torch.arange(num_expanded, device=dev)[is_local]
    expert = local[is_local]
    order = torch.sort(expert, stable=True).indices
    expanded, expert = expanded[order], expert[order]
    group_first = torch.cumsum(counts, 0) - counts
    within = torch.arange(expanded.numel(), device=dev) - group_first[expert]
    permuted = run_start[expert] + within

    t2e = torch.full((max_tiles,), -1, dtype=torch.int32, device=dev)
    t2e[:num_tiles] = tile_expert.to(torch.int32)
    t2mn = torch.full((max_tiles,), -1, dtype=torch.int32, device=dev)
    t2mn[:num_tiles] = mn_limit.to(torch.int32)
    e2p = torch.full((num_expanded,), -1, dtype=torch.int32, device=dev)
    e2p[expanded] = permuted.to(torch.int32)
    e2p = e2p.view(num_tokens, width)
    p2e = torch.full((max_tiles * tile,), -1, dtype=torch.int32, device=dev)
    p2e[permuted] = expanded.to(torch.int32)
    total_padded = torch.tensor([num_tiles * tile], dtype=torch.int32, device=dev)
    non_exiting = torch.tensor([num_tiles], dtype=torch.int32, device=dev)
    return [t2e, t2mn, e2p, p2e, total_padded, non_exiting]


def _assert_sort_tables_match(
    out: tuple[torch.Tensor, ...] | list[torch.Tensor],
    ref: list[torch.Tensor],
    *,
    expect_deterministic_order: bool = True,
) -> None:
    assert len(out) == len(ref) == 6
    for o, r in zip(out, ref):
        assert o.dtype == r.dtype == torch.int32
        assert o.shape == r.shape
    t2e, t2mn, e2p, p2e, total, n_tiles = out
    r_t2e, r_t2mn, r_e2p, r_p2e, r_total, r_n_tiles = ref

    assert torch.equal(n_tiles.cpu(), r_n_tiles.cpu())
    assert torch.equal(total.cpu(), r_total.cpu())
    n = int(r_n_tiles.item())
    assert torch.equal(t2e[:n], r_t2e[:n]), "tile_idx_to_expert_idx mismatch"
    assert torch.equal(t2mn[:n], r_t2mn[:n]), "tile_idx_to_mn_limit mismatch"

    real = r_p2e >= 0
    if expect_deterministic_order:
        # Our atomic-free coop radix sort preserves exact token/slot order within each expert run!
        assert torch.equal(e2p, r_e2p), "expanded_idx_to_permuted_idx mismatch"
        assert torch.equal(p2e[real], r_p2e[real]), "permuted_idx_to_expanded_idx mismatch"
    else:
        tile = p2e.numel() // max(1, t2e.numel())
        num_expanded = e2p.numel()
        rows = torch.nonzero(real).squeeze(1)
        run = r_t2e[rows // tile].long()
        got = p2e[real].long()
        assert torch.equal(
            torch.sort(run * num_expanded + got).values,
            run * num_expanded + r_p2e[real].long(),
        )


def _deterministic_topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k in FP32 with deterministic lowest-index tie-breaking (matching trtllmGen / coop)."""
    s = scores.float()
    idx = torch.argsort(-s, dim=-1, stable=True)[..., :k]
    vals = torch.gather(s, -1, idx)
    return vals, idx.to(torch.int32)


def _deepseek_v3_noaux_tc_ref(
    logits: torch.Tensor,
    bias: torch.Tensor,
    *,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference matching ``noaux_tc_op`` (``0.5*tanh(0.5*x)+0.5 + bias``, ties to lowest ID)."""
    scores = 0.5 * torch.tanh(0.5 * logits.float()) + 0.5
    scores_with_bias = scores + bias.float()
    m, e = scores_with_bias.shape
    if n_group > 1 and topk_group < n_group:
        epg = e // n_group
        grouped = scores_with_bias.view(m, n_group, epg)
        top2_vals, _ = _deterministic_topk(grouped, 2)
        group_scores = top2_vals.sum(dim=-1)
        _, group_idx = _deterministic_topk(group_scores, topk_group)
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(-1, group_idx.long(), True)
        score_mask = group_mask.unsqueeze(-1).expand(m, n_group, epg).reshape(m, e)
        scores_with_bias = torch.where(
            score_mask,
            scores_with_bias,
            torch.full_like(scores_with_bias, float("-inf")),
        )
    _, topk_ids = _deterministic_topk(scores_with_bias, top_k)
    topk_vals = scores.gather(1, topk_ids.long())
    topk_vals = (
        (topk_vals.double() * float(routed_scaling_factor))
        / (topk_vals.sum(dim=-1, keepdim=True).double() + 1e-20)
    ).float()
    return topk_ids, topk_vals


@pytest.mark.parametrize(
    "m,num_experts,n_group,topk_group,top_k,ep_offset,ep_local,tile_size,dtype",
    [
        # Single-CTA 1-launch fused decode shapes (DeepSeek-V3/R1 grouped E=256)
        (1, 256, 8, 4, 8, 0, 256, 128, torch.bfloat16),
        (4, 256, 8, 4, 8, 64, 32, 128, torch.float32),
        (16, 256, 8, 4, 8, 128, 64, 256, torch.bfloat16),
        # Subwarp group_by(16) (E=128, n_group=8 -> EPG=16)
        (8, 128, 8, 4, 8, 0, 128, 128, torch.float32),
        # Non-power-of-2 / >32 group width SMEM fallback (E=384, n_group=8 -> EPG=48; E=512 -> EPG=64)
        (6, 384, 8, 4, 8, 0, 384, 128, torch.bfloat16),
        (24, 512, 8, 4, 8, 256, 256, 128, torch.float32),
        # Parallel multi-CTA route + single-CTA coop sort (mid-batch M=128)
        (128, 256, 8, 4, 8, 0, 256, 128, torch.bfloat16),
        (128, 256, 8, 4, 8, 96, 32, 256, torch.float32),
        # Parallel multi-CTA route + multi-CTA tiled coop sort (large prefill M=1024 -> N=8192 > 4096)
        (1024, 256, 8, 4, 8, 0, 256, 128, torch.bfloat16),
        (1024, 256, 8, 4, 8, 192, 64, 128, torch.float32),
    ],
)
def test_deepseek_v3_grouped_route_and_sort(
    m, num_experts, n_group, topk_group, top_k, ep_offset, ep_local, tile_size, dtype
):
    gen = torch.Generator(device="cuda").manual_seed(
        17 + m + num_experts + ep_offset + tile_size
    )
    logits = (torch.randn((m, num_experts), device="cuda", generator=gen) * 3.0).to(dtype)
    bias = (torch.rand((num_experts,), device="cuda", generator=gen) - 0.5) * 0.25

    routing = routing_mod.DeepSeekV3MoeRoutingMethod(
        top_k=top_k,
        n_group=n_group,
        topk_group=topk_group,
        routed_scaling_factor=2.5,
        callable_e_score_correction_bias=lambda: bias,
        is_fused=True,
    )
    assert routing.serves_with_sort(
        m, num_experts, ep_offset, ep_local, logits.device, tile_size=tile_size
    )
    res = routing.apply_with_sort(
        logits, ep_offset, ep_local, tile_size=tile_size
    )
    assert res is not None
    topk_ids, topk_weights, sort_tables = res
    assert sort_tables.tile_size == tile_size

    ref_ids, ref_weights = _deepseek_v3_noaux_tc_ref(
        logits,
        bias,
        top_k=top_k,
        n_group=n_group,
        topk_group=topk_group,
        routed_scaling_factor=2.5,
    )
    assert torch.equal(topk_ids, ref_ids)
    assert torch.allclose(topk_weights, ref_weights, rtol=1e-5, atol=1e-5)

    ref_sort = _moe_sort_reference(topk_ids, ep_offset, ep_local, tile_size)
    _assert_sort_tables_match(sort_tables.outputs, ref_sort)


@pytest.mark.parametrize(
    "cls_name,kwargs,num_experts,m,out_dtype",
    [
        ("RenormalizeMoeRoutingMethod", dict(top_k=8, force_enable_pytorch_op=False), 128, 8, torch.float32),
        ("RenormalizeMoeRoutingMethod", dict(top_k=10, force_enable_pytorch_op=False), 512, 600, torch.float32),
        ("RenormalizeNaiveMoeRoutingMethod", dict(top_k=8), 128, 64, torch.bfloat16),
        ("DefaultMoeRoutingMethod", dict(top_k=4, force_enable_pytorch_op=False), 64, 16, torch.float32),
        ("DefaultMoeRoutingMethod", dict(top_k=8, force_enable_pytorch_op=False), 128, 700, torch.float32),
        ("SigmoidRenormMoeRoutingMethod", dict(top_k=8, num_experts=160, renormalize=True), 160, 12, torch.float32),
        ("SigmoidRenormMoeRoutingMethod", dict(top_k=8, num_experts=160, renormalize=False), 160, 96, torch.bfloat16),
        ("Llama4RenormalizeMoeRoutingMethod", dict(top_k=1), 128, 32, torch.bfloat16),
        ("MiniMaxM2MoeRoutingMethod", dict(top_k=8, num_experts=256), 256, 16, torch.float32),
        ("MiniMaxM3MoeRoutingMethod", dict(top_k=8, num_experts=256, routed_scaling_factor=2.0), 256, 48, torch.float32),
        ("SqrtSoftplusMoeRoutingMethod", dict(top_k=6, num_experts=256), 256, 20, torch.float32),
    ],
)
def test_all_flat_routing_families_with_sort(
    cls_name, kwargs, num_experts, m, out_dtype
):
    gen = torch.Generator(device="cuda").manual_seed(101 + m + num_experts)
    logits = (torch.randn((m, num_experts), device="cuda", generator=gen) * 2.5).to(
        torch.bfloat16
    )
    bias = (torch.rand((num_experts,), device="cuda", generator=gen) - 0.5) * 0.2

    cls = getattr(routing_mod, cls_name)
    ctor_kwargs = dict(kwargs, output_dtype=out_dtype)
    if "MiniMax" in cls_name or "SqrtSoftplus" in cls_name:
        ctor_kwargs["callable_e_score_correction_bias"] = lambda: bias

    method = cls(**ctor_kwargs)
    assert method.serves_with_sort(m, num_experts, 0, num_experts, logits.device)
    res = method.apply_with_sort(logits, 0, num_experts)
    assert res is not None
    got_ids, got_w, sort_tables = res
    assert got_w.dtype == out_dtype

    # Compare against deterministic FP32 reference (with lowest-index tie-breaking)
    top_k = method.top_k
    logits_f32 = logits.float()
    if cls_name in ("RenormalizeMoeRoutingMethod", "RenormalizeNaiveMoeRoutingMethod"):
        top_v, ref_ids = _deterministic_topk(logits_f32, top_k)
        ref_w = torch.softmax(top_v, dim=-1).to(out_dtype)
    elif cls_name == "DefaultMoeRoutingMethod":
        probs = torch.softmax(logits_f32, dim=-1)
        _, ref_ids = _deterministic_topk(logits_f32, top_k)
        ref_w = probs.gather(1, ref_ids.long()).to(out_dtype)
    elif cls_name == "SigmoidRenormMoeRoutingMethod":
        sig = torch.sigmoid(logits_f32)
        _, ref_ids = _deterministic_topk(sig, top_k)
        w = sig.gather(1, ref_ids.long())
        if method.renormalize:
            w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
        ref_w = w.to(out_dtype)
    elif cls_name == "Llama4RenormalizeMoeRoutingMethod":
        top_v, ref_ids = _deterministic_topk(logits_f32, top_k)
        ref_w = torch.sigmoid(top_v).to(out_dtype)
    elif cls_name in ("MiniMaxM2MoeRoutingMethod", "MiniMaxM3MoeRoutingMethod"):
        sig = torch.sigmoid(logits_f32)
        _, ref_ids = _deterministic_topk(sig + bias.float(), top_k)
        w = sig.gather(1, ref_ids.long())
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
        if cls_name == "MiniMaxM3MoeRoutingMethod":
            w = w * method.routed_scaling_factor
        ref_w = w.to(out_dtype)
    elif cls_name == "SqrtSoftplusMoeRoutingMethod":
        sq = torch.sqrt(F.softplus(logits_f32))
        _, ref_ids = _deterministic_topk(sq + bias.float(), top_k)
        w = sq.gather(1, ref_ids.long())
        ref_w = (w / (w.sum(dim=-1, keepdim=True) + 1e-20)).to(out_dtype)
    else:
        raise ValueError(cls_name)

    assert torch.equal(got_ids, ref_ids)
    atol = 2e-2 if out_dtype == torch.bfloat16 else 1e-5
    assert torch.allclose(got_w.float(), ref_w.float(), rtol=1e-2, atol=atol)

    ref_sort = _moe_sort_reference(got_ids, 0, num_experts, 128)
    _assert_sort_tables_match(sort_tables.outputs, ref_sort)


def test_deterministic_lowest_expert_tie_breaking_and_empty_ep_rank():
    """Equal BF16 logits break ties toward smaller expert IDs; an EP rank with 0 local hits emits 0 tiles cleanly."""
    m, num_experts, top_k = 5, 128, 8
    logits = torch.full((m, num_experts), -2.0, device="cuda", dtype=torch.bfloat16)
    # Place 12 tied winners at experts [10..21]; lowest 8 ([10..17]) must win in ascending ID order.
    logits[:, 10:22] = 1.5

    method = routing_mod.RenormalizeMoeRoutingMethod(
        top_k=top_k, force_enable_pytorch_op=False
    )
    # Test an EP rank [64, 96) that receives ZERO routed tokens!
    res_empty = method.apply_with_sort(logits, local_expert_offset=64, local_num_experts=32)
    assert res_empty is not None
    ids, weights, tables_empty = res_empty
    expected_ids = torch.arange(10, 10 + top_k, device="cuda", dtype=torch.int32).expand(m, top_k)
    assert torch.equal(ids, expected_ids)
    assert int(tables_empty.outputs[5].item()) == 0
    assert int(tables_empty.outputs[4].item()) == 0
    assert bool((tables_empty.outputs[2] == -1).all())

    # And test the EP rank [0, 32) that owns all winners
    res_hit = method.apply_with_sort(logits, local_expert_offset=0, local_num_experts=32)
    assert res_hit is not None
    _assert_sort_tables_match(
        res_hit[2].outputs, _moe_sort_reference(ids, 0, 32, 128)
    )


@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize("num_tokens", [300, 900])
def test_standalone_coop_moe_sort_tile_edges(tile_size, num_tokens):
    """Test tile-1, tile, and tile+1 boundary clamping across single-CTA and multi-CTA sort paths."""
    num_experts, top_k = 512, 10
    gen = torch.Generator(device="cuda").manual_seed(77 + tile_size + num_tokens)
    scores = torch.rand((num_tokens, num_experts), device="cuda", generator=gen)
    edge_experts = (7, 300, 511)
    scores[:, list(edge_experts)] = -1.0
    ids = scores.topk(top_k, dim=-1).indices.to(torch.int32)
    for slot, (expert, rows) in enumerate(
        zip(edge_experts, (tile_size - 1, tile_size, tile_size + 1))
    ):
        ids[:rows, slot] = expert
    scales = torch.rand_like(ids, dtype=torch.float32)

    out = coop_mod.coop_moe_sort(
        ids,
        scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_experts,
        tile_tokens_dim=tile_size,
    )
    ref = _moe_sort_reference(ids, 0, num_experts, tile_size)
    _assert_sort_tables_match(out, ref)

    n = int(ref[5].item())
    starts = torch.arange(n, device="cuda") * tile_size
    fills = (out[1][:n].long() - starts).tolist()
    experts = out[0][:n].tolist()
    per_edge = {e: [] for e in edge_experts}
    for e, f in zip(experts, fills):
        if e in per_edge:
            per_edge[e].append(f)
    assert per_edge == {
        7: [tile_size - 1],
        300: [tile_size],
        511: [tile_size, 1],
    }


@pytest.mark.parametrize("m", [2, 64, 1024])
def test_cuda_graph_capture_and_replay(m):
    """Capture and replay fused route+sort across all 3 kernel regimes on fresh logits."""
    num_experts, n_group, topk_group, top_k = 256, 8, 4, 8
    gen = torch.Generator(device="cuda").manual_seed(500 + m)
    static_logits = torch.randn(
        (m, num_experts), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    bias = (torch.rand((num_experts,), device="cuda", generator=gen) - 0.5) * 0.2

    routing = routing_mod.DeepSeekV3MoeRoutingMethod(
        top_k=top_k,
        n_group=n_group,
        topk_group=topk_group,
        routed_scaling_factor=2.5,
        callable_e_score_correction_bias=lambda: bias,
        is_fused=True,
    )

    # Warmup (compiles & caches CuTe DSL kernels outside graph capture)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            routing.apply_with_sort(static_logits, 32, 64)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_ids, g_weights, g_tables = routing.apply_with_sort(static_logits, 32, 64)

    for trial in (1, 2, 3):
        fresh = torch.randn(
            (m, num_experts), device="cuda", generator=gen, dtype=torch.bfloat16
        )
        # Skew a different local expert on each replay to ensure tile counts change dynamically
        fresh[:, 32 + trial * 5] += 8.0
        static_logits.copy_(fresh)
        graph.replay()
        torch.cuda.synchronize()

        ref_ids, ref_w = _deepseek_v3_noaux_tc_ref(
            fresh,
            bias,
            top_k=top_k,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling_factor=2.5,
        )
        assert torch.equal(g_ids, ref_ids)
        assert torch.allclose(g_weights, ref_w, rtol=1e-5, atol=1e-5)
        ref_sort = _moe_sort_reference(ref_ids, 32, 64, 128)
        _assert_sort_tables_match(g_tables.outputs, ref_sort)


def test_capability_gating_and_kimi_k3_boundary(monkeypatch):
    """Declines cleanly when disabled, on CPU/strided tensors, or past MAX_EXPERTS=512."""
    bias_256 = torch.zeros(256, device="cuda")
    logits_256 = torch.zeros((4, 256), device="cuda", dtype=torch.float32)

    # Non-contiguous slice declines cleanly
    wide = torch.zeros((4, 512), device="cuda", dtype=torch.float32)
    r_ds = routing_mod.DeepSeekV3MoeRoutingMethod(
        top_k=8,
        n_group=8,
        topk_group=4,
        routed_scaling_factor=2.5,
        callable_e_score_correction_bias=lambda: bias_256,
        is_fused=True,
    )
    assert r_ds.apply_with_sort(wide[:, :256], 0, 256) is None
    assert r_ds.apply_with_sort(logits_256.cpu(), 0, 256) is None

    # Unfused declines
    r_unfused = routing_mod.DeepSeekV3MoeRoutingMethod(
        top_k=8,
        n_group=8,
        topk_group=4,
        routed_scaling_factor=2.5,
        callable_e_score_correction_bias=lambda: bias_256,
        is_fused=False,
    )
    assert not r_unfused.serves_with_sort(4, 256, 0, 256, logits_256.device)
    assert r_unfused.apply_with_sort(logits_256, 0, 256) is None

    # E=896 grouped / top8 declines (preserving Kimi-K3 boundary)
    bias_896 = torch.zeros(896, device="cuda")
    logits_896 = torch.zeros((4, 896), device="cuda")
    for kw in (dict(n_group=8, topk_group=4, top_k=16), dict(n_group=1, topk_group=1, top_k=8)):
        r_896 = routing_mod.DeepSeekV3MoeRoutingMethod(
            routed_scaling_factor=2.5,
            callable_e_score_correction_bias=lambda: bias_896,
            is_fused=True,
            **kw,
        )
        assert not r_896.serves_with_sort(4, 896, 0, 112, logits_896.device)
        assert r_896.apply_with_sort(logits_896, 0, 112) is None

    # Simulate cuda-coop-cutlass absent
    monkeypatch.setattr(cute_dsl_utils, "IS_CUDA_COOP_CUTLASS_AVAILABLE", False)
    monkeypatch.setattr(routing_mod, "IS_CUDA_COOP_CUTLASS_AVAILABLE", False)
    r_disabled = routing_mod.RenormalizeMoeRoutingMethod(top_k=8)
    assert not r_disabled.serves_with_sort(4, 128, 0, 128, logits_256.device)
    assert r_disabled.apply_with_sort(logits_256[:, :128].contiguous(), 0, 128) is None


@pytest.mark.parametrize("m", [1, 8])
def test_saturation_and_negative_tail_precision(m: int):
    """Verify extreme-logit edge cases across both 1-CTA (M=1) and parallel (M=8) regimes:
    1. Llama4 selects Top-K on raw logits before sigmoid ([20.0, 21.0] -> expert 1).
    2. SqrtSoftplus preserves log1p(exp(-|x|)) accuracy on negative tails (x = -20.0).
    3. DeepSeek-V3 matches noAuxTcStage.cu `0.5*tanh(0.5*x)+0.5` + FP64 small-sum renorm.
    """
    dev = torch.device("cuda")
    # 1. Llama4: sigmoid(20.0) == sigmoid(21.0) == 1.0 in FP32, so Top-K MUST run on raw logits.
    llama_logits = torch.full((m, 16), -5.0, dtype=torch.float32, device=dev)
    llama_logits[:, 0] = 20.0
    llama_logits[:, 1] = 21.0
    r_llama = routing_mod.Llama4RenormalizeMoeRoutingMethod(top_k=1)
    res_llama = r_llama.apply_with_sort(llama_logits, 0, 16)
    assert res_llama is not None
    ids_llama, w_llama, _ = res_llama
    ref_ids_llama, ref_w_llama = r_llama.apply(llama_logits)
    assert torch.equal(ids_llama, ref_ids_llama)
    assert (ids_llama[:, 0] == 1).all()
    torch.testing.assert_close(w_llama, ref_w_llama, rtol=0, atol=0)

    # 2. SqrtSoftplus: x = -20.0 vs -22.0 must not underflow to 0 via log(1 + exp(-20)).
    sp_logits = torch.full((m, 16), -30.0, dtype=torch.float32, device=dev)
    sp_logits[:, 3] = -22.0
    sp_logits[:, 7] = -20.0
    zero_bias = torch.zeros((16,), dtype=torch.float32, device=dev)
    r_sp = routing_mod.SqrtSoftplusMoeRoutingMethod(
        top_k=2, num_experts=16, callable_e_score_correction_bias=lambda: zero_bias
    )
    res_sp = r_sp.apply_with_sort(sp_logits, 0, 16)
    assert res_sp is not None
    ids_sp, w_sp, _ = res_sp
    ref_ids_sp, ref_w_sp = r_sp.apply(sp_logits)
    assert torch.equal(ids_sp, ref_ids_sp)
    assert (ids_sp[:, 0] == 7).all() and (ids_sp[:, 1] == 3).all()
    torch.testing.assert_close(w_sp, ref_w_sp, rtol=1e-5, atol=1e-6)

    # 3. DeepSeek-V3: 0.5*tanh(0.5*x)+0.5 saturates both -20.0 and -19.5 to 0.0f in FP32,
    #    breaking ties to lowest expert ID (0, then 1) and returning 0.0f weights cleanly.
    ds_logits = torch.full((m, 32), -25.0, dtype=torch.float32, device=dev)
    ds_logits[:, 0] = -20.0
    ds_logits[:, 1] = -19.5
    ds_bias = torch.zeros((32,), dtype=torch.float32, device=dev)
    r_ds = routing_mod.DeepSeekV3MoeRoutingMethod(
        top_k=2,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=2.5,
        callable_e_score_correction_bias=lambda: ds_bias,
        is_fused=True,
    )
    res_ds = r_ds.apply_with_sort(ds_logits, 0, 32)
    assert res_ds is not None
    ids_ds, w_ds, _ = res_ds
    ref_ids_ds, ref_w_ds = _deepseek_v3_noaux_tc_ref(
        ds_logits,
        ds_bias,
        top_k=2,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=2.5,
    )
    assert torch.equal(ids_ds, ref_ids_ds)
    assert (ids_ds[:, 0] == 0).all() and (ids_ds[:, 1] == 1).all()
    torch.testing.assert_close(w_ds, ref_w_ds, rtol=0, atol=0)

    # Also test nonzero DeepSeek-V3 sums just below (< 2^-13, FP64 fallback)
    # and just above (>= 2^-13, FP32 fast path) the small-sum threshold.
    for pair in ((-11.0, -10.5), (-9.2, -9.0)):
        ds_sub = torch.full((m, 32), -25.0, dtype=torch.float32, device=dev)
        ds_sub[:, 2] = pair[0]
        ds_sub[:, 5] = pair[1]
        res_sub = r_ds.apply_with_sort(ds_sub, 0, 32)
        assert res_sub is not None
        ids_sub, w_sub, _ = res_sub
        ref_ids_sub, ref_w_sub = _deepseek_v3_noaux_tc_ref(
            ds_sub,
            ds_bias,
            top_k=2,
            n_group=1,
            topk_group=1,
            routed_scaling_factor=2.5,
        )
        assert torch.equal(ids_sub, ref_ids_sub)
        assert (ids_sub[:, 0] == 5).all() and (ids_sub[:, 1] == 2).all()
        torch.testing.assert_close(w_sub, ref_w_sub, rtol=1e-5, atol=1e-6)


def test_compiled_cubin_has_zero_uninlined_calls():
    """Verify via cuobjdump -sass that all CUB LTO-IR symbols inline 100% into the final cubin."""
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        pytest.skip("cuobjdump not found")

    with tempfile.TemporaryDirectory() as dump_dir:
        sub = f"""
import os, sys
os.environ["CUTE_DSL_KEEP"] = "cubin"
os.environ["CUTE_DSL_DUMP_DIR"] = {dump_dir!r}
sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
import torch
from test_coop_moe_route_sort import coop_mod

logits = torch.randn((2, 256), device="cuda", dtype=torch.bfloat16)
bias = torch.randn((256,), device="cuda", dtype=torch.float32)
coop_mod._KERNEL_CACHE.clear()
coop_mod.coop_moe_route_and_sort(
    logits,
    top_k=8,
    local_expert_offset=0,
    local_num_experts=256,
    tile_size=128,
    mode=coop_mod.RoutingMode.DEEPSEEK_V3,
    bias=bias,
    n_group=8,
    topk_group=4,
    routed_scaling_factor=2.5,
)
torch.cuda.synchronize()
"""
        subprocess.run([sys.executable, "-c", sub], check=True)
        cubins = glob.glob(os.path.join(dump_dir, "**", "*.cubin"), recursive=True)
        assert cubins, f"Expected dumped cubin in {dump_dir}"
        for cubin in cubins:
            symbols = subprocess.check_output([cuobjdump, "-symbols", cubin], text=True)
            func_lines = [
                line.strip()
                for line in symbols.splitlines()
                if line.strip().startswith("FUNC")
            ]
            uninlined_coop_funcs = [
                line
                for line in func_lines
                if "ENTRY" not in line and "$__internal_" not in line
            ]
            assert not uninlined_coop_funcs, (
                f"Uninlined device functions in {cubin}: {uninlined_coop_funcs}"
            )
