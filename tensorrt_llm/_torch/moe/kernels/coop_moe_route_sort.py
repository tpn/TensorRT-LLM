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
"""Fused MoE routing and ``MoESortTables`` generation built with ``cuda.coop.cutlass``.

Composes LTO-inlined CUB block and warp collectives in the CUTLASS Python CuTe DSL:

* **Routing** (:func:`coop_moe_route_and_sort`):
  - Per-group top-2 sum via ``coop.reduce`` on ``coop.this_warp()`` / ``group_by`` (or shared-memory
    staging for arbitrary group widths) and top-``topk_group`` group masking for DeepSeek-V3/R1.
  - Full-row softmax denominator via ``coop.reduce`` on ``coop.this_block()`` for ``Default``
    (``Softmax -> TopK``) routing without materializing ``[M, E]`` probabilities in HBM.
  - Order-preserving 64-bit ``(ordered_f32_bits << 32) | (0xFFFF - expert_id)`` keys paired with
    unbiased FP32 scores in ``coop.topk_max_pairs``, giving deterministic lowest-expert-ID
    tie-breaking and carrying unbiased weights in registers without a second gather pass.
  - Register-only ``coop.merge_sort_pairs`` on warp 0 to emit ``(topk_ids, topk_weights)`` in
    canonical descending score order.
* **Tile & Permutation Sort** (:func:`coop_moe_sort`, fused in one CTA for small decode batches
  ``M <= SINGLE_CTA_MAX_M`` and multi-CTA tiled across all SMs for large prefill batches):
  - ``coop.histogram`` with sentinel bin ``BLOCK_THREADS`` to count local-expert assignments
    without partial-tile zero pollution.
  - ``coop.exclusive_sum`` (with ``aggregate_output``) to compute padded expert tile starts,
    unpadded prefix counts, ``num_non_exiting_tiles``, ``total_num_padded_tokens``, and compacted
    active-expert runs where positive run lengths strictly precede trailing zeros.
  - ``coop.run_length_decode`` on packed ``(expert_end_row << 32) | expert_idx`` runs to write both
    ``tile_idx_to_expert_idx`` and ``tile_idx_to_mn_limit`` in a single pass.
  - ``coop.radix_sort_pairs(..., blocked_to_striped=True)`` on narrow ``[0, SORT_END_BIT)`` expert
    keys to produce deterministic, atomic-free, coalesced ``permuted_idx_to_expanded_idx`` and
    ``expanded_idx_to_permuted_idx`` tables.
"""

from __future__ import annotations

import enum
import math
import threading
from typing import Optional

import torch

from ... import cute_dsl_utils
from ...cute_dsl_file_cache import KernelCache

if cute_dsl_utils.IS_CUDA_COOP_CUTLASS_AVAILABLE:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda

#: Maximum total experts served by the ``cuda.coop.cutlass`` routing+sort kernels.
MAX_EXPERTS = 512
#: Maximum ``top_k`` experts per token (fits in warp 0 for register merge-sort & weight norm).
MAX_TOP_K = 32
#: Maximum decode token count fused into a single-CTA 1-launch route+sort kernel.
#: Above M=2, launching M routing CTAs in parallel across SMs + 1-CTA coop sort is faster (~7.5 us).
SINGLE_CTA_MAX_M = 2
#: Maximum expanded ``M * top_k`` pairs handled by the single-CTA sort kernel (above 2048,
#: the multi-CTA tiled atomic-free sort runs across SMs with 1024 pairs/CTA).
SINGLE_SORT_MAX_EXPANDED = 2048
#: Items per thread in the multi-CTA tiled sort pipeline (tile_n = block_threads * MULTI_SORT_IPT).
MULTI_SORT_IPT = 4
#: Supported grouped-GEMM / fused-FC12 ``tile_tokens_dim`` values.
SUPPORTED_TILE_SIZES = (128, 256, 512)

_COMPILE_LOCK = threading.RLock()
_KERNEL_CACHE = KernelCache("coop_moe_route_sort", __file__)


class RoutingMode(enum.IntEnum):
    """Scoring and normalization modes supported by :func:`coop_moe_route_and_sort`."""

    #: 0.5*tanh(0.5*x)+0.5 + bias -> optional grouped top-2 sum / topk_group filter -> TopK -> renorm * scale
    DEEPSEEK_V3 = 0
    #: TopK(x) -> Softmax(winners) (Renormalize & RenormalizeNaive)
    TOPK_SOFTMAX = 1
    #: Softmax(x) -> TopK (Default routing without post-TopK renormalization)
    SOFTMAX_TOPK = 2
    #: 1/(1+exp(-x)) + optional bias -> TopK -> optional renorm * scale (SigmoidRenorm & MiniMaxM2/M3)
    SIGMOID_RENORM = 3
    #: sqrt(softplus(x)) + bias -> TopK -> renorm * scale (SqrtSoftplus / non-hashed DeepSeek-V4)
    SQRT_SOFTPLUS_BIAS = 4
    #: TopK(x) -> 1/(1+exp(-winners)) (Llama4Renormalize: selects on raw logits before sigmoid)
    TOPK_SIGMOID = 5


def _device_capability(device_index: int) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device_index)


def is_available(device: Optional[torch.device] = None) -> bool:
    """Return whether ``cuda.coop.cutlass`` kernels can run on ``device``."""
    if not cute_dsl_utils.IS_CUDA_COOP_CUTLASS_AVAILABLE or not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    idx = (
        torch.cuda.current_device()
        if device is None or device.index is None
        else device.index
    )
    major, minor = _device_capability(idx)
    if major < 8:
        return False
    if (major, minor) == (10, 7) and not cute_dsl_utils.IS_CUTLASS_DSL_RUBIN_AVAILABLE:
        return False
    return True


def serves_route_and_sort(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    local_expert_offset: int,
    local_num_experts: int,
    device: torch.device,
    *,
    n_group: int = 1,
    topk_group: int = 1,
    tile_size: int = 128,
) -> bool:
    """Return whether :func:`coop_moe_route_and_sort` serves the given shape and device."""
    if not is_available(device):
        return False
    if num_tokens <= 0 or num_experts <= 0 or num_experts > MAX_EXPERTS:
        return False
    if top_k <= 0 or top_k > MAX_TOP_K or top_k > num_experts:
        return False
    if local_expert_offset < 0 or local_num_experts <= 0:
        return False
    if local_expert_offset + local_num_experts > num_experts:
        return False
    if tile_size not in SUPPORTED_TILE_SIZES:
        return False
    if num_tokens * top_k >= 2**31:
        return False
    if n_group < 1 or topk_group < 1 or topk_group > n_group:
        return False
    if n_group > 1:
        if n_group > 32 or num_experts % n_group != 0:
            return False
        experts_per_group = num_experts // n_group
        if experts_per_group < 2 or experts_per_group * topk_group < top_k:
            return False
    return True


def _alloc_sort_outputs(
    num_tokens: int,
    top_k: int,
    local_num_experts: int,
    tile_size: int,
    device: torch.device,
) -> tuple[int, int, tuple[torch.Tensor, ...]]:
    """Allocate the six ``MoESortTables`` int32 output tensors with static host-determined shapes."""
    num_expanded = num_tokens * top_k
    first = min(local_num_experts, num_expanded)
    max_tiles = first + (num_expanded - first) // tile_size
    max_permuted = max_tiles * tile_size
    tile_idx_to_expert_idx = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    tile_idx_to_mn_limit = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    expanded_idx_to_permuted_idx = torch.empty(
        (num_tokens, top_k), dtype=torch.int32, device=device
    )
    permuted_idx_to_expanded_idx = torch.empty(
        (max_permuted,), dtype=torch.int32, device=device
    )
    total_num_padded_tokens = torch.empty((1,), dtype=torch.int32, device=device)
    num_non_exiting_tiles = torch.empty((1,), dtype=torch.int32, device=device)
    return (
        max_tiles,
        max_permuted,
        (
            tile_idx_to_expert_idx,
            tile_idx_to_mn_limit,
            expanded_idx_to_permuted_idx,
            permuted_idx_to_expanded_idx,
            total_num_padded_tokens,
            num_non_exiting_tiles,
        ),
    )


def _select_block_threads(max_dim: int) -> int:
    """Pick 1D CTA size (256 or 512) large enough to cover ``max_dim`` experts 1-per-thread."""
    return 256 if max_dim <= 256 else 512


def _select_sort_ipt(num_expanded: int, block_threads: int) -> int:
    """Bucket ``items_per_thread`` for single-CTA sort to avoid per-M recompilations."""
    need = max(1, math.ceil(num_expanded / block_threads))
    for bucket in (1, 2, 4, 8, 16):
        if need <= bucket:
            return bucket
    raise ValueError(f"num_expanded={num_expanded} exceeds single-CTA capacity")


# ---------------------------------------------------------------------------
# Lazy CuTe DSL + cuda.coop.cutlass kernel builders
# ---------------------------------------------------------------------------


def _cutlass_dtype_for_torch(dt: torch.dtype):
    import cutlass

    if dt == torch.float32:
        return cutlass.Float32
    if dt == torch.bfloat16:
        return cutlass.BFloat16
    if dt == torch.float16:
        return cutlass.Float16
    if dt == torch.int32:
        return cutlass.Int32
    raise ValueError(f"Unsupported tensor dtype: {dt}")


def _build_dsl_helpers():
    """Construct shared ``@dsl_user_op`` bitcast and score-ordering helpers once."""
    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    @dsl_user_op
    def f32_to_u32_bits(val, *, loc=None, ip=None):
        return cutlass.Uint32(
            llvm.bitcast(
                T.i32(), cutlass.Float32(val).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
            )
        )

    @dsl_user_op
    def u32_bits_to_f32(bits, *, loc=None, ip=None):
        return cutlass.Float32(
            llvm.bitcast(
                T.f32(), cutlass.Uint32(bits).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
            )
        )

    @cute.jit
    def pack_ordered_score_expert(score_f32: cutlass.Float32, expert_i32: cutlass.Int32) -> cutlass.Uint64:
        # Canonicalize -0.0f -> +0.0f so signed zeros tie identically on expert_id.
        canon = score_f32 + cutlass.Float32(0.0)
        bits = f32_to_u32_bits(canon)
        sign = bits >> cutlass.Uint32(31)
        flip_mask = (
            cutlass.Uint32(0xFFFFFFFF)
            if sign != cutlass.Uint32(0)
            else cutlass.Uint32(0x80000000)
        )
        ordered = bits ^ flip_mask
        tie = cutlass.Uint32(0xFFFF) - cutlass.Uint32(expert_i32)
        return (cutlass.Uint64(ordered) << cutlass.Uint64(32)) | cutlass.Uint64(tie)

    @cute.jit
    def unpack_ordered_score(key_u64: cutlass.Uint64) -> cutlass.Float32:
        ordered = cutlass.Uint32(key_u64 >> cutlass.Uint64(32))
        high_bit = ordered >> cutlass.Uint32(31)
        unflip_mask = (
            cutlass.Uint32(0x80000000)
            if high_bit != cutlass.Uint32(0)
            else cutlass.Uint32(0xFFFFFFFF)
        )
        return u32_bits_to_f32(ordered ^ unflip_mask)

    @cute.jit
    def unpack_expert_id(key_u64: cutlass.Uint64) -> cutlass.Int32:
        low = cutlass.Int32(key_u64 & cutlass.Uint64(0xFFFF))
        return cutlass.Int32(0xFFFF) - low

    return f32_to_u32_bits, u32_bits_to_f32, pack_ordered_score_expert, unpack_ordered_score, unpack_expert_id


_DSL_HELPERS = None


def _get_dsl_helpers():
    global _DSL_HELPERS
    if _DSL_HELPERS is None:
        _DSL_HELPERS = _build_dsl_helpers()
    return _DSL_HELPERS


def _compile_route_kernel(
    block_threads: int,
    num_experts: int,
    top_k: int,
    mode: int,
    has_bias: bool,
    n_group: int,
    topk_group: int,
    renormalize: bool,
    logits_dtype: torch.dtype,
    bias_dtype: torch.dtype,
    weights_dtype: torch.dtype,
    sample_stream,
):
    """Compile the multi-CTA parallel ``coop`` routing kernel (1 CTA per token)."""
    import cuda.coop.cutlass as coop
    import cutlass
    import cutlass.cute as cute

    _, _, pack_key, unpack_score, unpack_eid = _get_dsl_helpers()
    cut_logits_dt = _cutlass_dtype_for_torch(logits_dtype)
    cut_bias_dt = _cutlass_dtype_for_torch(bias_dtype)
    cut_weights_dt = _cutlass_dtype_for_torch(weights_dtype)

    experts_per_group = num_experts // n_group if n_group > 1 else num_experts
    use_warp_group_top2 = (
        n_group > 1
        and topk_group < n_group
        and block_threads >= num_experts
        and experts_per_group in (4, 8, 16, 32)
    )
    neg_inf = -1.0e30

    @cute.kernel
    def _parallel_route_kernel(
        g_logits: cute.Pointer,
        g_bias: cute.Pointer,
        g_topk_ids: cute.Pointer,
        g_topk_weights: cute.Pointer,
        routed_scale: cutlass.Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        block = coop.this_block()
        warp = coop.this_warp()

        arrays = coop.TempStorage(sharing="exclusive")
        scratch = coop.TempStorage(sharing="shared", auto_sync=True)
        smem_scalar = arrays.reserve(4, cutlass.Float32)
        smem_group_keys = arrays.reserve(32, cutlass.Uint64)
        smem_group_keep = arrays.reserve(32, cutlass.Int32)
        smem_sb = arrays.reserve(block_threads, cutlass.Float32)

        row_logits = cute.make_tensor(
            g_logits + bidx * num_experts, cute.make_layout((num_experts,))
        )
        bias_vec = cute.make_tensor(g_bias, cute.make_layout((num_experts,)))

        in_range = tidx < num_experts
        raw_l = (
            row_logits[tidx].to(cutlass.Float32)
            if in_range
            else cutlass.Float32(neg_inf)
        )
        bias_v = (
            bias_vec[tidx].to(cutlass.Float32)
            if (has_bias and in_range)
            else cutlass.Float32(0.0)
        )

        # Compute base score (unbiased weight source) and selection score.
        base_s = raw_l
        sel_s = raw_l
        if cutlass.const_expr(mode == int(RoutingMode.DEEPSEEK_V3)):
            sig = (
                cutlass.Float32(0.5)
                * cute.math.tanh(cutlass.Float32(0.5) * raw_l, fastmath=False)
                + cutlass.Float32(0.5)
            )
            base_s = sig if in_range else cutlass.Float32(0.0)
            sel_s = (sig + bias_v) if in_range else cutlass.Float32(neg_inf)
        elif cutlass.const_expr(mode == int(RoutingMode.SIGMOID_RENORM)):
            sig = cutlass.Float32(1.0) / (
                cutlass.Float32(1.0) + cute.math.exp(-raw_l, fastmath=False)
            )
            base_s = sig if in_range else cutlass.Float32(0.0)
            sel_s = (sig + bias_v) if in_range else cutlass.Float32(neg_inf)
        elif cutlass.const_expr(mode == int(RoutingMode.TOPK_SIGMOID)):
            sig = cutlass.Float32(1.0) / (
                cutlass.Float32(1.0) + cute.math.exp(-raw_l, fastmath=False)
            )
            base_s = sig if in_range else cutlass.Float32(0.0)
            sel_s = raw_l
        elif cutlass.const_expr(mode == int(RoutingMode.SQRT_SOFTPLUS_BIAS)):
            # Numerically stable softplus(x) = max(x, 0) + log1p(exp(-|x|))
            pos = raw_l if raw_l > cutlass.Float32(0.0) else cutlass.Float32(0.0)
            abs_l = raw_l if raw_l >= cutlass.Float32(0.0) else -raw_l
            sp = pos + cute.math.log1p(
                cute.math.exp(-abs_l, fastmath=False),
                fastmath=False,
            )
            sq = cute.math.sqrt(sp, fastmath=False)
            base_s = sq if in_range else cutlass.Float32(0.0)
            sel_s = (sq + bias_v) if in_range else cutlass.Float32(neg_inf)
        elif cutlass.const_expr(mode == int(RoutingMode.SOFTMAX_TOPK)):
            row_max = coop.reduce(
                block, raw_l, binary_op="maximum", temp_storage=scratch
            )
            if tidx == 0:
                smem_scalar[0] = row_max
            cute.arch.sync_threads()
            rmax = smem_scalar[0]
            exp_v = (
                cute.math.exp(raw_l - rmax, fastmath=False)
                if in_range
                else cutlass.Float32(0.0)
            )
            row_sum = coop.reduce(
                block, exp_v, binary_op="add", temp_storage=scratch
            )
            if tidx == 0:
                smem_scalar[1] = row_sum
            cute.arch.sync_threads()
            base_s = exp_v / smem_scalar[1]
            sel_s = raw_l

        # Optional DeepSeek-V3 grouped top-2 sum + topk_group filtering.
        if cutlass.const_expr(n_group > 1 and topk_group < n_group):
            if cutlass.const_expr(use_warp_group_top2):
                subwarp = (
                    warp
                    if experts_per_group == 32
                    else warp.group_by(experts_per_group)
                )
                lane = tidx & 31
                seg_root_lane = (lane // experts_per_group) * experts_per_group
                gid = tidx // experts_per_group
                u1 = (
                    pack_key(sel_s, cutlass.Int32(tidx))
                    if in_range
                    else cutlass.Uint64(0)
                )
                m1 = coop.reduce(subwarp, u1, binary_op="maximum")
                win1_low = cute.arch.shuffle_sync(
                    cutlass.Int32(m1 & cutlass.Uint64(0xFFFF)), seg_root_lane
                )
                win1_e = cutlass.Int32(0xFFFF) - win1_low
                u2 = (
                    cutlass.Uint64(0)
                    if cutlass.Int32(tidx) == win1_e
                    else u1
                )
                m2 = coop.reduce(subwarp, u2, binary_op="maximum")
                if (tidx % experts_per_group) == 0 and gid < n_group:
                    g_sum = unpack_score(m1) + unpack_score(m2)
                    smem_group_keys[gid] = pack_key(g_sum, cutlass.Int32(gid))
                cute.arch.sync_threads()
            else:
                smem_sb[tidx] = sel_s
                cute.arch.sync_threads()
                if tidx < n_group:
                    g_base = tidx * experts_per_group
                    best1 = cutlass.Float32(neg_inf)
                    best2 = cutlass.Float32(neg_inf)
                    for j in range(experts_per_group):
                        v = smem_sb[g_base + j]
                        if v > best1:
                            best2 = best1
                            best1 = v
                        elif v > best2:
                            best2 = v
                    smem_group_keys[tidx] = pack_key(
                        best1 + best2, cutlass.Int32(tidx)
                    )
                cute.arch.sync_threads()

            if tidx < n_group:
                my_gk = smem_group_keys[tidx]
                greater = cutlass.Int32(0)
                for j in range(n_group):
                    if smem_group_keys[j] > my_gk:
                        greater = greater + cutlass.Int32(1)
                smem_group_keep[tidx] = (
                    cutlass.Int32(1)
                    if greater < cutlass.Int32(topk_group)
                    else cutlass.Int32(0)
                )
            cute.arch.sync_threads()

            if in_range:
                my_gid = tidx // experts_per_group
                if smem_group_keep[my_gid] == cutlass.Int32(0):
                    sel_s = cutlass.Float32(neg_inf)

        key_td = coop.ThreadData(
            1,
            cutlass.Uint64,
            values=(
                pack_key(sel_s, cutlass.Int32(tidx))
                if in_range
                else cutlass.Uint64(0),
            ),
        )
        val_td = coop.ThreadData(1, cutlass.Float32, values=(base_s,))
        win_keys, win_vals = coop.topk_max_pairs(
            block, key_td, val_td, k=top_k, temp_storage=scratch
        )

        # Sort the top_k winners in warp 0 registers and normalize weights.
        if tidx < 32:
            s_keys, s_vals = coop.merge_sort_pairs(
                warp,
                win_keys,
                win_vals,
                descending=True,
                valid_items=top_k,
                oob_default=cutlass.Uint64(0),
            )
            w = s_vals[0] if tidx < top_k else cutlass.Float32(0.0)
            if cutlass.const_expr(mode == int(RoutingMode.TOPK_SOFTMAX)):
                w_for_max = s_vals[0] if tidx < top_k else cutlass.Float32(neg_inf)
                w_max = cute.arch.shuffle_sync(
                    coop.reduce(warp, w_for_max, binary_op="maximum"), 0
                )
                w_exp = (
                    cute.math.exp(s_vals[0] - w_max, fastmath=False)
                    if tidx < top_k
                    else cutlass.Float32(0.0)
                )
                w_sum = cute.arch.shuffle_sync(
                    coop.reduce(warp, w_exp, binary_op="add"), 0
                )
                w = w_exp / w_sum
            elif cutlass.const_expr(mode == int(RoutingMode.DEEPSEEK_V3)):
                w_sum = cute.arch.shuffle_sync(
                    coop.reduce(warp, w, binary_op="add"), 0
                )
                if w_sum >= cutlass.Float32(1.220703125e-4):
                    w = (w * routed_scale) / w_sum
                else:
                    w = (
                        (w.to(cutlass.Float64) * routed_scale.to(cutlass.Float64))
                        / (w_sum.to(cutlass.Float64) + cutlass.Float64(1.0e-20))
                    ).to(cutlass.Float32)
            elif cutlass.const_expr(
                mode == int(RoutingMode.SQRT_SOFTPLUS_BIAS)
                or (mode == int(RoutingMode.SIGMOID_RENORM) and renormalize)
            ):
                w_sum = cute.arch.shuffle_sync(
                    coop.reduce(warp, w, binary_op="add"), 0
                )
                w = (w / (w_sum + cutlass.Float32(1.0e-20))) * routed_scale

            out_ids = cute.make_tensor(
                g_topk_ids + bidx * top_k, cute.make_layout((top_k,))
            )
            out_w = cute.make_tensor(
                g_topk_weights + bidx * top_k, cute.make_layout((top_k,))
            )
            if tidx < top_k:
                out_ids[tidx] = unpack_eid(s_keys[0])
                out_w[tidx] = w.to(cut_weights_dt)

    @cute.jit
    def _launch_parallel_route(
        g_logits: cute.Pointer,
        g_bias: cute.Pointer,
        g_topk_ids: cute.Pointer,
        g_topk_weights: cute.Pointer,
        routed_scale: cutlass.Float32,
        num_tokens: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        _parallel_route_kernel(
            g_logits, g_bias, g_topk_ids, g_topk_weights, routed_scale
        ).launch(
            grid=(num_tokens, 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    dummy_logits = cute.runtime.make_ptr(
        cut_logits_dt, 16, cutlass.AddressSpace.gmem, assumed_align=4
    )
    dummy_bias = cute.runtime.make_ptr(
        cut_bias_dt, 16, cutlass.AddressSpace.gmem, assumed_align=4
    )
    dummy_ids = cute.runtime.make_ptr(
        cutlass.Int32, 16, cutlass.AddressSpace.gmem, assumed_align=4
    )
    dummy_w = cute.runtime.make_ptr(
        cut_weights_dt, 16, cutlass.AddressSpace.gmem, assumed_align=4
    )
    return cute.compile(
        _launch_parallel_route,
        dummy_logits,
        dummy_bias,
        dummy_ids,
        dummy_w,
        cutlass.Float32(1.0),
        cutlass.Int32(1),
        sample_stream,
    )


def _compile_single_cta_fused_route_sort_kernel(
    block_threads: int,
    num_experts: int,
    top_k: int,
    tile_size: int,
    sort_ipt: int,
    mode: int,
    has_bias: bool,
    n_group: int,
    topk_group: int,
    renormalize: bool,
    logits_dtype: torch.dtype,
    bias_dtype: torch.dtype,
    weights_dtype: torch.dtype,
    sample_stream,
):
    """Compile the 1-launch single-CTA fused route + ``MoESortTables`` kernel for decode batches."""
    import cuda.coop.cutlass as coop
    import cutlass
    import cutlass.cute as cute

    _, _, pack_key, unpack_score, unpack_eid = _get_dsl_helpers()
    cut_logits_dt = _cutlass_dtype_for_torch(logits_dtype)
    cut_bias_dt = _cutlass_dtype_for_torch(bias_dtype)
    cut_weights_dt = _cutlass_dtype_for_torch(weights_dtype)

    experts_per_group = num_experts // n_group if n_group > 1 else num_experts
    use_warp_group_top2 = (
        n_group > 1
        and topk_group < n_group
        and block_threads >= num_experts
        and experts_per_group in (4, 8, 16, 32)
    )
    sort_capacity = block_threads * sort_ipt
    sort_end_bit = 9 if block_threads <= 256 else 10
    rld_ipt = 4
    rld_window = block_threads * rld_ipt
    neg_inf = -1.0e30

    @cute.kernel
    def _fused_single_cta_kernel(
        g_logits: cute.Pointer,
        g_bias: cute.Pointer,
        g_topk_ids: cute.Pointer,
        g_topk_weights: cute.Pointer,
        g_t2e: cute.Pointer,
        g_t2mn: cute.Pointer,
        g_e2p: cute.Pointer,
        g_p2e: cute.Pointer,
        g_total_padded: cute.Pointer,
        g_num_tiles: cute.Pointer,
        routed_scale: cutlass.Float32,
        num_tokens: cutlass.Int32,
        local_offset: cutlass.Int32,
        local_num: cutlass.Int32,
        max_tiles: cutlass.Int32,
        max_permuted: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        block = coop.this_block()
        warp = coop.this_warp()

        arrays = coop.TempStorage(sharing="exclusive")
        scratch = coop.TempStorage(sharing="shared", auto_sync=True)

        smem_scalar = arrays.reserve(4, cutlass.Float32)
        smem_group_keys = arrays.reserve(32, cutlass.Uint64)
        smem_group_keep = arrays.reserve(32, cutlass.Int32)
        smem_sb = arrays.reserve(block_threads, cutlass.Float32)
        smem_routed_ids = arrays.reserve(sort_capacity, cutlass.Int32)
        smem_pad_delta = arrays.reserve(block_threads, cutlass.Int32)
        smem_run_packed = arrays.reserve(block_threads, cutlass.Int64)
        smem_run_len = arrays.reserve(block_threads, cutlass.Int32)

        in_range = tidx < num_experts
        bias_vec = cute.make_tensor(g_bias, cute.make_layout((num_experts,)))
        bias_v = (
            bias_vec[tidx].to(cutlass.Float32)
            if (has_bias and in_range)
            else cutlass.Float32(0.0)
        )

        # Phase 1: Route all M decode tokens in registers + SMEM without a GMEM barrier.
        m = cutlass.Int32(0)
        while m < num_tokens:
            row_logits = cute.make_tensor(
                g_logits + m * num_experts, cute.make_layout((num_experts,))
            )
            raw_l = (
                row_logits[tidx].to(cutlass.Float32)
                if in_range
                else cutlass.Float32(neg_inf)
            )
            base_s = raw_l
            sel_s = raw_l
            if cutlass.const_expr(mode == int(RoutingMode.DEEPSEEK_V3)):
                sig = (
                    cutlass.Float32(0.5)
                    * cute.math.tanh(cutlass.Float32(0.5) * raw_l, fastmath=False)
                    + cutlass.Float32(0.5)
                )
                base_s = sig if in_range else cutlass.Float32(0.0)
                sel_s = (sig + bias_v) if in_range else cutlass.Float32(neg_inf)
            elif cutlass.const_expr(mode == int(RoutingMode.SIGMOID_RENORM)):
                sig = cutlass.Float32(1.0) / (
                    cutlass.Float32(1.0) + cute.math.exp(-raw_l, fastmath=False)
                )
                base_s = sig if in_range else cutlass.Float32(0.0)
                sel_s = (sig + bias_v) if in_range else cutlass.Float32(neg_inf)
            elif cutlass.const_expr(mode == int(RoutingMode.TOPK_SIGMOID)):
                sig = cutlass.Float32(1.0) / (
                    cutlass.Float32(1.0) + cute.math.exp(-raw_l, fastmath=False)
                )
                base_s = sig if in_range else cutlass.Float32(0.0)
                sel_s = raw_l
            elif cutlass.const_expr(mode == int(RoutingMode.SQRT_SOFTPLUS_BIAS)):
                pos = raw_l if raw_l > cutlass.Float32(0.0) else cutlass.Float32(0.0)
                abs_l = raw_l if raw_l >= cutlass.Float32(0.0) else -raw_l
                sp = pos + cute.math.log1p(
                    cute.math.exp(-abs_l, fastmath=False),
                    fastmath=False,
                )
                sq = cute.math.sqrt(sp, fastmath=False)
                base_s = sq if in_range else cutlass.Float32(0.0)
                sel_s = (sq + bias_v) if in_range else cutlass.Float32(neg_inf)
            elif cutlass.const_expr(mode == int(RoutingMode.SOFTMAX_TOPK)):
                row_max = coop.reduce(
                    block, raw_l, binary_op="maximum", temp_storage=scratch
                )
                if tidx == 0:
                    smem_scalar[0] = row_max
                cute.arch.sync_threads()
                rmax = smem_scalar[0]
                exp_v = (
                    cute.math.exp(raw_l - rmax, fastmath=False)
                    if in_range
                    else cutlass.Float32(0.0)
                )
                row_sum = coop.reduce(
                    block, exp_v, binary_op="add", temp_storage=scratch
                )
                if tidx == 0:
                    smem_scalar[1] = row_sum
                cute.arch.sync_threads()
                base_s = exp_v / smem_scalar[1]
                sel_s = raw_l

            if cutlass.const_expr(n_group > 1 and topk_group < n_group):
                if cutlass.const_expr(use_warp_group_top2):
                    subwarp = (
                        warp
                        if experts_per_group == 32
                        else warp.group_by(experts_per_group)
                    )
                    lane = tidx & 31
                    seg_root_lane = (lane // experts_per_group) * experts_per_group
                    gid = tidx // experts_per_group
                    u1 = (
                        pack_key(sel_s, cutlass.Int32(tidx))
                        if in_range
                        else cutlass.Uint64(0)
                    )
                    m1 = coop.reduce(subwarp, u1, binary_op="maximum")
                    win1_low = cute.arch.shuffle_sync(
                        cutlass.Int32(m1 & cutlass.Uint64(0xFFFF)), seg_root_lane
                    )
                    win1_e = cutlass.Int32(0xFFFF) - win1_low
                    u2 = (
                        cutlass.Uint64(0)
                        if cutlass.Int32(tidx) == win1_e
                        else u1
                    )
                    m2 = coop.reduce(subwarp, u2, binary_op="maximum")
                    if (tidx % experts_per_group) == 0 and gid < n_group:
                        g_sum = unpack_score(m1) + unpack_score(m2)
                        smem_group_keys[gid] = pack_key(g_sum, cutlass.Int32(gid))
                    cute.arch.sync_threads()
                else:
                    smem_sb[tidx] = sel_s
                    cute.arch.sync_threads()
                    if tidx < n_group:
                        g_base = tidx * experts_per_group
                        best1 = cutlass.Float32(neg_inf)
                        best2 = cutlass.Float32(neg_inf)
                        for j in range(experts_per_group):
                            v = smem_sb[g_base + j]
                            if v > best1:
                                best2 = best1
                                best1 = v
                            elif v > best2:
                                best2 = v
                        smem_group_keys[tidx] = pack_key(
                            best1 + best2, cutlass.Int32(tidx)
                        )
                    cute.arch.sync_threads()

                if tidx < n_group:
                    my_gk = smem_group_keys[tidx]
                    greater = cutlass.Int32(0)
                    for j in range(n_group):
                        if smem_group_keys[j] > my_gk:
                            greater = greater + cutlass.Int32(1)
                    smem_group_keep[tidx] = (
                        cutlass.Int32(1)
                        if greater < cutlass.Int32(topk_group)
                        else cutlass.Int32(0)
                    )
                cute.arch.sync_threads()

                if in_range:
                    my_gid = tidx // experts_per_group
                    if smem_group_keep[my_gid] == cutlass.Int32(0):
                        sel_s = cutlass.Float32(neg_inf)

            key_td = coop.ThreadData(
                1,
                cutlass.Uint64,
                values=(
                    pack_key(sel_s, cutlass.Int32(tidx))
                    if in_range
                    else cutlass.Uint64(0),
                ),
            )
            val_td = coop.ThreadData(1, cutlass.Float32, values=(base_s,))
            win_keys, win_vals = coop.topk_max_pairs(
                block, key_td, val_td, k=top_k, temp_storage=scratch
            )

            if tidx < 32:
                s_keys, s_vals = coop.merge_sort_pairs(
                    warp,
                    win_keys,
                    win_vals,
                    descending=True,
                    valid_items=top_k,
                    oob_default=cutlass.Uint64(0),
                )
                w = s_vals[0] if tidx < top_k else cutlass.Float32(0.0)
                if cutlass.const_expr(mode == int(RoutingMode.TOPK_SOFTMAX)):
                    w_for_max = (
                        s_vals[0] if tidx < top_k else cutlass.Float32(neg_inf)
                    )
                    w_max = cute.arch.shuffle_sync(
                        coop.reduce(warp, w_for_max, binary_op="maximum"), 0
                    )
                    w_exp = (
                        cute.math.exp(s_vals[0] - w_max, fastmath=False)
                        if tidx < top_k
                        else cutlass.Float32(0.0)
                    )
                    w_sum = cute.arch.shuffle_sync(
                        coop.reduce(warp, w_exp, binary_op="add"), 0
                    )
                    w = w_exp / w_sum
                elif cutlass.const_expr(mode == int(RoutingMode.DEEPSEEK_V3)):
                    w_sum = cute.arch.shuffle_sync(
                        coop.reduce(warp, w, binary_op="add"), 0
                    )
                    if w_sum >= cutlass.Float32(1.220703125e-4):
                        w = (w * routed_scale) / w_sum
                    else:
                        w = (
                            (w.to(cutlass.Float64) * routed_scale.to(cutlass.Float64))
                            / (w_sum.to(cutlass.Float64) + cutlass.Float64(1.0e-20))
                        ).to(cutlass.Float32)
                elif cutlass.const_expr(
                    mode == int(RoutingMode.SQRT_SOFTPLUS_BIAS)
                    or (mode == int(RoutingMode.SIGMOID_RENORM) and renormalize)
                ):
                    w_sum = cute.arch.shuffle_sync(
                        coop.reduce(warp, w, binary_op="add"), 0
                    )
                    w = (w / (w_sum + cutlass.Float32(1.0e-20))) * routed_scale

                out_ids = cute.make_tensor(
                    g_topk_ids + m * top_k, cute.make_layout((top_k,))
                )
                out_w = cute.make_tensor(
                    g_topk_weights + m * top_k, cute.make_layout((top_k,))
                )
                if tidx < top_k:
                    eid = unpack_eid(s_keys[0])
                    out_ids[tidx] = eid
                    out_w[tidx] = w.to(cut_weights_dt)
                    smem_routed_ids[m * top_k + tidx] = eid
            cute.arch.sync_threads()
            m = m + cutlass.Int32(1)

        # Phase 2: Build all 6 MoESortTables tensors directly from smem_routed_ids.
        num_expanded = num_tokens * cutlass.Int32(top_k)
        e2p_vec = cute.make_tensor(g_e2p, cute.make_layout((num_expanded,)))
        p2e_vec = cute.make_tensor(g_p2e, cute.make_layout((max_permuted,)))
        t2e_vec = cute.make_tensor(g_t2e, cute.make_layout((max_tiles,)))
        t2mn_vec = cute.make_tensor(g_t2mn, cute.make_layout((max_tiles,)))
        tot_vec = cute.make_tensor(g_total_padded, cute.make_layout((1,)))
        ntiles_vec = cute.make_tensor(g_num_tiles, cute.make_layout((1,)))

        bin_rmem = cute.make_rmem_tensor((sort_ipt,), cutlass.Uint32)
        exp_rmem = cute.make_rmem_tensor((sort_ipt,), cutlass.Int32)
        for i in cutlass.range_constexpr(sort_ipt):
            exp_idx = cutlass.Int32(tidx * sort_ipt + i)
            exp_rmem[i] = exp_idx
            if exp_idx < num_expanded:
                local_e = smem_routed_ids[exp_idx] - local_offset
                if local_e >= cutlass.Int32(0) and local_e < local_num:
                    bin_rmem[i] = cutlass.Uint32(local_e)
                else:
                    e2p_vec[exp_idx] = cutlass.Int32(-1)
                    bin_rmem[i] = cutlass.Uint32(block_threads)
            else:
                bin_rmem[i] = cutlass.Uint32(block_threads)

        counts = coop.histogram(
            block,
            bin_rmem,
            bins=block_threads + 1,
            bins_per_thread=2,
            counter_dtype=cutlass.Int32,
            temp_storage=scratch,
        )
        count_e = counts[0] if cutlass.Int32(tidx) < local_num else cutlass.Int32(0)
        tiles_e = (count_e + cutlass.Int32(tile_size - 1)) // cutlass.Int32(tile_size)

        tiles_agg = coop.ThreadData(1, cutlass.Int32)
        start_tile = coop.exclusive_sum(
            block, tiles_e, temp_storage=scratch, aggregate_output=tiles_agg
        )
        unpadded_start = coop.exclusive_sum(block, count_e, temp_storage=scratch)

        start_row = start_tile * cutlass.Int32(tile_size)
        end_row = start_row + count_e
        smem_pad_delta[tidx] = start_row - unpadded_start
        num_tiles_total = tiles_agg[0]

        if tidx == 0:
            ntiles_vec[0] = num_tiles_total
            tot_vec[0] = num_tiles_total * cutlass.Int32(tile_size)

        # Compact active expert runs so positive lengths strictly precede trailing zeros.
        is_active = cutlass.Int32(1) if tiles_e > cutlass.Int32(0) else cutlass.Int32(0)
        active_agg = coop.ThreadData(1, cutlass.Int32)
        active_pos = coop.exclusive_sum(
            block, is_active, temp_storage=scratch, aggregate_output=active_agg
        )
        if is_active != cutlass.Int32(0):
            smem_run_packed[active_pos] = (
                cutlass.Int64(end_row) << cutlass.Int64(32)
            ) | cutlass.Int64(tidx)
            smem_run_len[active_pos] = tiles_e
        cute.arch.sync_threads()

        num_active = active_agg[0]
        run_val = coop.ThreadData(
            1,
            cutlass.Int64,
            values=(
                smem_run_packed[tidx]
                if cutlass.Int32(tidx) < num_active
                else cutlass.Int64(0),
            ),
        )
        run_len = coop.ThreadData(
            1,
            cutlass.Int32,
            values=(
                smem_run_len[tidx]
                if cutlass.Int32(tidx) < num_active
                else cutlass.Int32(0),
            ),
        )

        win_base = cutlass.Int32(0)
        while win_base < num_tiles_total:
            decoded = coop.run_length_decode(
                block,
                run_val,
                run_len,
                decoded_items_per_thread=rld_ipt,
                decoded_window_offset=win_base,
                temp_storage=scratch,
            )
            for i in cutlass.range_constexpr(rld_ipt):
                tile_i = win_base + cutlass.Int32(tidx * rld_ipt + i)
                if tile_i < num_tiles_total:
                    packed = decoded[i]
                    e_id = cutlass.Int32(packed & cutlass.Int64(0xFFFFFFFF))
                    e_end = cutlass.Int32(packed >> cutlass.Int64(32))
                    next_boundary = (tile_i + cutlass.Int32(1)) * cutlass.Int32(
                        tile_size
                    )
                    mn_lim = next_boundary if next_boundary < e_end else e_end
                    t2e_vec[tile_i] = e_id
                    t2mn_vec[tile_i] = mn_lim
            win_base = win_base + cutlass.Int32(rld_window)

        sorted_bins, sorted_exps = coop.radix_sort_pairs(
            block,
            bin_rmem,
            exp_rmem,
            begin_bit=0,
            end_bit=sort_end_bit,
            blocked_to_striped=True,
            temp_storage=scratch,
        )
        for i in cutlass.range_constexpr(sort_ipt):
            eb = cutlass.Int32(sorted_bins[i])
            if eb < local_num:
                s_rank = cutlass.Int32(i * block_threads + tidx)
                perm_row = s_rank + smem_pad_delta[eb]
                orig_exp = sorted_exps[i]
                p2e_vec[perm_row] = orig_exp
                e2p_vec[orig_exp] = perm_row

    @cute.jit
    def _launch_fused_single_cta(
        g_logits: cute.Pointer,
        g_bias: cute.Pointer,
        g_topk_ids: cute.Pointer,
        g_topk_weights: cute.Pointer,
        g_t2e: cute.Pointer,
        g_t2mn: cute.Pointer,
        g_e2p: cute.Pointer,
        g_p2e: cute.Pointer,
        g_total_padded: cute.Pointer,
        g_num_tiles: cute.Pointer,
        routed_scale: cutlass.Float32,
        num_tokens: cutlass.Int32,
        local_offset: cutlass.Int32,
        local_num: cutlass.Int32,
        max_tiles: cutlass.Int32,
        max_permuted: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        _fused_single_cta_kernel(
            g_logits,
            g_bias,
            g_topk_ids,
            g_topk_weights,
            g_t2e,
            g_t2mn,
            g_e2p,
            g_p2e,
            g_total_padded,
            g_num_tiles,
            routed_scale,
            num_tokens,
            local_offset,
            local_num,
            max_tiles,
            max_permuted,
        ).launch(
            grid=(1, 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    dummy_logits = cute.runtime.make_ptr(
        cut_logits_dt, 16, cutlass.AddressSpace.gmem, assumed_align=4
    )
    dummy_bias = cute.runtime.make_ptr(
        cut_bias_dt, 16, cutlass.AddressSpace.gmem, assumed_align=4
    )
    dummy_i32 = cute.runtime.make_ptr(
        cutlass.Int32, 16, cutlass.AddressSpace.gmem, assumed_align=4
    )
    dummy_w = cute.runtime.make_ptr(
        cut_weights_dt, 16, cutlass.AddressSpace.gmem, assumed_align=4
    )
    return cute.compile(
        _launch_fused_single_cta,
        dummy_logits,
        dummy_bias,
        dummy_i32,
        dummy_w,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        cutlass.Float32(1.0),
        cutlass.Int32(1),
        cutlass.Int32(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(tile_size),
        sample_stream,
    )


def _compile_single_cta_sort_kernel(
    block_threads: int,
    tile_size: int,
    sort_ipt: int,
    sample_stream,
):
    """Compile the single-CTA atomic-free ``coop`` sort kernel for ``N <= 4096``."""
    import cuda.coop.cutlass as coop
    import cutlass
    import cutlass.cute as cute

    sort_end_bit = 9 if block_threads <= 256 else 10
    rld_ipt = 4
    rld_window = block_threads * rld_ipt

    @cute.kernel
    def _single_cta_sort_kernel(
        g_topk_ids: cute.Pointer,
        g_t2e: cute.Pointer,
        g_t2mn: cute.Pointer,
        g_e2p: cute.Pointer,
        g_p2e: cute.Pointer,
        g_total_padded: cute.Pointer,
        g_num_tiles: cute.Pointer,
        num_expanded: cutlass.Int32,
        local_offset: cutlass.Int32,
        local_num: cutlass.Int32,
        max_tiles: cutlass.Int32,
        max_permuted: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        block = coop.this_block()

        arrays = coop.TempStorage(sharing="exclusive")
        scratch = coop.TempStorage(sharing="shared", auto_sync=True)
        smem_pad_delta = arrays.reserve(block_threads, cutlass.Int32)
        smem_run_packed = arrays.reserve(block_threads, cutlass.Int64)
        smem_run_len = arrays.reserve(block_threads, cutlass.Int32)

        ids_vec = cute.make_tensor(g_topk_ids, cute.make_layout((num_expanded,)))
        e2p_vec = cute.make_tensor(g_e2p, cute.make_layout((num_expanded,)))
        p2e_vec = cute.make_tensor(g_p2e, cute.make_layout((max_permuted,)))
        t2e_vec = cute.make_tensor(g_t2e, cute.make_layout((max_tiles,)))
        t2mn_vec = cute.make_tensor(g_t2mn, cute.make_layout((max_tiles,)))
        tot_vec = cute.make_tensor(g_total_padded, cute.make_layout((1,)))
        ntiles_vec = cute.make_tensor(g_num_tiles, cute.make_layout((1,)))

        bin_rmem = cute.make_rmem_tensor((sort_ipt,), cutlass.Uint32)
        exp_rmem = cute.make_rmem_tensor((sort_ipt,), cutlass.Int32)
        for i in cutlass.range_constexpr(sort_ipt):
            exp_idx = cutlass.Int32(tidx * sort_ipt + i)
            exp_rmem[i] = exp_idx
            if exp_idx < num_expanded:
                local_e = ids_vec[exp_idx] - local_offset
                if local_e >= cutlass.Int32(0) and local_e < local_num:
                    bin_rmem[i] = cutlass.Uint32(local_e)
                else:
                    e2p_vec[exp_idx] = cutlass.Int32(-1)
                    bin_rmem[i] = cutlass.Uint32(block_threads)
            else:
                bin_rmem[i] = cutlass.Uint32(block_threads)

        counts = coop.histogram(
            block,
            bin_rmem,
            bins=block_threads + 1,
            bins_per_thread=2,
            counter_dtype=cutlass.Int32,
            temp_storage=scratch,
        )
        count_e = counts[0] if cutlass.Int32(tidx) < local_num else cutlass.Int32(0)
        tiles_e = (count_e + cutlass.Int32(tile_size - 1)) // cutlass.Int32(tile_size)

        tiles_agg = coop.ThreadData(1, cutlass.Int32)
        start_tile = coop.exclusive_sum(
            block, tiles_e, temp_storage=scratch, aggregate_output=tiles_agg
        )
        unpadded_start = coop.exclusive_sum(block, count_e, temp_storage=scratch)

        start_row = start_tile * cutlass.Int32(tile_size)
        end_row = start_row + count_e
        smem_pad_delta[tidx] = start_row - unpadded_start
        num_tiles_total = tiles_agg[0]

        if tidx == 0:
            ntiles_vec[0] = num_tiles_total
            tot_vec[0] = num_tiles_total * cutlass.Int32(tile_size)

        is_active = cutlass.Int32(1) if tiles_e > cutlass.Int32(0) else cutlass.Int32(0)
        active_agg = coop.ThreadData(1, cutlass.Int32)
        active_pos = coop.exclusive_sum(
            block, is_active, temp_storage=scratch, aggregate_output=active_agg
        )
        if is_active != cutlass.Int32(0):
            smem_run_packed[active_pos] = (
                cutlass.Int64(end_row) << cutlass.Int64(32)
            ) | cutlass.Int64(tidx)
            smem_run_len[active_pos] = tiles_e
        cute.arch.sync_threads()

        num_active = active_agg[0]
        run_val = coop.ThreadData(
            1,
            cutlass.Int64,
            values=(
                smem_run_packed[tidx]
                if cutlass.Int32(tidx) < num_active
                else cutlass.Int64(0),
            ),
        )
        run_len = coop.ThreadData(
            1,
            cutlass.Int32,
            values=(
                smem_run_len[tidx]
                if cutlass.Int32(tidx) < num_active
                else cutlass.Int32(0),
            ),
        )

        win_base = cutlass.Int32(0)
        while win_base < num_tiles_total:
            decoded = coop.run_length_decode(
                block,
                run_val,
                run_len,
                decoded_items_per_thread=rld_ipt,
                decoded_window_offset=win_base,
                temp_storage=scratch,
            )
            for i in cutlass.range_constexpr(rld_ipt):
                tile_i = win_base + cutlass.Int32(tidx * rld_ipt + i)
                if tile_i < num_tiles_total:
                    packed = decoded[i]
                    e_id = cutlass.Int32(packed & cutlass.Int64(0xFFFFFFFF))
                    e_end = cutlass.Int32(packed >> cutlass.Int64(32))
                    next_boundary = (tile_i + cutlass.Int32(1)) * cutlass.Int32(
                        tile_size
                    )
                    mn_lim = next_boundary if next_boundary < e_end else e_end
                    t2e_vec[tile_i] = e_id
                    t2mn_vec[tile_i] = mn_lim
            win_base = win_base + cutlass.Int32(rld_window)

        sorted_bins, sorted_exps = coop.radix_sort_pairs(
            block,
            bin_rmem,
            exp_rmem,
            begin_bit=0,
            end_bit=sort_end_bit,
            blocked_to_striped=True,
            temp_storage=scratch,
        )
        for i in cutlass.range_constexpr(sort_ipt):
            eb = cutlass.Int32(sorted_bins[i])
            if eb < local_num:
                s_rank = cutlass.Int32(i * block_threads + tidx)
                perm_row = s_rank + smem_pad_delta[eb]
                orig_exp = sorted_exps[i]
                p2e_vec[perm_row] = orig_exp
                e2p_vec[orig_exp] = perm_row

    @cute.jit
    def _launch_single_cta_sort(
        g_topk_ids: cute.Pointer,
        g_t2e: cute.Pointer,
        g_t2mn: cute.Pointer,
        g_e2p: cute.Pointer,
        g_p2e: cute.Pointer,
        g_total_padded: cute.Pointer,
        g_num_tiles: cute.Pointer,
        num_expanded: cutlass.Int32,
        local_offset: cutlass.Int32,
        local_num: cutlass.Int32,
        max_tiles: cutlass.Int32,
        max_permuted: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        _single_cta_sort_kernel(
            g_topk_ids,
            g_t2e,
            g_t2mn,
            g_e2p,
            g_p2e,
            g_total_padded,
            g_num_tiles,
            num_expanded,
            local_offset,
            local_num,
            max_tiles,
            max_permuted,
        ).launch(
            grid=(1, 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    dummy_i32 = cute.runtime.make_ptr(
        cutlass.Int32, 16, cutlass.AddressSpace.gmem, assumed_align=4
    )
    return cute.compile(
        _launch_single_cta_sort,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        cutlass.Int32(1),
        cutlass.Int32(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(tile_size),
        sample_stream,
    )


def _compile_multi_cta_sort_pipeline(
    block_threads: int,
    tile_size: int,
    sample_stream,
):
    """Compile the 3-stage multi-CTA atomic-free ``coop`` sort pipeline for large prefill ``N > 4096``."""
    import cuda.coop.cutlass as coop
    import cutlass
    import cutlass.cute as cute

    ipt = MULTI_SORT_IPT
    tile_n = block_threads * ipt
    sort_end_bit = 9 if block_threads <= 256 else 10
    rld_ipt = 4
    rld_window = block_threads * rld_ipt

    @cute.kernel
    def _tiled_hist_kernel(
        g_topk_ids: cute.Pointer,
        g_cta_hist: cute.Pointer,
        num_expanded: cutlass.Int32,
        local_offset: cutlass.Int32,
        local_num: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        block = coop.this_block()
        scratch = coop.TempStorage(sharing="shared", auto_sync=True)

        ids_vec = cute.make_tensor(g_topk_ids, cute.make_layout((num_expanded,)))
        cta_row = cute.make_tensor(
            g_cta_hist + bidx * block_threads, cute.make_layout((block_threads,))
        )

        base_idx = bidx * cutlass.Int32(tile_n)
        bin_rmem = cute.make_rmem_tensor((ipt,), cutlass.Uint32)
        for i in cutlass.range_constexpr(ipt):
            exp_idx = base_idx + cutlass.Int32(tidx * ipt + i)
            if exp_idx < num_expanded:
                local_e = ids_vec[exp_idx] - local_offset
                if local_e >= cutlass.Int32(0) and local_e < local_num:
                    bin_rmem[i] = cutlass.Uint32(local_e)
                else:
                    bin_rmem[i] = cutlass.Uint32(block_threads)
            else:
                bin_rmem[i] = cutlass.Uint32(block_threads)

        counts = coop.histogram(
            block,
            bin_rmem,
            bins=block_threads + 1,
            bins_per_thread=2,
            counter_dtype=cutlass.Int32,
            temp_storage=scratch,
        )
        cta_row[tidx] = counts[0] if cutlass.Int32(tidx) < local_num else cutlass.Int32(0)

    @cute.kernel
    def _scan_tiles_rld_kernel(
        g_cta_hist: cute.Pointer,
        g_expert_start_row: cute.Pointer,
        g_t2e: cute.Pointer,
        g_t2mn: cute.Pointer,
        g_total_padded: cute.Pointer,
        g_num_tiles: cute.Pointer,
        num_ctas: cutlass.Int32,
        local_num: cutlass.Int32,
        max_tiles: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        block = coop.this_block()
        arrays = coop.TempStorage(sharing="exclusive")
        scratch = coop.TempStorage(sharing="shared", auto_sync=True)

        smem_run_packed = arrays.reserve(block_threads, cutlass.Int64)
        smem_run_len = arrays.reserve(block_threads, cutlass.Int32)

        hist_mat = cute.make_tensor(
            g_cta_hist, cute.make_layout((num_ctas * block_threads,))
        )
        start_row_vec = cute.make_tensor(
            g_expert_start_row, cute.make_layout((block_threads,))
        )
        t2e_vec = cute.make_tensor(g_t2e, cute.make_layout((max_tiles,)))
        t2mn_vec = cute.make_tensor(g_t2mn, cute.make_layout((max_tiles,)))
        tot_vec = cute.make_tensor(g_total_padded, cute.make_layout((1,)))
        ntiles_vec = cute.make_tensor(g_num_tiles, cute.make_layout((1,)))

        running = cutlass.Int32(0)
        if cutlass.Int32(tidx) < local_num:
            c = cutlass.Int32(0)
            while c < num_ctas:
                idx = c * cutlass.Int32(block_threads) + cutlass.Int32(tidx)
                h = hist_mat[idx]
                hist_mat[idx] = running
                running = running + h
                c = c + cutlass.Int32(1)

        count_e = running
        tiles_e = (count_e + cutlass.Int32(tile_size - 1)) // cutlass.Int32(tile_size)
        tiles_agg = coop.ThreadData(1, cutlass.Int32)
        start_tile = coop.exclusive_sum(
            block, tiles_e, temp_storage=scratch, aggregate_output=tiles_agg
        )
        start_row = start_tile * cutlass.Int32(tile_size)
        end_row = start_row + count_e
        start_row_vec[tidx] = start_row

        num_tiles_total = tiles_agg[0]
        if tidx == 0:
            ntiles_vec[0] = num_tiles_total
            tot_vec[0] = num_tiles_total * cutlass.Int32(tile_size)

        is_active = cutlass.Int32(1) if tiles_e > cutlass.Int32(0) else cutlass.Int32(0)
        active_agg = coop.ThreadData(1, cutlass.Int32)
        active_pos = coop.exclusive_sum(
            block, is_active, temp_storage=scratch, aggregate_output=active_agg
        )
        if is_active != cutlass.Int32(0):
            smem_run_packed[active_pos] = (
                cutlass.Int64(end_row) << cutlass.Int64(32)
            ) | cutlass.Int64(tidx)
            smem_run_len[active_pos] = tiles_e
        cute.arch.sync_threads()

        num_active = active_agg[0]
        run_val = coop.ThreadData(
            1,
            cutlass.Int64,
            values=(
                smem_run_packed[tidx]
                if cutlass.Int32(tidx) < num_active
                else cutlass.Int64(0),
            ),
        )
        run_len = coop.ThreadData(
            1,
            cutlass.Int32,
            values=(
                smem_run_len[tidx]
                if cutlass.Int32(tidx) < num_active
                else cutlass.Int32(0),
            ),
        )

        win_base = cutlass.Int32(0)
        while win_base < num_tiles_total:
            decoded = coop.run_length_decode(
                block,
                run_val,
                run_len,
                decoded_items_per_thread=rld_ipt,
                decoded_window_offset=win_base,
                temp_storage=scratch,
            )
            for i in cutlass.range_constexpr(rld_ipt):
                tile_i = win_base + cutlass.Int32(tidx * rld_ipt + i)
                if tile_i < num_tiles_total:
                    packed = decoded[i]
                    e_id = cutlass.Int32(packed & cutlass.Int64(0xFFFFFFFF))
                    e_end = cutlass.Int32(packed >> cutlass.Int64(32))
                    next_boundary = (tile_i + cutlass.Int32(1)) * cutlass.Int32(
                        tile_size
                    )
                    mn_lim = next_boundary if next_boundary < e_end else e_end
                    t2e_vec[tile_i] = e_id
                    t2mn_vec[tile_i] = mn_lim
            win_base = win_base + cutlass.Int32(rld_window)

    @cute.kernel
    def _tiled_scatter_kernel(
        g_topk_ids: cute.Pointer,
        g_cta_offset: cute.Pointer,
        g_expert_start_row: cute.Pointer,
        g_e2p: cute.Pointer,
        g_p2e: cute.Pointer,
        num_expanded: cutlass.Int32,
        local_offset: cutlass.Int32,
        local_num: cutlass.Int32,
        max_permuted: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        block = coop.this_block()
        arrays = coop.TempStorage(sharing="exclusive")
        scratch = coop.TempStorage(sharing="shared", auto_sync=True)
        smem_pad_delta = arrays.reserve(block_threads, cutlass.Int32)

        ids_vec = cute.make_tensor(g_topk_ids, cute.make_layout((num_expanded,)))
        cta_off_row = cute.make_tensor(
            g_cta_offset + bidx * block_threads, cute.make_layout((block_threads,))
        )
        start_row_vec = cute.make_tensor(
            g_expert_start_row, cute.make_layout((block_threads,))
        )
        e2p_vec = cute.make_tensor(g_e2p, cute.make_layout((num_expanded,)))
        p2e_vec = cute.make_tensor(g_p2e, cute.make_layout((max_permuted,)))

        cta_expert_base = start_row_vec[tidx] + cta_off_row[tidx]

        base_idx = bidx * cutlass.Int32(tile_n)
        bin_rmem = cute.make_rmem_tensor((ipt,), cutlass.Uint32)
        exp_rmem = cute.make_rmem_tensor((ipt,), cutlass.Int32)
        for i in cutlass.range_constexpr(ipt):
            exp_idx = base_idx + cutlass.Int32(tidx * ipt + i)
            exp_rmem[i] = exp_idx
            if exp_idx < num_expanded:
                local_e = ids_vec[exp_idx] - local_offset
                if local_e >= cutlass.Int32(0) and local_e < local_num:
                    bin_rmem[i] = cutlass.Uint32(local_e)
                else:
                    e2p_vec[exp_idx] = cutlass.Int32(-1)
                    bin_rmem[i] = cutlass.Uint32(block_threads)
            else:
                bin_rmem[i] = cutlass.Uint32(block_threads)

        counts = coop.histogram(
            block,
            bin_rmem,
            bins=block_threads + 1,
            bins_per_thread=2,
            counter_dtype=cutlass.Int32,
            temp_storage=scratch,
        )
        count_e = counts[0] if cutlass.Int32(tidx) < local_num else cutlass.Int32(0)
        tile_unpadded_start = coop.exclusive_sum(block, count_e, temp_storage=scratch)
        smem_pad_delta[tidx] = cta_expert_base - tile_unpadded_start
        cute.arch.sync_threads()

        sorted_bins, sorted_exps = coop.radix_sort_pairs(
            block,
            bin_rmem,
            exp_rmem,
            begin_bit=0,
            end_bit=sort_end_bit,
            blocked_to_striped=True,
            temp_storage=scratch,
        )
        for i in cutlass.range_constexpr(ipt):
            eb = cutlass.Int32(sorted_bins[i])
            if eb < local_num:
                s_rank = cutlass.Int32(i * block_threads + tidx)
                perm_row = s_rank + smem_pad_delta[eb]
                orig_exp = sorted_exps[i]
                p2e_vec[perm_row] = orig_exp
                e2p_vec[orig_exp] = perm_row

    @cute.jit
    def _launch_multi_cta_sort(
        g_topk_ids: cute.Pointer,
        g_cta_hist: cute.Pointer,
        g_expert_start_row: cute.Pointer,
        g_t2e: cute.Pointer,
        g_t2mn: cute.Pointer,
        g_e2p: cute.Pointer,
        g_p2e: cute.Pointer,
        g_total_padded: cute.Pointer,
        g_num_tiles: cute.Pointer,
        num_expanded: cutlass.Int32,
        num_ctas: cutlass.Int32,
        local_offset: cutlass.Int32,
        local_num: cutlass.Int32,
        max_tiles: cutlass.Int32,
        max_permuted: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        _tiled_hist_kernel(
            g_topk_ids, g_cta_hist, num_expanded, local_offset, local_num
        ).launch(grid=(num_ctas, 1, 1), block=(block_threads, 1, 1), stream=stream)
        _scan_tiles_rld_kernel(
            g_cta_hist,
            g_expert_start_row,
            g_t2e,
            g_t2mn,
            g_total_padded,
            g_num_tiles,
            num_ctas,
            local_num,
            max_tiles,
        ).launch(grid=(1, 1, 1), block=(block_threads, 1, 1), stream=stream)
        _tiled_scatter_kernel(
            g_topk_ids,
            g_cta_hist,
            g_expert_start_row,
            g_e2p,
            g_p2e,
            num_expanded,
            local_offset,
            local_num,
            max_permuted,
        ).launch(grid=(num_ctas, 1, 1), block=(block_threads, 1, 1), stream=stream)

    dummy_i32 = cute.runtime.make_ptr(
        cutlass.Int32, 16, cutlass.AddressSpace.gmem, assumed_align=4
    )
    return tile_n, cute.compile(
        _launch_multi_cta_sort,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(tile_size),
        sample_stream,
    )


def _get_cached_kernel(key: tuple, builder):
    fn = _KERNEL_CACHE.get(key)
    if fn is not None:
        return fn
    with _COMPILE_LOCK:
        fn = _KERNEL_CACHE.get(key)
        if fn is None:
            fn = builder()
            _KERNEL_CACHE[key] = fn
    return fn


def coop_moe_sort(
    token_selected_experts: torch.Tensor,
    token_final_scales: Optional[torch.Tensor],
    num_experts: int,
    top_k: int,
    local_expert_offset: int,
    local_num_experts: int,
    tile_tokens_dim: int = 128,
) -> tuple[torch.Tensor, ...]:
    """Build the six ``MoESortTables`` int32 tensors from ``token_selected_experts`` using ``cuda.coop.cutlass``."""
    if not token_selected_experts.is_cuda or token_selected_experts.dtype != torch.int32:
        raise ValueError(
            f"token_selected_experts must be CUDA int32, got {token_selected_experts.device} {token_selected_experts.dtype}"
        )
    if token_selected_experts.ndim != 2 or not token_selected_experts.is_contiguous():
        raise ValueError(
            f"token_selected_experts must be contiguous 2D [M, top_k], got shape={tuple(token_selected_experts.shape)}"
        )
    num_tokens, width = token_selected_experts.shape
    if width != top_k or num_tokens <= 0:
        raise ValueError(
            f"Invalid token_selected_experts shape {tuple(token_selected_experts.shape)} for top_k={top_k}"
        )
    if token_final_scales is not None and (
        not token_final_scales.is_cuda or token_final_scales.shape != (num_tokens, top_k)
    ):
        raise ValueError("token_final_scales shape/device mismatch")
    if tile_tokens_dim not in SUPPORTED_TILE_SIZES:
        raise ValueError(f"Unsupported tile_tokens_dim={tile_tokens_dim}")
    if local_expert_offset < 0 or local_num_experts <= 0 or local_num_experts > MAX_EXPERTS:
        raise ValueError(
            f"Invalid local expert range [{local_expert_offset}, {local_expert_offset + local_num_experts})"
        )

    import cutlass
    from cuda.bindings import driver as cuda

    device = token_selected_experts.device
    max_tiles, max_permuted, outputs = _alloc_sort_outputs(
        num_tokens, top_k, local_num_experts, tile_tokens_dim, device
    )
    t2e, t2mn, e2p, p2e, tot_pad, n_tiles = outputs
    num_expanded = num_tokens * top_k
    block_threads = _select_block_threads(local_num_experts)
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    p_i32 = lambda t: cute_dsl_utils.gmem_ptr(t, cutlass.Int32, assumed_align=4)

    if num_expanded <= SINGLE_SORT_MAX_EXPANDED:
        sort_ipt = _select_sort_ipt(num_expanded, block_threads)
        key = ("single_cta_sort", block_threads, tile_tokens_dim, sort_ipt)
        fn = _get_cached_kernel(
            key,
            lambda: _compile_single_cta_sort_kernel(
                block_threads, tile_tokens_dim, sort_ipt, stream
            ),
        )
        fn(
            p_i32(token_selected_experts),
            p_i32(t2e),
            p_i32(t2mn),
            p_i32(e2p),
            p_i32(p2e),
            p_i32(tot_pad),
            p_i32(n_tiles),
            cutlass.Int32(num_expanded),
            cutlass.Int32(local_expert_offset),
            cutlass.Int32(local_num_experts),
            cutlass.Int32(max_tiles),
            cutlass.Int32(max_permuted),
            stream,
        )
    else:
        tile_n = block_threads * MULTI_SORT_IPT
        num_ctas = (num_expanded + tile_n - 1) // tile_n
        cta_hist = torch.empty((num_ctas, block_threads), dtype=torch.int32, device=device)
        expert_start_row = torch.empty((block_threads,), dtype=torch.int32, device=device)
        key = ("multi_cta_sort", block_threads, tile_tokens_dim)
        fn = _get_cached_kernel(
            key,
            lambda: _compile_multi_cta_sort_pipeline(
                block_threads, tile_tokens_dim, stream
            )[1],
        )
        fn(
            p_i32(token_selected_experts),
            p_i32(cta_hist),
            p_i32(expert_start_row),
            p_i32(t2e),
            p_i32(t2mn),
            p_i32(e2p),
            p_i32(p2e),
            p_i32(tot_pad),
            p_i32(n_tiles),
            cutlass.Int32(num_expanded),
            cutlass.Int32(num_ctas),
            cutlass.Int32(local_expert_offset),
            cutlass.Int32(local_num_experts),
            cutlass.Int32(max_tiles),
            cutlass.Int32(max_permuted),
            stream,
        )
    return outputs


def coop_moe_route_and_sort(
    router_logits: torch.Tensor,
    *,
    top_k: int,
    local_expert_offset: int,
    local_num_experts: int,
    tile_size: int = 128,
    mode: RoutingMode = RoutingMode.TOPK_SOFTMAX,
    bias: Optional[torch.Tensor] = None,
    n_group: int = 1,
    topk_group: int = 1,
    routed_scaling_factor: float = 1.0,
    renormalize: bool = True,
    output_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
    """Route ``router_logits`` and build ``MoESortTables`` using ``cuda.coop.cutlass``.

    For small decode batches (``M <= SINGLE_CTA_MAX_M`` and ``M * top_k <= 256``), executes a
    single-CTA fused kernel in **one launch** with zero intermediate global-memory round-trip.
    For larger batches, launches the parallel 1-CTA-per-token ``coop`` router followed by the
    atomic-free ``coop`` sort.
    """
    if not router_logits.is_cuda or router_logits.ndim != 2 or not router_logits.is_contiguous():
        raise ValueError(
            f"router_logits must be contiguous 2D CUDA tensor, got {router_logits.device} {tuple(router_logits.shape)}"
        )
    if router_logits.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"Unsupported router_logits dtype: {router_logits.dtype}")
    if output_dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"Unsupported output_dtype: {output_dtype}")

    num_tokens, num_experts = router_logits.shape
    if not serves_route_and_sort(
        num_tokens,
        num_experts,
        top_k,
        local_expert_offset,
        local_num_experts,
        router_logits.device,
        n_group=n_group,
        topk_group=topk_group,
        tile_size=tile_size,
    ):
        raise ValueError(
            f"Shape not served by coop_moe_route_and_sort: M={num_tokens}, E={num_experts}, K={top_k}"
        )

    has_bias = bias is not None
    if has_bias:
        if (
            not bias.is_cuda
            or bias.device != router_logits.device
            or bias.ndim != 1
            or bias.numel() != num_experts
            or not bias.is_contiguous()
            or bias.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        ):
            raise ValueError("bias must be contiguous 1D CUDA float32/bfloat16/float16 [num_experts]")
        bias_dtype = bias.dtype
    else:
        bias_dtype = torch.float32

    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda

    device = router_logits.device
    topk_ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((num_tokens, top_k), dtype=output_dtype, device=device)
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)

    cut_logits_dt = _cutlass_dtype_for_torch(router_logits.dtype)
    cut_bias_dt = _cutlass_dtype_for_torch(bias_dtype)
    cut_weights_dt = _cutlass_dtype_for_torch(output_dtype)

    p_logits = cute_dsl_utils.gmem_ptr(
        router_logits, cut_logits_dt, assumed_align=router_logits.element_size()
    )
    p_bias = (
        cute_dsl_utils.gmem_ptr(bias, cut_bias_dt, assumed_align=bias.element_size())
        if has_bias
        else cute.runtime.make_ptr(
            cut_bias_dt, router_logits.data_ptr(), cutlass.AddressSpace.gmem, assumed_align=4
        )
    )
    p_ids = cute_dsl_utils.gmem_ptr(topk_ids, cutlass.Int32, assumed_align=4)
    p_w = cute_dsl_utils.gmem_ptr(
        topk_weights, cut_weights_dt, assumed_align=topk_weights.element_size()
    )

    num_expanded = num_tokens * top_k
    block_threads = _select_block_threads(max(num_experts, local_num_experts))

    # Single-launch fused CTA for latency-critical decode batches.
    if num_tokens <= SINGLE_CTA_MAX_M and num_expanded <= block_threads:
        max_tiles, max_permuted, sort_outputs = _alloc_sort_outputs(
            num_tokens, top_k, local_num_experts, tile_size, device
        )
        t2e, t2mn, e2p, p2e, tot_pad, n_tiles = sort_outputs
        p_i32 = lambda t: cute_dsl_utils.gmem_ptr(t, cutlass.Int32, assumed_align=4)
        key = (
            "fused_single_cta",
            block_threads,
            num_experts,
            top_k,
            tile_size,
            1,
            int(mode),
            has_bias,
            n_group,
            topk_group,
            renormalize,
            str(router_logits.dtype),
            str(bias_dtype),
            str(output_dtype),
        )
        fn = _get_cached_kernel(
            key,
            lambda: _compile_single_cta_fused_route_sort_kernel(
                block_threads,
                num_experts,
                top_k,
                tile_size,
                1,
                int(mode),
                has_bias,
                n_group,
                topk_group,
                renormalize,
                router_logits.dtype,
                bias_dtype,
                output_dtype,
                stream,
            ),
        )
        fn(
            p_logits,
            p_bias,
            p_ids,
            p_w,
            p_i32(t2e),
            p_i32(t2mn),
            p_i32(e2p),
            p_i32(p2e),
            p_i32(tot_pad),
            p_i32(n_tiles),
            cutlass.Float32(float(routed_scaling_factor)),
            cutlass.Int32(num_tokens),
            cutlass.Int32(local_expert_offset),
            cutlass.Int32(local_num_experts),
            cutlass.Int32(max_tiles),
            cutlass.Int32(max_permuted),
            stream,
        )
        return topk_ids, topk_weights, sort_outputs

    # Parallel multi-CTA routing across all SMs + atomic-free coop sort.
    route_threads = _select_block_threads(num_experts)
    r_key = (
        "parallel_route",
        route_threads,
        num_experts,
        top_k,
        int(mode),
        has_bias,
        n_group,
        topk_group,
        renormalize,
        str(router_logits.dtype),
        str(bias_dtype),
        str(output_dtype),
    )
    route_fn = _get_cached_kernel(
        r_key,
        lambda: _compile_route_kernel(
            route_threads,
            num_experts,
            top_k,
            int(mode),
            has_bias,
            n_group,
            topk_group,
            renormalize,
            router_logits.dtype,
            bias_dtype,
            output_dtype,
            stream,
        ),
    )
    route_fn(
        p_logits,
        p_bias,
        p_ids,
        p_w,
        cutlass.Float32(float(routed_scaling_factor)),
        cutlass.Int32(num_tokens),
        stream,
    )
    sort_outputs = coop_moe_sort(
        topk_ids,
        topk_weights,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=local_expert_offset,
        local_num_experts=local_num_experts,
        tile_tokens_dim=tile_size,
    )
    return topk_ids, topk_weights, sort_outputs
