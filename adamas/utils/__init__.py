import torch
import math
from typing import Optional

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

try:
    import adamas._kernels as _kernels
except ImportError:
    _kernels = None

from adamas.utils.utils import TensorLayout
from adamas.utils.kv_cache import KvCache
from adamas.utils.controller import InferenceController
from adamas.utils.decode_wrapper import BatchDecodeWithPagedKVCacheWrapper
from adamas import npu_backend as _npu

__all__ = [
    'TensorLayout',
    'KvCache',
    'InferenceController',
    "BatchDecodeWithPagedKVCacheWrapper",
    "append_kvh",
    "append_kvh_decode_fused",
    "prefill_forward",
    "decode_estimate",
    "decode_estimate_topk",
    "decode_topk",
    "decode_sparse_attn",
    "rms_norm_forward",
    "apply_rope_in_place",
    "pack_2bit",
]


def apply_rope_in_place(
    q: torch.Tensor,
    k: torch.Tensor,
    past_kv_len: int,
    rope_scale: Optional[float] = None,
    rope_theta: Optional[float] = None,
):
    if rope_scale is None:
        rope_scale = 1.0
    if rope_theta is None:
        rope_theta = 1e4
    if _npu.is_npu_tensor(q) or _kernels is None:
        _npu.apply_rope_in_place_npu(q, k, past_kv_len, rope_scale, rope_theta)
        return
    _kernels.apply_rope_in_place(q, k, past_kv_len, rope_scale, rope_theta)


def pack_2bit(
    h: torch.Tensor,
    past_kv_len: int,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    seq_len, num_heads, head_dim = h.shape
    o = torch.empty(seq_len, num_heads, head_dim // 8, dtype=dtype, device=h.device)
    _kernels.pack_2bit(h, o, past_kv_len)
    return o


def rms_norm_forward(
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    if _npu.is_npu_tensor(input) or _kernels is None:
        return _npu.rms_norm_forward_npu(input, weight, epsilon)
    o = torch.empty_like(input, dtype=input.dtype, device=input.device)
    _kernels.rms_norm_forward(input, weight, o, epsilon)
    return o


def append_kvh(
    k: torch.Tensor,
    v: torch.Tensor,
    h_k: torch.Tensor,
    iController: InferenceController,
    layer_idx: int,
    h_q: Optional[torch.Tensor] = None,
):
    if getattr(iController, "is_npu", False) or _npu.is_npu_tensor(k):
        return _npu.append_kvh_npu(k, v, h_k, iController, layer_idx, h_q)
    seq_len, num_kv_heads, head_dim = k.shape
    if seq_len > 1:
        _kernels.append_kv_cache_prefill(
            k, v, h_k,
            iController.kv_cache.buf_layer(layer_idx),
            iController.kv_indices_with_last,
            iController.kv_indptr_for_append,
            iController.kv_cache.last_page_len,
            iController.kv_last_page_idx,
            iController.hadamard_cache.buf_layer(layer_idx),
            iController.hadamard_indices,
            iController.hadamard_indptr_for_append,
            iController.hadamard_cache.last_page_len,
            iController.hadamard_last_page_idx,
            iController.layout,
        )
    else:
        o = torch.empty(seq_len, iController.num_qo_heads, head_dim // 8, dtype=h_q.dtype, device=h_q.device)
        _kernels.append_kv_cache_decode(
            k, v, h_q, h_k, o,
            iController.kv_cache.buf_layer(layer_idx),
            iController.kv_indices_with_last,
            iController.kv_indptr_for_append,
            iController.kv_cache.last_page_len,
            iController.kv_last_page_idx,
            iController.hadamard_cache.buf_layer(layer_idx),
            iController.hadamard_indices,
            iController.hadamard_indptr_for_append,
            iController.hadamard_cache.last_page_len,
            iController.hadamard_last_page_idx,
            iController.layout,
        )
        return o


def append_kvh_decode_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    iController: InferenceController,
    layer_idx: int,
):
    if getattr(iController, "is_npu", False) or _npu.is_npu_tensor(k):
        return _npu.append_kvh_decode_fused_npu(q, k, v, iController, layer_idx)
    seq_len, num_kv_heads, head_dim = k.shape
    o = torch.empty(seq_len, iController.num_qo_heads, head_dim // 8, dtype=q.dtype, device=q.device)
    _kernels.append_kv_cache_decode_fused(
        q, k, v, o,
        iController.kv_cache.buf_layer(layer_idx),
        iController.kv_indices_with_last,
        iController.kv_indptr_for_append,
        iController.kv_cache.last_page_len,
        iController.kv_last_page_idx,
        iController.hadamard_cache.buf_layer(layer_idx),
        iController.hadamard_indices,
        iController.hadamard_indptr_for_append,
        iController.hadamard_cache.last_page_len,
        iController.hadamard_last_page_idx,
        iController.layout,
    )
    return o


def prefill_forward(
    q: torch.Tensor,
    iController: InferenceController,
    layer_idx: int,
    rope_scale: Optional[float] = None,
    rope_theta: Optional[float] = None,
) -> torch.Tensor:
    if getattr(iController, "is_npu", False) or _npu.is_npu_tensor(q):
        return _npu.prefill_forward_npu(q, iController, layer_idx)
    if rope_scale is None:
        rope_scale = 1.0
    if rope_theta is None:
        rope_theta = 1e4
    return _kernels.prefill_with_paged_kv_cache(
        q,
        iController.kv_cache.buf_layer(layer_idx),
        iController.kv_indices_with_last,
        iController.prefill_q_indptr,
        iController.kv_indptr_for_append,
        iController.kv_cache.last_page_len,
        iController.kv_last_page_idx,
        True,
        iController.layout,
        False,
        rope_scale,
        rope_theta,
    )


def decode_estimate(
    q: torch.Tensor,
    iController: InferenceController,
    layer_idx: int,
) -> torch.Tensor:
    o = torch.empty((iController.num_qo_heads, iController.hadamard_cache.seqlen - 1), dtype=q.dtype, device=q.device)
    _kernels.estimate_attn_score(
        q, o,
        iController.hadamard_cache.buf_layer(layer_idx),
        iController.hadamard_indices,
        iController.hadamard_indptr_for_append,
        iController.hadamard_cache.last_page_len,
        iController.hadamard_last_page_idx,
        iController.layout,
    )
    return o


def decode_topk(
    estimated_attn_score: torch.Tensor,
    iController: InferenceController,
):
    page_budget = iController.inference_page_budget - 1
    _kernels.topk_filtering(
        estimated_attn_score,
        iController.kv_indices_without_last,
        iController.topk_dout_buffer,
        iController.topk_dindices_buffer,
        iController.topk_buf,
        page_budget,
    )


def decode_estimate_topk(
    q: torch.Tensor,
    iController: InferenceController,
    layer_idx: int,
):
    if getattr(iController, "is_npu", False):
        _npu.decode_estimate_topk_npu(q, iController, layer_idx)
        return
    page_budget = iController.inference_page_budget - 1
    _kernels.estimate_topk_filtering(
        q,
        iController.group_topk_dout_buffer,
        iController.group_topk_dindices_buffer,
        iController.topk_dout_buffer,
        iController.topk_dindices_buffer,
        iController.estimate_topk_candidate_values,
        iController.topk_buf,
        iController.hadamard_cache.buf_layer(layer_idx),
        iController.hadamard_indices,
        iController.hadamard_indptr_for_append,
        iController.hadamard_cache.last_page_len,
        iController.hadamard_last_page_idx,
        iController.layout,
        page_budget,
    )


def decode_sparse_attn(
    q: torch.Tensor,
    iController: InferenceController,
    layer_idx: int,
    topk_indices: torch.Tensor,
    rope_scale: Optional[float] = None,
    rope_theta: Optional[float] = None,
) -> torch.Tensor:
    if getattr(iController, "is_npu", False) or _npu.is_npu_tensor(q):
        return _npu.decode_sparse_attn_npu(q, iController, layer_idx, topk_indices)
    o = torch.empty_like(q, dtype=q.dtype, device=q.device)
    iController._decode_handler.forward(
        q, o,
        iController.kv_cache.buf_layer(layer_idx),
        topk_indices,
        iController.kv_indptr_for_approx_decode,
        iController.kv_cache.last_page_len,
        iController.kv_last_page_idx,
        rope_scale,
        rope_theta,
    )
    return o
