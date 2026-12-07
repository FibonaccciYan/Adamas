"""Ascend 910B2 / CANN 9.0.0 native backend for Adamas end-to-end inference."""

import ctypes
import math
import os
import subprocess
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import torch_npu
except ImportError:
    torch_npu = None

import faster_hadamard_transform


def is_npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


def is_npu_tensor(t: torch.Tensor) -> bool:
    return t.device.type == "npu"


def synchronize(device=None):
    if is_npu_available():
        torch.npu.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize(device)


def empty_cache():
    if is_npu_available():
        torch.npu.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def nvtx_push(msg: str):
    if torch.cuda.is_available() and not is_npu_available():
        torch.cuda.nvtx.range_push(msg)


def nvtx_pop():
    if torch.cuda.is_available() and not is_npu_available():
        torch.cuda.nvtx.range_pop()


# ---------------------------------------------------------------------------
# Custom AscendC 2-bit Sparse Attention Kernel Loader & Static Lookup Tables
# ---------------------------------------------------------------------------

_ASCENDC_LIB = None
_PTA_BRIDGE_LIB = None
_ASCENDC_LOAD_TRIED = False
_ASCENDC_STATIC_TABLES = {}


def _get_ascendc_lib():
    global _ASCENDC_LIB, _PTA_BRIDGE_LIB, _ASCENDC_LOAD_TRIED
    if _ASCENDC_LOAD_TRIED:
        return _ASCENDC_LIB
    _ASCENDC_LOAD_TRIED = True
    if os.environ.get("ADAMAS_DISABLE_ASCENDC", "0") == "1" or torch_npu is None:
        return None

    csrc_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
    build_sh = os.path.join(csrc_dir, "build_npu_kernels.sh")
    cpp_path = os.path.join(csrc_dir, "adamas_npu_kernels.cpp")
    bridge_cpp = os.path.join(csrc_dir, "adamas_pta_bridge.cpp")
    so_path = os.path.join(csrc_dir, "libadamas_npu_kernels.so")
    bridge_so = os.path.join(csrc_dir, "libadamas_pta_bridge.so")

    need_build = (
        not os.path.exists(so_path)
        or not os.path.exists(bridge_so)
        or (os.path.exists(cpp_path) and os.path.getmtime(cpp_path) > os.path.getmtime(so_path))
        or (os.path.exists(bridge_cpp) and os.path.getmtime(bridge_cpp) > os.path.getmtime(bridge_so))
    )
    if need_build and os.path.exists(build_sh):
        try:
            subprocess.run(["bash", build_sh], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except Exception:
            pass

    if not os.path.exists(so_path) or not os.path.exists(bridge_so):
        return None

    try:
        lib = ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
        lib.launch_adamas_sparse_sublayer.argtypes = (
            [ctypes.c_void_p] * 12 + [ctypes.c_uint32] * 3 + [ctypes.c_float]
        )
        lib.launch_adamas_sparse_sublayer.restype = None
        lib.launch_adamas_sparse_sublayer_ex.argtypes = (
            [ctypes.c_void_p] * 12 + [ctypes.c_uint32] * 6 + [ctypes.c_float]
        )
        lib.launch_adamas_sparse_sublayer_ex.restype = None
        lib.launch_adamas_sparse_sublayer_qk.argtypes = (
            [ctypes.c_void_p] * 13 + [ctypes.c_uint32] * 6 + [ctypes.c_float] * 2
        )
        lib.launch_adamas_sparse_sublayer_qk.restype = None
        lib.launch_adamas_append_kcode.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_uint32]
        lib.launch_adamas_append_kcode.restype = None
        lib.launch_adamas_append_kcode_ex.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_uint32] * 2
        lib.launch_adamas_append_kcode_ex.restype = None

        bridge = ctypes.CDLL(bridge_so)
        bridge.pta_launch_adamas_sparse_sublayer.argtypes = (
            [ctypes.c_int32] + [ctypes.c_void_p] * 11 + [ctypes.c_uint32] * 3 + [ctypes.c_float]
        )
        bridge.pta_launch_adamas_sparse_sublayer.restype = None
        bridge.pta_launch_adamas_sparse_sublayer_ex.argtypes = (
            [ctypes.c_int32] + [ctypes.c_void_p] * 11 + [ctypes.c_uint32] * 6 + [ctypes.c_float]
        )
        bridge.pta_launch_adamas_sparse_sublayer_ex.restype = None
        bridge.pta_launch_adamas_sparse_sublayer_qk.argtypes = (
            [ctypes.c_int32] + [ctypes.c_void_p] * 12 + [ctypes.c_uint32] * 6 + [ctypes.c_float] * 2
        )
        bridge.pta_launch_adamas_sparse_sublayer_qk.restype = None
        bridge.pta_launch_adamas_append_kcode.argtypes = (
            [ctypes.c_int32] + [ctypes.c_void_p] * 4 + [ctypes.c_uint32]
        )
        bridge.pta_launch_adamas_append_kcode.restype = None
        bridge.pta_launch_adamas_append_kcode_ex.argtypes = (
            [ctypes.c_int32] + [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 2
        )
        bridge.pta_launch_adamas_append_kcode_ex.restype = None

        _ASCENDC_LIB = lib
        _PTA_BRIDGE_LIB = bridge
    except Exception:
        _ASCENDC_LIB = None
        _PTA_BRIDGE_LIB = None
    return _ASCENDC_LIB


def _get_ascendc_static_tables(device: torch.device) -> torch.Tensor:
    tbl = _ASCENDC_STATIC_TABLES.get(device)
    if tbl is not None:
        return tbl
    xs = torch.arange(256, dtype=torch.int32)
    base_lut0 = torch.zeros((4, 4, 256), dtype=torch.int32)
    for s in range(4):
        cs = (xs >> (2 * s)) & 3
        for q in range(4):
            base_lut0[s, q] = (q - cs).abs()

    idx640 = torch.arange(640, dtype=torch.int32)
    d_in_head = idx640 % 128
    fwht_perm = torch.stack([((idx640 ^ (1 << st)) * 4) for st in range(7)], dim=0).reshape(-1)
    fwht_sign = (
        torch.stack(
            [torch.where((d_in_head & (1 << st)) == 0, 1.0, -1.0).to(torch.float32) for st in range(7)],
            dim=0,
        )
        .reshape(-1)
        .view(torch.int32)
    )
    iota_256 = torch.arange(256, dtype=torch.int32)
    gmpat_i16 = torch.tensor(
        [0x1111] * 64 + [0x2222] * 64 + [0x4444] * 64 + [-0x7778] * 64, dtype=torch.int16
    ).view(torch.int32)

    tbl = (
        torch.cat([base_lut0.reshape(-1), fwht_perm, fwht_sign, iota_256, gmpat_i16], dim=0)
        .to(device=device)
        .contiguous()
    )
    _ASCENDC_STATIC_TABLES[device] = tbl
    return tbl


# ---------------------------------------------------------------------------
# Fused RMSNorm, Add+RMSNorm & RoPE on Ascend NPU
# ---------------------------------------------------------------------------

def rms_norm_forward_npu(
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    out, _ = torch_npu.npu_rms_norm(input, weight, epsilon=epsilon)
    return out


def add_rms_norm_forward_npu(
    residual: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    out, _, res_out = torch_npu.npu_add_rms_norm(residual, x, weight, epsilon)
    return out, res_out


_ROPE_CACHE = {}


def _get_rope_cos_sin(
    max_pos: int,
    head_dim: int,
    rope_scale: float,
    rope_theta: float,
    dtype: torch.dtype,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (head_dim, float(rope_scale), float(rope_theta), dtype, device)
    entry = _ROPE_CACHE.get(key)
    if entry is None or entry[0].shape[0] < max_pos:
        alloc_len = max(max_pos, 4096)
        if entry is not None:
            alloc_len = max(alloc_len, entry[0].shape[0] * 2)
        inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
        )
        t = torch.arange(alloc_len, device=device, dtype=torch.float32) / rope_scale
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype).contiguous()
        sin = emb.sin().to(dtype).contiguous()
        entry = (cos, sin)
        _ROPE_CACHE[key] = entry
    return entry


def apply_rope_in_place_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    past_kv_len: int,
    rope_scale: Optional[float] = None,
    rope_theta: Optional[float] = None,
):
    """Apply Llama RoPE in-place on NHD tensors q:[N, Hq, D], k:[N, Hkv, D]."""
    if rope_scale is None:
        rope_scale = 1.0
    if rope_theta is None:
        rope_theta = 1e4
    seq_len, hq, head_dim = q.shape
    cos_all, sin_all = _get_rope_cos_sin(
        past_kv_len + seq_len, head_dim, rope_scale, rope_theta, q.dtype, q.device
    )
    cos = cos_all[past_kv_len : past_kv_len + seq_len].view(1, seq_len, 1, head_dim)
    sin = sin_all[past_kv_len : past_kv_len + seq_len].view(1, seq_len, 1, head_dim)
    if seq_len == 1:
        qk = torch.cat([q, k], dim=1)
        qkr = torch_npu.npu_rotary_mul(qk.unsqueeze(0), cos, sin).squeeze(0)
        q.copy_(qkr[:, :hq, :])
        k.copy_(qkr[:, hq:, :])
    else:
        q_rot = torch_npu.npu_rotary_mul(q.unsqueeze(0), cos, sin).squeeze(0)
        k_rot = torch_npu.npu_rotary_mul(k.unsqueeze(0), cos, sin).squeeze(0)
        q.copy_(q_rot)
        k.copy_(k_rot)


# ---------------------------------------------------------------------------
# Exact 2-bit Thermometer / Packed Code Helpers
# ---------------------------------------------------------------------------

_THRESH_CACHE = {}
_SIGN_SCALAR_CACHE = {}


def _get_thresholds(values, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (values, dtype, device)
    t = _THRESH_CACHE.get(key)
    if t is None:
        t = torch.tensor(values, dtype=dtype, device=device)
        _THRESH_CACHE[key] = t
    return t


def _get_sign_scalars(dtype: torch.dtype, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (dtype, device)
    pair = _SIGN_SCALAR_CACHE.get(key)
    if pair is None:
        pair = (
            torch.tensor(1, dtype=dtype, device=device),
            torch.tensor(-1, dtype=dtype, device=device),
        )
        _SIGN_SCALAR_CACHE[key] = pair
    return pair


def encode_thermometer(
    h: torch.Tensor,
    thresholds: tuple,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Map Hadamard-transformed tensor [..., D] directly to {-1, +1} thermometer [..., 3*D]."""
    th = _get_thresholds(thresholds, h.dtype, h.device)
    pos_one, neg_one = _get_sign_scalars(out_dtype, h.device)
    bits = torch.where(h.unsqueeze(-1) > th, pos_one, neg_one)
    return bits.reshape(*h.shape[:-1], h.shape[-1] * 3)


_PACK_2BIT_WEIGHT_CACHE = {}


def _get_pack_2bit_weights(device: torch.device) -> torch.Tensor:
    w = _PACK_2BIT_WEIGHT_CACHE.get(device)
    if w is None:
        w = torch.tensor([1.0, 4.0, 16.0, 64.0], dtype=torch.float16, device=device)
        _PACK_2BIT_WEIGHT_CACHE[device] = w
    return w


def _pack_2bit_keys_npu(h_k_nhd_t: torch.Tensor, thresholds: Tuple[float, float, float]) -> torch.Tensor:
    """Quantize [H_kv, L, D] Hadamard keys and pack 4 dims per uint8 -> [H_kv, L, D // 4] uint8 via Cube GEMM."""
    th = _get_thresholds(thresholds, h_k_nhd_t.dtype, h_k_nhd_t.device)
    ck_fp16 = (h_k_nhd_t.unsqueeze(-1) > th).to(torch.float16).sum(dim=-1)
    nh, seq_l, dim = ck_fp16.shape
    w4 = _get_pack_2bit_weights(h_k_nhd_t.device)
    return torch.matmul(ck_fp16.view(nh, seq_l, dim // 4, 4), w4).round().to(torch.uint8)


# ---------------------------------------------------------------------------
# In-Place Zero-Extra-HBM Linear Weight Packing for NPU Decode
# ---------------------------------------------------------------------------

def pack_model_weights_npu(llama_model) -> None:
    """Pack QKV and Gate+Up Linear weights into contiguous buffers with 0 net extra HBM."""
    if getattr(llama_model, "_npu_weights_packed", False):
        return
    for layer in llama_model.layers:
        attn = layer.self_attn
        if (
            getattr(attn.config, "pretraining_tp", 1) <= 1
            and attn.q_proj.bias is None
            and attn.k_proj.bias is None
            and attn.v_proj.bias is None
        ):
            qw = attn.q_proj.weight.data
            kw = attn.k_proj.weight.data
            vw = attn.v_proj.weight.data
            q_dim, kv_dim = qw.shape[0], kw.shape[0]
            qkv_w = torch.cat([qw, kw, vw], dim=0).contiguous()
            attn.q_proj.weight.data = qkv_w[:q_dim]
            attn.k_proj.weight.data = qkv_w[q_dim : q_dim + kv_dim]
            attn.v_proj.weight.data = qkv_w[q_dim + kv_dim :]
            attn._qkv_weight = qkv_w
            attn._qkv_weight_t = qkv_w.t()
        else:
            attn._qkv_weight = None
            attn._qkv_weight_t = None

        if getattr(attn, "q_norm", None) is not None and getattr(attn, "k_norm", None) is not None:
            attn._qk_norm_weight = torch.cat(
                [attn.q_norm.weight.data, attn.k_norm.weight.data], dim=0
            ).contiguous()
            attn._qk_norm_eps = float(attn.q_norm.variance_epsilon)
        else:
            attn._qk_norm_weight = None
            attn._qk_norm_eps = 1e-6

        mlp = layer.mlp
        if (
            getattr(mlp, "pretraining_tp", 1) <= 1
            and getattr(llama_model.config, "hidden_act", "silu") == "silu"
            and mlp.gate_proj.bias is None
            and mlp.up_proj.bias is None
        ):
            gw = mlp.gate_proj.weight.data
            uw = mlp.up_proj.weight.data
            inter = gw.shape[0]
            gu_w = torch.cat([gw, uw], dim=0).contiguous()
            mlp.gate_proj.weight.data = gu_w[:inter]
            mlp.up_proj.weight.data = gu_w[inter:]
            mlp._gate_up_weight = gu_w
        else:
            mlp._gate_up_weight = None

    llama_model._npu_weights_packed = True
    empty_cache()


# ---------------------------------------------------------------------------
# NPU KV Cache, Tile-Transposed 2-Bit Code Cache & NPUGraph Controller
# ---------------------------------------------------------------------------

class _VirtualIndexLen:
    """Zero-allocation replacement for `len(tracker.indicies)` at 128K."""

    def __init__(self):
        self._len = 0

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int) -> int:
        if idx < 0:
            idx += self._len
        return idx


class _NpuSeqTracker:
    def __init__(self, page_size: int):
        self.page_size = page_size
        self.seqlen = 0
        self.indicies = _VirtualIndexLen()
        self.last_page_offset = 0

    @property
    def last_page_len(self) -> int:
        return self.last_page_offset

    def append_seq(self, seq_len: int) -> int:
        prev_pages = len(self.indicies)
        self.seqlen += seq_len
        new_pages = (self.seqlen + self.page_size - 1) // self.page_size
        self.indicies._len = new_pages
        rem = self.seqlen % self.page_size
        self.last_page_offset = self.page_size if rem == 0 else rem
        return new_pages - prev_pages

    def release(self):
        self.seqlen = 0
        self.indicies._len = 0
        self.last_page_offset = 0


class NpuInferenceController:
    """Ascend 910B2 InferenceController with packed BNSD KV cache, compact 2-bit
    tile-transposed key code cache (32 B/key = 1.01 GB across 30 layers at 128K),
    custom AscendC fused sparse attention kernels, and static-shape `NPUGraph` capture."""

    THRESHOLDS_Q = (-1.35, 0.0, 1.35)
    THRESHOLDS_K = (-2.26, 0.0, 2.26)
    TILE_N = 256
    ASCENDC_MAX_SEQ = 139776  # 91 tiles/sub * 6 subs * 256 tokens/tile in 175 KB UB

    def __init__(
        self,
        num_layers: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        page_budget: int,
        max_seq_len: int,
        dtype: torch.dtype,
        device: torch.device,
        skip_layers: int = 2,
    ):
        self.is_npu = True
        self.num_layers = num_layers
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.num_key_value_groups = num_qo_heads // num_kv_heads
        self.head_dim = head_dim
        self.num_planes = head_dim // 4
        self.page_size = page_size
        self.max_seq_len = max_seq_len
        self.alloc_seq_len = ((max_seq_len + self.TILE_N - 1) // self.TILE_N) * self.TILE_N
        self.max_tiles = self.alloc_seq_len // self.TILE_N
        self.dtype = dtype
        self.device = torch.device(device)
        self.skip_layers = skip_layers

        self._page_budget = page_budget
        self.inference_page_budget = None

        self.kv_cache = _NpuSeqTracker(page_size)
        self.hadamard_cache = _NpuSeqTracker(page_size)

        # Packed BNSD KV cache: [num_layers, 1, 2 * num_kv_heads, alloc_seq_len, head_dim]
        self.kv_buf = torch.zeros(
            (num_layers, 1, 2 * num_kv_heads, self.alloc_seq_len, head_dim),
            dtype=dtype,
            device=self.device,
        )

        # Compact 2-bit tile-transposed cache: [H_kv, max_tiles, D//4, 256] uint8 (only 32 B/key!)
        max_pages = (max_seq_len + page_size - 1) // page_size
        self.has_therm_cache = page_budget < max_pages
        self.kcode_cache: List[Optional[torch.Tensor]] = [None] * num_layers
        if self.has_therm_cache:
            for l in range(skip_layers, num_layers):
                self.kcode_cache[l] = torch.zeros(
                    (num_kv_heads, self.max_tiles, self.num_planes, self.TILE_N),
                    dtype=torch.uint8,
                    device=self.device,
                )
        # Alias `therm_k_cache` so `Adamas.py` prefill skip check (`therm_k_cache[layer_idx] is None`) works directly
        self.therm_k_cache = self.kcode_cache

        # Shared causal mask for CANN npu_prompt_flash_attention (sparse_mode=2 uses 2048x2048)
        self._causal_mask_2k = torch.triu(
            torch.ones((2048, 2048), dtype=torch.bool, device=self.device), diagonal=1
        )

        self._hadamard_mat = faster_hadamard_transform._get_normalized_hadamard(
            head_dim, dtype, self.device
        )
        self._th_q_only = _get_thresholds(self.THRESHOLDS_Q, dtype, self.device)
        self._th_k_only = _get_thresholds(self.THRESHOLDS_K, dtype, self.device)

        # AscendC fast-path workspace & static lookup tables
        self._ascendc_lib = _get_ascendc_lib() if self.has_therm_cache else None
        self._pta_bridge = _PTA_BRIDGE_LIB if self.has_therm_cache else None
        self._ascendc_supported = (
            self._ascendc_lib is not None
            and self._pta_bridge is not None
            and dtype in (torch.float16, torch.bfloat16)
            and num_qo_heads == 32
            and num_kv_heads == 8
            and head_dim == 128
            and page_size == 1
            and self.alloc_seq_len <= self.ASCENDC_MAX_SEQ
        )
        if self._ascendc_supported:
            self._ascendc_tables = _get_ascendc_static_tables(self.device)
            self._qkv_buf = torch.empty(
                (1, 1, (num_qo_heads + 2 * num_kv_heads) * head_dim), dtype=dtype, device=self.device
            )
            self._q_rot_buf = torch.empty((num_qo_heads, head_dim), dtype=dtype, device=self.device)
            self._k_rot_buf = torch.empty((num_kv_heads, head_dim), dtype=dtype, device=self.device)
            self._cand_d_buf = torch.empty((48, 4096), dtype=torch.float16, device=self.device)
            self._cand_i_buf = torch.empty((48, 4096), dtype=torch.int32, device=self.device)
            self._attn_out_buf = torch.empty((num_qo_heads, head_dim), dtype=dtype, device=self.device)
        else:
            self._ascendc_tables = None
            self._qkv_buf = None
            self._q_rot_buf = None
            self._k_rot_buf = None
            self._cand_d_buf = None
            self._cand_i_buf = None
            self._attn_out_buf = None

        # Fallback index gather buffers (used if budget > 256 or non-32/8/128 architecture)
        base_off = torch.arange(num_kv_heads, device=self.device, dtype=torch.long) * self.alloc_seq_len
        self._head_offsets_kv_2d = torch.stack(
            [base_off, base_off + num_kv_heads * self.alloc_seq_len], dim=0
        ).contiguous()
        self._head_offsets_kv = self._head_offsets_kv_2d.unsqueeze(-1).contiguous()
        init_budget = max(page_budget, 2)
        self._sel_kv_buf = torch.empty((2, num_kv_heads, init_budget), dtype=torch.long, device=self.device)

        # Static position & validity masks for NPUGraph decode (32B-aligned buffer for MTE2 DataCopy)
        self._static_pos_buf = torch.zeros((4,), dtype=torch.long, device=self.device)
        self.static_pos = self._static_pos_buf[:1]
        self.full_atten_mask = torch.ones((1, 1, 1, self.alloc_seq_len), dtype=torch.int8, device=self.device)
        self.full_atten_mask_2d = self.full_atten_mask.view(1, self.alloc_seq_len)
        self._zero_i8_1x1 = torch.zeros((1, 1), dtype=torch.int8, device=self.device)

        # NPUGraph state
        self._graph_state_dirty = True
        self._decode_use_sparse = False
        self._decode_graph = None
        self._decode_graph_key = None
        self._graph_stream = torch.npu.Stream(device=self.device)
        self._static_hidden_in = None
        self._static_hidden_out = None

        self.kv_indices_without_last = None
        self.topk_dindices_buffer = None

    @property
    def k_cache(self) -> torch.Tensor:
        return self.kv_buf[:, 0, : self.num_kv_heads]

    @property
    def v_cache(self) -> torch.Tensor:
        return self.kv_buf[:, 0, self.num_kv_heads :]

    def _ensure_sel_kv_buf(self, budget: int) -> torch.Tensor:
        if self._sel_kv_buf.shape[2] != budget:
            self._sel_kv_buf = torch.empty(
                (2, self.num_kv_heads, budget), dtype=torch.long, device=self.device
            )
        return self._sel_kv_buf

    def set_page_budget(self, page_budget: int):
        self._page_budget = page_budget

    def prepare_hadamard(self, seq_len: int):
        appended_new_pages = self.kv_cache.append_seq(seq_len)
        _ = self.hadamard_cache.append_seq(appended_new_pages)

    def begin_forward(self, seq_len: int, updateTensor: bool = True):
        if seq_len <= 1:
            cur_page_nums = len(self.kv_cache.indicies)
            assert cur_page_nums > 1
            self.inference_page_budget = min(self._page_budget, cur_page_nums)

    def end_forward(self):
        pass

    def need_estimate(self) -> bool:
        if self.inference_page_budget is None:
            return False
        cur_page_nums = len(self.kv_cache.indicies)
        return cur_page_nums > self.inference_page_budget

    def clean_states(self):
        self.kv_cache.release()
        self.hadamard_cache.release()
        self._graph_state_dirty = True

    def sync_decode_state(self, pos: int, sparse_budget: int, use_sparse: bool):
        """Synchronize static device position & masks when entering decode from prefill."""
        self._decode_use_sparse = use_sparse
        if use_sparse and not (self._ascendc_supported and 2 <= sparse_budget <= 4096):
            self._ensure_sel_kv_buf(sparse_budget)

        self.full_atten_mask.fill_(1)
        if pos > 0:
            self.full_atten_mask[..., :pos].zero_()

        self.static_pos.fill_(pos)
        self._graph_state_dirty = False


# ---------------------------------------------------------------------------
# Standalone Layer-Level Adamas NPU Operations (Prefill & Fallback Paths)
# ---------------------------------------------------------------------------

def _write_kcode_range_npu(
    h_k: torch.Tensor,
    kcode: torch.Tensor,
    start: int,
    end: int,
    thresholds: Tuple[float, float, float],
):
    """Write NHD `h_k` [end - start, H_kv, D] into tile-transposed `kcode` [H_kv, max_tiles, D//4, 256]."""
    tile_n = 256
    tile_s = start // tile_n
    tile_e = (end + tile_n - 1) // tile_n
    t = tile_s
    while t < tile_e:
        t_start_tok = t * tile_n
        # Bulk fast-path for full 256-token tiles (up to 64 tiles = 16,384 tokens per batch)
        if t_start_tok >= start and (t + 1) * tile_n <= end:
            t_end_full = min(end // tile_n, t + 64)
            n_tiles = t_end_full - t
            rel_s = t_start_tok - start
            rel_e = t_end_full * tile_n - start
            h_sub = h_k[rel_s:rel_e].transpose(0, 1).contiguous()
            packed = _pack_2bit_keys_npu(h_sub, thresholds)  # [H_kv, n_tiles * 256, D//4]
            pt = packed.view(h_sub.shape[0], n_tiles, tile_n, -1).transpose(2, 3).contiguous()
            for h_idx in range(h_sub.shape[0]):
                kcode[h_idx, t:t_end_full].copy_(pt[h_idx])
            t = t_end_full
        else:
            ov_s = max(start, t_start_tok)
            ov_e = min(end, t_start_tok + tile_n)
            lane_s = ov_s - t_start_tok
            lane_e = ov_e - t_start_tok
            h_sub = h_k[ov_s - start : ov_e - start].transpose(0, 1).contiguous()
            pt = _pack_2bit_keys_npu(h_sub, thresholds).transpose(1, 2).contiguous()
            for h_idx in range(h_sub.shape[0]):
                kcode[h_idx, t, :, lane_s:lane_e].copy_(pt[h_idx])
            t += 1


def append_kvh_npu(
    k: torch.Tensor,
    v: torch.Tensor,
    h_k: Optional[torch.Tensor],
    iController: NpuInferenceController,
    layer_idx: int,
    h_q: Optional[torch.Tensor] = None,
):
    seq_len = k.shape[0]
    end = iController.kv_cache.seqlen
    start = end - seq_len

    nh = iController.num_kv_heads
    iController.kv_buf[layer_idx, 0, :nh, start:end, :].copy_(k.transpose(0, 1))
    iController.kv_buf[layer_idx, 0, nh:, start:end, :].copy_(v.transpose(0, 1))
    iController._graph_state_dirty = True

    kcode = iController.kcode_cache[layer_idx]
    if kcode is not None and h_k is not None:
        _write_kcode_range_npu(h_k, kcode, start, end, iController.THRESHOLDS_K)

    if seq_len == 1 and h_q is not None:
        return h_q[0]
    return None


def append_kvh_decode_fused_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    iController: NpuInferenceController,
    layer_idx: int,
):
    pos = iController.kv_cache.seqlen - 1
    nh = iController.num_kv_heads
    iController.kv_buf[layer_idx, 0, :nh, pos, :].copy_(k[0])
    iController.kv_buf[layer_idx, 0, nh:, pos, :].copy_(v[0])
    iController._graph_state_dirty = True

    kcode = iController.kcode_cache[layer_idx]
    if kcode is not None:
        if iController.need_estimate():
            qk = torch.cat([q[0], k[0]], dim=0)
            hqk = torch.matmul(qk, iController._hadamard_mat)
            h_q = hqk[: iController.num_qo_heads]
            h_k = hqk[iController.num_qo_heads :]
        else:
            h_q = None
            h_k = torch.matmul(k[0], iController._hadamard_mat)

        packed = _pack_2bit_keys_npu(h_k.unsqueeze(1), iController.THRESHOLDS_K)  # [H_kv, 1, D//4]
        kcode[:, pos >> 8, :, pos & 255].copy_(packed.squeeze(1))
        return h_q
    return None


def prefill_forward_npu(
    q: torch.Tensor,
    iController: NpuInferenceController,
    layer_idx: int,
) -> torch.Tensor:
    end = iController.kv_cache.seqlen
    nh = iController.num_kv_heads
    q_bnsd = q.transpose(0, 1).unsqueeze(0).contiguous()
    k_bnsd = iController.kv_buf[layer_idx, 0, :nh, :end, :].unsqueeze(0).contiguous()
    v_bnsd = iController.kv_buf[layer_idx, 0, nh:, :end, :].unsqueeze(0).contiguous()
    out = torch_npu.npu_prompt_flash_attention(
        q_bnsd,
        k_bnsd,
        v_bnsd,
        num_heads=iController.num_qo_heads,
        num_key_value_heads=iController.num_kv_heads,
        scale_value=1.0 / math.sqrt(iController.head_dim),
        input_layout="BNSD",
        atten_mask=iController._causal_mask_2k,
        sparse_mode=2,
    )
    return out.squeeze(0).transpose(0, 1).contiguous()


def _estimate_topk_pytorch_fallback(
    q_code: torch.Tensor,
    iController: NpuInferenceController,
    layer_idx: int,
    hist_len: int,
    budget_hist: int,
) -> torch.Tensor:
    """Exact 2-bit Manhattan distance fallback for arbitrary head counts / budgets > 256."""
    kcode = iController.kcode_cache[layer_idx]
    nh = iController.num_kv_heads
    dim = iController.head_dim
    n_tiles = (hist_len + 255) // 256
    # Unpack [H_kv, n_tiles, D//4, 256] -> [H_kv, n_tiles * 256, D]
    kc_seq = kcode[:, :n_tiles, :, :].transpose(2, 3).contiguous().view(nh, n_tiles * 256, dim // 4)
    kc_valid = kc_seq[:, :hist_len, :]

    d_chunks = []
    q_i16 = q_code.to(torch.int16).unsqueeze(2)  # [H_kv, G, 1, D]
    for s in range(0, hist_len, 8192):
        e = min(s + 8192, hist_len)
        p = kc_valid[:, s:e, :]
        ku = torch.stack([p & 3, (p >> 2) & 3, (p >> 4) & 3, (p >> 6) & 3], dim=-1).view(nh, 1, e - s, dim)
        dist = (q_i16 - ku.to(torch.int16)).abs().sum(dim=-1, dtype=torch.float32).min(dim=1).values
        d_chunks.append(dist)
    all_dist = torch.cat(d_chunks, dim=-1)
    _, sorted_idx = torch.sort(all_dist, dim=-1, stable=True)
    return sorted_idx[:, :budget_hist]


def decode_estimate_topk_npu(
    q_repr: torch.Tensor,
    iController: NpuInferenceController,
    layer_idx: int,
):
    hist_len = iController.kv_cache.seqlen - 1
    budget_hist = iController.inference_page_budget - 1
    nh = iController.num_kv_heads
    groups = iController.num_key_value_groups
    dim = iController.head_dim

    if q_repr.ndim == 2 and q_repr.shape[-1] == dim:
        q_code = (
            (q_repr.unsqueeze(-1) > iController._th_q_only)
            .to(torch.int16)
            .sum(dim=-1)
            .view(nh, groups, dim)
        )
    else:
        # Legacy thermometer [H_kv, G, 3*D] in {-1, +1}
        q_code = (q_repr.view(nh, groups, dim, 3) > 0).to(torch.int16).sum(dim=-1)

    iController.topk_dindices_buffer = _estimate_topk_pytorch_fallback(
        q_code, iController, layer_idx, hist_len, budget_hist
    )


def decode_sparse_attn_npu(
    q: torch.Tensor,
    iController: NpuInferenceController,
    layer_idx: int,
    topk_indices: Optional[torch.Tensor],
) -> torch.Tensor:
    seq_len = iController.kv_cache.seqlen
    num_qo = iController.num_qo_heads
    num_kv = iController.num_kv_heads
    head_dim = iController.head_dim
    q_bnsd = q.view(1, num_qo, 1, head_dim)
    scale = 1.0 / math.sqrt(head_dim)

    if not iController.need_estimate():
        iController.full_atten_mask.fill_(1)
        iController.full_atten_mask[..., :seq_len].zero_()
        k_full = iController.kv_buf[layer_idx, :, :num_kv, :, :]
        v_full = iController.kv_buf[layer_idx, :, num_kv:, :, :]
        out = torch_npu.npu_incre_flash_attention(
            q_bnsd,
            k_full,
            v_full,
            atten_mask=iController.full_atten_mask,
            num_heads=num_qo,
            num_key_value_heads=num_kv,
            scale_value=scale,
            input_layout="BNSD",
        )
    else:
        budget = topk_indices.shape[1] + 1
        sel_kv = iController._ensure_sel_kv_buf(budget)
        torch.add(topk_indices.long().unsqueeze(0), iController._head_offsets_kv, out=sel_kv[:, :, : budget - 1])
        sel_kv[:, :, budget - 1] = (seq_len - 1) + iController._head_offsets_kv_2d
        kvs = torch.index_select(
            iController.kv_buf[layer_idx].view(-1, head_dim), 0, sel_kv.view(-1)
        ).view(2, 1, num_kv, budget, head_dim)
        out = torch_npu.npu_incre_flash_attention(
            q_bnsd,
            kvs[0],
            kvs[1],
            num_heads=num_qo,
            num_key_value_heads=num_kv,
            scale_value=scale,
            input_layout="BNSD",
        )
    return out.view(1, num_qo, head_dim)


# ---------------------------------------------------------------------------
# Full Model Prefill & Static Decode Body (Llama-3.1 32L & Qwen3 36L)
# ---------------------------------------------------------------------------

def _get_layer_rope_params(attn_module) -> Tuple[float, float]:
    rope_scale = float(getattr(attn_module, "rope_scale", 1.0))
    if hasattr(attn_module, "rope_theta"):
        rope_theta = float(attn_module.rope_theta)
    else:
        cfg = getattr(attn_module, "config", None)
        rope_theta = float(getattr(cfg, "rope_theta", 10000.0))
    return rope_scale, rope_theta


def forward_model_prefill_npu(
    base_model,
    inputs_embeds: torch.Tensor,
) -> torch.Tensor:
    """Chunked low-HBM full-model prefill on Ascend 910B2 (supports Llama & Qwen3 up to 128K)."""
    ctl: NpuInferenceController = base_model.iController
    pack_model_weights_npu(base_model)

    bsz, q_len, _ = inputs_embeds.shape
    assert bsz == 1, "Adamas NPU prefill currently expects batch_size == 1"

    ctl.prepare_hadamard(q_len)
    end = ctl.kv_cache.seqlen
    past_len = end - q_len
    if q_len == 1 and past_len > 0:
        return forward_llama_decode_npu(base_model, inputs_embeds)

    ctl.set_page_budget(base_model._Adamas_max_page_limit)
    if q_len > 1:
        ctl.begin_forward(q_len)
    num_layers = len(base_model.layers)
    num_qo = ctl.num_qo_heads
    num_kv = ctl.num_kv_heads
    head_dim = ctl.head_dim
    qo_dim = num_qo * head_dim
    kv_dim = num_kv * head_dim
    scale = 1.0 / math.sqrt(head_dim)

    first_attn = base_model.layers[0].self_attn
    rope_scale, rope_theta = _get_layer_rope_params(first_attn)
    cos_all, sin_all = _get_rope_cos_sin(
        end, head_dim, rope_scale, rope_theta, ctl.dtype, ctl.device
    )

    residual = inputs_embeds
    h = rms_norm_forward_npu(
        inputs_embeds,
        base_model.layers[0].input_layernorm.weight,
        base_model.layers[0].input_layernorm.variance_epsilon,
    )

    qkv_chunk = 16384
    mlp_chunk = 8192

    for idx, layer in enumerate(base_model.layers):
        if idx == base_model._Adamas_skip_layer:
            ctl.end_forward()
            ctl.set_page_budget(base_model._Adamas_page_budget)
            if q_len > 1:
                ctl.begin_forward(q_len, updateTensor=False)

        attn = layer.self_attn
        qkv_w = getattr(attn, "_qkv_weight", None)
        has_qkn = getattr(attn, "q_norm", None) is not None and getattr(attn, "k_norm", None) is not None
        kcode_layer = ctl.kcode_cache[idx]

        q_bnsd = torch.empty((1, num_qo, q_len, head_dim), dtype=ctl.dtype, device=ctl.device)
        for cs in range(0, q_len, qkv_chunk):
            ce = min(cs + qkv_chunk, q_len)
            clen = ce - cs
            hc = h[:, cs:ce, :]
            if qkv_w is not None:
                qkvc = F.linear(hc, qkv_w)
                qc = qkvc[:, :, :qo_dim].view(1, clen, num_qo, head_dim)
                kc = qkvc[:, :, qo_dim : qo_dim + kv_dim].view(1, clen, num_kv, head_dim)
                vc = qkvc[:, :, qo_dim + kv_dim :].view(1, clen, num_kv, head_dim)
            else:
                qc = attn.q_proj(hc).view(1, clen, num_qo, head_dim)
                kc = attn.k_proj(hc).view(1, clen, num_kv, head_dim)
                vc = attn.v_proj(hc).view(1, clen, num_kv, head_dim)

            if has_qkn:
                qc = rms_norm_forward_npu(qc, attn.q_norm.weight, attn.q_norm.variance_epsilon)
                kc = rms_norm_forward_npu(kc, attn.k_norm.weight, attn.k_norm.variance_epsilon)

            cos_c = cos_all[past_len + cs : past_len + ce].view(1, clen, 1, head_dim)
            sin_c = sin_all[past_len + cs : past_len + ce].view(1, clen, 1, head_dim)
            q_rot_c = torch_npu.npu_rotary_mul(qc, cos_c, sin_c)
            k_rot_c = torch_npu.npu_rotary_mul(kc, cos_c, sin_c)

            q_bnsd[0, :, cs:ce, :].copy_(q_rot_c[0].transpose(0, 1))
            ctl.kv_buf[idx, 0, :num_kv, past_len + cs : past_len + ce, :].copy_(k_rot_c[0].transpose(0, 1))
            ctl.kv_buf[idx, 0, num_kv:, past_len + cs : past_len + ce, :].copy_(vc[0].transpose(0, 1))

            if kcode_layer is not None:
                hk_c = torch.matmul(k_rot_c.squeeze(0), ctl._hadamard_mat)
                _write_kcode_range_npu(hk_c, kcode_layer, past_len + cs, past_len + ce, ctl.THRESHOLDS_K)

        k_bnsd = ctl.kv_buf[idx, 0, :num_kv, :end, :].unsqueeze(0).contiguous()
        v_bnsd = ctl.kv_buf[idx, 0, num_kv:, :end, :].unsqueeze(0).contiguous()
        if q_len > 1:
            attn_bnsd = torch_npu.npu_prompt_flash_attention(
                q_bnsd,
                k_bnsd,
                v_bnsd,
                num_heads=num_qo,
                num_key_value_heads=num_kv,
                scale_value=scale,
                input_layout="BNSD",
                atten_mask=ctl._causal_mask_2k,
                sparse_mode=2,
            )
        else:
            attn_bnsd = F.scaled_dot_product_attention(
                q_bnsd, k_bnsd, v_bnsd, is_causal=False, enable_gqa=True
            )
        del q_bnsd, k_bnsd, v_bnsd
        attn_out = attn_bnsd.transpose(1, 2).contiguous().view(1, q_len, qo_dim)
        del attn_bnsd

        if q_len <= qkv_chunk:
            attn_proj = attn.o_proj(attn_out)
        else:
            attn_proj = torch.empty_like(h)
            for cs in range(0, q_len, qkv_chunk):
                ce = min(cs + qkv_chunk, q_len)
                attn_proj[:, cs:ce, :] = attn.o_proj(attn_out[:, cs:ce, :])
        del attn_out

        h, residual = add_rms_norm_forward_npu(
            residual,
            attn_proj,
            layer.post_attention_layernorm.weight,
            layer.post_attention_layernorm.variance_epsilon,
        )
        del attn_proj

        mlp = layer.mlp
        gu_w = getattr(mlp, "_gate_up_weight", None)
        if gu_w is not None:
            if q_len <= mlp_chunk:
                mlp_out = mlp.down_proj(torch_npu.npu_swiglu(F.linear(h, gu_w), dim=-1))
            else:
                mlp_out = torch.empty_like(h)
                for cs in range(0, q_len, mlp_chunk):
                    ce = min(cs + mlp_chunk, q_len)
                    mlp_out[:, cs:ce, :] = mlp.down_proj(
                        torch_npu.npu_swiglu(F.linear(h[:, cs:ce, :], gu_w), dim=-1)
                    )
        else:
            mlp_out = mlp(h)

        if idx + 1 < num_layers:
            next_norm = base_model.layers[idx + 1].input_layernorm
            h, residual = add_rms_norm_forward_npu(
                residual, mlp_out, next_norm.weight, next_norm.variance_epsilon
            )
        else:
            h, _ = add_rms_norm_forward_npu(
                residual, mlp_out, base_model.norm.weight, base_model.norm.variance_epsilon
            )
        del mlp_out

    ctl._graph_state_dirty = True
    ctl.end_forward()
    return h


def _execute_full_model_decode_body(
    llama_model,
    hidden_in: torch.Tensor,
    ctl: NpuInferenceController,
    use_sparse: bool,
    sparse_budget: int,
) -> torch.Tensor:
    """Static-shape full-model decode forward pass (zero dynamic shapes, NPUGraph-safe)."""
    num_layers = len(llama_model.layers)
    num_qo = ctl.num_qo_heads
    num_kv = ctl.num_kv_heads
    head_dim = ctl.head_dim
    qo_dim = num_qo * head_dim
    kv_dim = num_kv * head_dim
    qk_heads = num_qo + num_kv
    scale = 1.0 / math.sqrt(head_dim)

    # 1. Step prologue: unmask current position in shared full_atten_mask & gather RoPE cos/sin once
    torch_npu.scatter_update_(ctl.full_atten_mask_2d, ctl.static_pos, ctl._zero_i8_1x1, axis=1)

    first_attn = llama_model.layers[0].self_attn
    rope_scale, rope_theta = _get_layer_rope_params(first_attn)
    cos_all, sin_all = _get_rope_cos_sin(
        ctl.alloc_seq_len, head_dim, rope_scale, rope_theta, ctl.dtype, ctl.device
    )
    cos_step = torch.index_select(cos_all, 0, ctl.static_pos).view(1, 1, 1, head_dim)
    sin_step = torch.index_select(sin_all, 0, ctl.static_pos).view(1, 1, 1, head_dim)

    residual = hidden_in
    h = rms_norm_forward_npu(
        hidden_in, llama_model.layers[0].input_layernorm.weight, llama_model.layers[0].input_layernorm.variance_epsilon
    )

    asc_fast = use_sparse and ctl._ascendc_supported and (2 <= sparse_budget <= 4096)
    dev_idx = int(ctl.device.index or 0)
    is_bf16 = 1 if ctl.dtype == torch.bfloat16 else 0

    # 2. 32/36-layer transformer loop
    for idx, layer in enumerate(llama_model.layers):
        attn = layer.self_attn
        qkv_w = getattr(attn, "_qkv_weight", None)
        qkv_w_t = getattr(attn, "_qkv_weight_t", None)
        qkn_w = getattr(attn, "_qk_norm_weight", None)
        qkn_ptr = qkn_w.data_ptr() if qkn_w is not None else 0
        qkn_eps = getattr(attn, "_qk_norm_eps", 1e-6)
        kcode_layer = ctl.kcode_cache[idx]
        layer_sparse = use_sparse and (idx >= llama_model._Adamas_skip_layer) and (kcode_layer is not None)

        if layer_sparse and asc_fast and qkv_w_t is not None:
            torch.matmul(h, qkv_w_t, out=ctl._qkv_buf)
            ctl._pta_bridge.pta_launch_adamas_sparse_sublayer_qk(
                dev_idx,
                ctl._qkv_buf.data_ptr(),
                cos_step.data_ptr(),
                sin_step.data_ptr(),
                ctl._q_rot_buf.data_ptr(),
                ctl.kv_buf[idx].data_ptr(),
                kcode_layer.data_ptr(),
                ctl._ascendc_tables.data_ptr(),
                ctl.static_pos.data_ptr(),
                ctl._cand_d_buf.data_ptr(),
                ctl._cand_i_buf.data_ptr(),
                ctl._attn_out_buf.data_ptr(),
                qkn_ptr,
                ctl.alloc_seq_len,
                ctl.max_tiles,
                sparse_budget,
                0,
                0,
                is_bf16,
                scale,
                qkn_eps,
            )
            attn_out = ctl._attn_out_buf
        else:
            if qkv_w is not None:
                qkv = F.linear(h, qkv_w)
                qk_in = qkv[:, :, : qo_dim + kv_dim].view(1, 1, qk_heads, head_dim)
                v_new = qkv[:, :, qo_dim + kv_dim :].view(num_kv, head_dim)
            else:
                q_proj = attn.q_proj(h).view(1, 1, num_qo, head_dim)
                k_proj = attn.k_proj(h).view(1, 1, num_kv, head_dim)
                v_new = attn.v_proj(h).view(num_kv, head_dim)
                qk_in = torch.cat([q_proj, k_proj], dim=2)

            if getattr(attn, "q_norm", None) is not None and getattr(attn, "k_norm", None) is not None:
                q_part = rms_norm_forward_npu(
                    qk_in[:, :, :num_qo, :], attn.q_norm.weight, attn.q_norm.variance_epsilon
                )
                k_part = rms_norm_forward_npu(
                    qk_in[:, :, num_qo:, :], attn.k_norm.weight, attn.k_norm.variance_epsilon
                )
                qk_in = torch.cat([q_part, k_part], dim=2)

            qk_rot = torch_npu.npu_rotary_mul(qk_in, cos_step, sin_step).view(qk_heads, head_dim)
            q_rot = qk_rot[:num_qo]
            k_rot = qk_rot[num_qo:]

            kv_upd = torch.cat([k_rot, v_new], dim=0).view(1, 2 * num_kv, 1, head_dim)
            torch_npu.scatter_update_(ctl.kv_buf[idx], ctl.static_pos, kv_upd, axis=2)

            if kcode_layer is not None:
                if ctl._ascendc_supported:
                    ctl._k_rot_buf.copy_(k_rot)
                    ctl._pta_bridge.pta_launch_adamas_append_kcode_ex(
                        dev_idx,
                        ctl._k_rot_buf.data_ptr(),
                        kcode_layer.data_ptr(),
                        ctl._ascendc_tables.data_ptr(),
                        ctl.static_pos.data_ptr(),
                        ctl.max_tiles,
                        is_bf16,
                    )
                else:
                    cur_pos_int = int(ctl.static_pos.item())
                    h_k = torch.matmul(k_rot, ctl._hadamard_mat)
                    pk = _pack_2bit_keys_npu(h_k.unsqueeze(1), ctl.THRESHOLDS_K)
                    kcode_layer[:, cur_pos_int >> 8, :, cur_pos_int & 255].copy_(pk.squeeze(1))

            if layer_sparse:
                cur_pos_int = int(ctl.static_pos.item())
                h_q = torch.matmul(q_rot, ctl._hadamard_mat)
                q_code = (
                    (h_q.unsqueeze(-1) > ctl._th_q_only)
                    .to(torch.int16)
                    .sum(dim=-1)
                    .view(num_kv, ctl.num_key_value_groups, head_dim)
                )
                topk_idx = _estimate_topk_pytorch_fallback(
                    q_code, ctl, idx, cur_pos_int, sparse_budget - 1
                )
                ctl.topk_dindices_buffer = topk_idx
                sel_kv = ctl._ensure_sel_kv_buf(sparse_budget)
                torch.add(topk_idx.long().unsqueeze(0), ctl._head_offsets_kv, out=sel_kv[:, :, : sparse_budget - 1])
                torch.add(ctl.static_pos, ctl._head_offsets_kv_2d, out=sel_kv[:, :, sparse_budget - 1])
                kvs = torch.index_select(ctl.kv_buf[idx].view(-1, head_dim), 0, sel_kv.view(-1)).view(
                    2, 1, num_kv, sparse_budget, head_dim
                )
                attn_out = torch_npu.npu_incre_flash_attention(
                    q_rot.view(1, num_qo, 1, head_dim),
                    kvs[0],
                    kvs[1],
                    num_heads=num_qo,
                    num_key_value_heads=num_kv,
                    scale_value=scale,
                    input_layout="BNSD",
                )
            else:
                attn_out = torch_npu.npu_incre_flash_attention(
                    q_rot.view(1, num_qo, 1, head_dim),
                    ctl.kv_buf[idx, :, :num_kv, :, :],
                    ctl.kv_buf[idx, :, num_kv:, :, :],
                    atten_mask=ctl.full_atten_mask,
                    num_heads=num_qo,
                    num_key_value_heads=num_kv,
                    scale_value=scale,
                    input_layout="BNSD",
                )

        attn_proj = attn.o_proj(attn_out.view(1, 1, qo_dim))

        # Fused residual + post_attention_layernorm
        h, residual = add_rms_norm_forward_npu(
            residual, attn_proj, layer.post_attention_layernorm.weight, layer.post_attention_layernorm.variance_epsilon
        )

        # Fused Gate+Up + SwiGLU MLP
        mlp = layer.mlp
        gu_w = getattr(mlp, "_gate_up_weight", None)
        if gu_w is not None:
            mlp_out = mlp.down_proj(torch_npu.npu_swiglu(F.linear(h, gu_w), dim=-1))
        else:
            mlp_out = mlp(h)

        # Fused residual + next layer's input_layernorm (or final model norm)
        if idx + 1 < num_layers:
            next_norm = llama_model.layers[idx + 1].input_layernorm
            h, residual = add_rms_norm_forward_npu(residual, mlp_out, next_norm.weight, next_norm.variance_epsilon)
        else:
            h, _ = add_rms_norm_forward_npu(
                residual, mlp_out, llama_model.norm.weight, llama_model.norm.variance_epsilon
            )

    # 3. Step epilogue: advance static_pos on NPU (zero host-device sync!)
    ctl.static_pos.add_(1)
    return h


def forward_llama_decode_npu(
    llama_model,
    inputs_embeds: torch.Tensor,
) -> torch.Tensor:
    """Execute 1-token LlamaModel decode step via captured `torch.npu.NPUGraph`
    (or eager static body if `ADAMAS_DISABLE_NPU_GRAPH=1`)."""
    ctl: NpuInferenceController = llama_model.iController
    pack_model_weights_npu(llama_model)

    first_attn = llama_model.layers[0].self_attn
    rope_scale, rope_theta = _get_layer_rope_params(first_attn)
    _get_rope_cos_sin(
        ctl.alloc_seq_len, ctl.head_dim, rope_scale, rope_theta, ctl.dtype, ctl.device
    )

    seqlen = ctl.kv_cache.seqlen
    pos = seqlen - 1
    sparse_budget = min(llama_model._Adamas_page_budget, seqlen)
    use_sparse = (
        ctl.has_therm_cache
        and (seqlen > llama_model._Adamas_page_budget)
        and (llama_model._Adamas_skip_layer < len(llama_model.layers))
    )
    ctl.inference_page_budget = sparse_budget

    can_graph = (not ctl.has_therm_cache) or (
        ctl._ascendc_supported and ((not use_sparse) or (2 <= sparse_budget <= 4096))
    )

    if ctl._graph_state_dirty or use_sparse != ctl._decode_use_sparse:
        ctl.sync_decode_state(pos, sparse_budget, use_sparse)

    if not can_graph or os.environ.get("ADAMAS_DISABLE_NPU_GRAPH", "0") == "1":
        return _execute_full_model_decode_body(llama_model, inputs_embeds, ctl, use_sparse, sparse_budget)

    graph_key = (
        use_sparse,
        sparse_budget if use_sparse else 0,
    )

    if ctl._static_hidden_in is None or ctl._static_hidden_in.shape != inputs_embeds.shape:
        ctl._static_hidden_in = torch.empty_like(inputs_embeds)

    if ctl._decode_graph is not None and ctl._decode_graph_key == graph_key:
        ctl._static_hidden_in.copy_(inputs_embeds)
        ctl._decode_graph.replay()
        return ctl._static_hidden_out

    # Free any prior graph before capturing a new one so HBM never accumulates multiple graph pools
    ctl._decode_graph = None
    ctl._static_hidden_out = None
    empty_cache()

    def _reset_step_pos():
        ctl.static_pos.fill_(pos)
        ctl.full_atten_mask[..., pos] = 1

    ctl._static_hidden_in.copy_(inputs_embeds)

    synchronize()
    with torch.npu.stream(ctl._graph_stream):
        for _ in range(2):
            _reset_step_pos()
            _ = _execute_full_model_decode_body(
                llama_model, ctl._static_hidden_in, ctl, use_sparse, sparse_budget
            )
    synchronize()

    _reset_step_pos()
    synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=ctl._graph_stream):
        ctl._static_hidden_out = _execute_full_model_decode_body(
            llama_model, ctl._static_hidden_in, ctl, use_sparse, sparse_budget
        )
    synchronize()

    _reset_step_pos()
    graph.replay()
    ctl._decode_graph = graph
    ctl._decode_graph_key = graph_key
    return ctl._static_hidden_out
