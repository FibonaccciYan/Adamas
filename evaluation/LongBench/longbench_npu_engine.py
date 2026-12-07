"""High-throughput, exact BF16 Ascend 910B2 LongBench engine for Adamas.

Evaluates Meta-Llama-3.1-8B-Instruct across Full + multiple Adamas budgets
([256, 512, 1024, 2048, 4096]) simultaneously in a single M=B torch.npu.NPUGraph:
  - Prefills each LongBench prompt ONCE in native BF16 (using HF's exact llama3 RoPE
    and CANN npu_prompt_flash_attention sparse_mode=2), sharing the read-only prefill
    KV cache and 2-bit key code cache across all budgets.
  - Runs M=B lockstep decode (question simulation + greedy generation up to max_gen)
    where M<=8 linear projections execute in one 910B2 Cube M=16 tile with 0.0 bitwise
    diff vs M=1, Full uses CANN npu_incre_flash_attention, and each sparse budget uses
    custom 48-core AscendC 2-bit Manhattan + GatherMask Top-K + FP32 GQA kernels over
    shared prefill tiles + per-budget virtual tail tiles.
"""

import argparse
import json
import math
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import faster_hadamard_transform
from adamas.npu_backend import (
    _get_ascendc_lib,
    _get_ascendc_static_tables,
    _write_kcode_range_npu,
    add_rms_norm_forward_npu,
    empty_cache,
    pack_model_weights_npu,
    rms_norm_forward_npu,
    synchronize,
)
import adamas.npu_backend as _nb


THRESHOLDS_K = (-2.26, 0.0, 2.26)
TILE_N = 256


def seed_everything(seed: int = 42):
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)
    torch.npu.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def build_chat(tokenizer, prompt: str, model_name: str, enable_thinking: bool = False) -> str:
    if "llama-3.1" in model_name.lower() or "meta-llama-3.1" in model_name.lower():
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    elif "qwen3" in model_name.lower():
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    return prompt


def prepare_longbench_inputs(
    json_obj: dict,
    tokenizer,
    prompt_format: str,
    max_length: int,
    dataset: str,
    model_name: str,
    device: torch.device,
    enable_thinking: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact prompt formatting, middle truncation, chat template, and question split from pred.py."""
    prompt = prompt_format.format(**json_obj)
    tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
    if len(tokenized_prompt) > max_length:
        half = int(max_length / 2)
        prompt = tokenizer.decode(tokenized_prompt[:half], skip_special_tokens=True) + tokenizer.decode(
            tokenized_prompt[-half:], skip_special_tokens=True
        )

    if "qwen3" in model_name.lower():
        prompt = build_chat(tokenizer, prompt, model_name, enable_thinking=enable_thinking)
    elif dataset not in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]:
        prompt = build_chat(tokenizer, prompt, model_name)

    if dataset in ["qasper", "hotpotqa"]:
        q_pos = prompt.rfind("Question:")
    elif dataset in ["multifieldqa_en", "gov_report"]:
        q_pos = prompt.rfind("Now,")
    elif dataset in ["triviaqa"]:
        q_pos = prompt.rfind("Answer the question")
    elif dataset in ["narrativeqa"]:
        q_pos = prompt.rfind("Do not provide")
    else:
        q_pos = -1

    q_pos = max(len(prompt) - 100, q_pos)
    question = prompt[q_pos:]
    prompt = prompt[:q_pos]

    inp = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
    q_inp = tokenizer(question, truncation=False, return_tensors="pt").to(device)
    q_inp_ids = q_inp.input_ids[:, 1:]
    return inp.input_ids, q_inp_ids


class MultiBudgetNpuRunner:
    """Shared-prefill + M=B static NPUGraph decode runner for HuggingFace Llama/Qwen3 CausalLM (BF16)."""

    PREFILL_MAX_TILES = 260   # up to 66,560 tokens for prefill + Full decode
    TAIL_TILES_PER_CFG = 9    # up to 2,304 decode tokens per sparse budget (covers both non-thinking & thinking modes)

    def __init__(
        self,
        hf_causal_lm,
        configs: List[Optional[int]],  # None = Full, int = Adamas token_budget (e.g. [None, 256, 512, 1024, 2048, 4096])
        device: torch.device,
        skip_layers: int = 2,
    ):
        assert configs[0] is None, "First config in MultiBudgetNpuRunner must be None (Full)"
        for b in configs[1:]:
            assert isinstance(b, int) and 2 <= b <= 4096, f"Unsupported budget {b}"

        self.causal_lm = hf_causal_lm
        self.llama = hf_causal_lm.model
        self.lm_head = hf_causal_lm.lm_head
        self.configs = configs
        self.num_cfgs = len(configs)
        self.num_sparse = self.num_cfgs - 1
        self.device = torch.device(device)
        self.dev_idx = int(self.device.index or 0)
        self.dtype = torch.bfloat16
        self.skip_layers = skip_layers

        pack_model_weights_npu(self.llama)

        cfg = self.llama.config
        self.num_layers = cfg.num_hidden_layers
        self.num_qo_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.tail_base_tiles = [0] + [
            self.PREFILL_MAX_TILES + i * self.TAIL_TILES_PER_CFG for i in range(self.num_sparse)
        ]
        self.max_tiles = self.PREFILL_MAX_TILES + self.num_sparse * self.TAIL_TILES_PER_CFG
        self.alloc_seq_len = self.max_tiles * TILE_N

        # AscendC library & static lookup tables
        lib = _get_ascendc_lib()
        assert lib is not None and _nb._PTA_BRIDGE_LIB is not None, "AscendC kernel library failed to load"
        self.pta_bridge = _nb._PTA_BRIDGE_LIB
        self.ascendc_tables = _get_ascendc_static_tables(self.device)

        # Exact HF llama3-scaled RoPE tables up to alloc_seq_len in BF16
        pos_ids = torch.arange(self.alloc_seq_len, device=self.device, dtype=torch.long).unsqueeze(0)
        dummy_x = torch.empty((1, 1, self.head_dim), dtype=self.dtype, device=self.device)
        with torch.inference_mode():
            cos_all, sin_all = self.llama.rotary_emb(dummy_x, pos_ids)
        self.cos_all = cos_all.squeeze(0).to(self.dtype).contiguous()
        self.sin_all = sin_all.squeeze(0).to(self.dtype).contiguous()

        # Causal mask for npu_prompt_flash_attention (sparse_mode=2) & BF16 Hadamard matrix
        self.causal_mask_2k = torch.triu(
            torch.ones((2048, 2048), dtype=torch.bool, device=self.device), diagonal=1
        )
        self.hadamard_mat = faster_hadamard_transform._get_normalized_hadamard(
            self.head_dim, self.dtype, self.device
        )

        # Shared BNSD KV cache [32, 1, 16, alloc_seq_len, 128] BF16 (~8.88 GiB)
        self.kv_buf = torch.zeros(
            (self.num_layers, 1, 2 * self.num_kv_heads, self.alloc_seq_len, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )

        # Compact 2-bit tile-transposed key code cache [8, max_tiles, 32, 256] uint8 (~0.52 GiB across 30 layers)
        self.kcode_cache: List[Optional[torch.Tensor]] = [None] * self.num_layers
        for l in range(self.skip_layers, self.num_layers):
            self.kcode_cache[l] = torch.zeros(
                (self.num_kv_heads, self.max_tiles, self.head_dim // 4, TILE_N),
                dtype=torch.uint8,
                device=self.device,
            )

        # Static decode state & I/O buffers for zero-recapture NPUGraph
        # state_buf: [prefill_len, cur_step, cur_rope_pos, 0] (32B aligned for AscendC MTE2 DataCopy)
        self.state_buf = torch.zeros((4,), dtype=torch.long, device=self.device)
        self.rope_pos_slice = self.state_buf[2:3]

        # Per-stream KV write positions (each padded to 4 int64s = 32B)
        self.write_pos_bufs = [torch.zeros((4,), dtype=torch.long, device=self.device) for _ in range(self.num_cfgs)]
        self.write_pos_slices = [buf[:1] for buf in self.write_pos_bufs]

        # Per-stream full attention masks (used by Full on all layers, and by sparse streams on skip_layers 0..1)
        self.full_masks = [
            torch.ones((1, 1, 1, self.alloc_seq_len), dtype=torch.int8, device=self.device)
            for _ in range(self.num_cfgs)
        ]
        self.full_masks_2d = [m.view(1, self.alloc_seq_len) for m in self.full_masks]
        self.zero_i8_1x1 = torch.zeros((1, 1), dtype=torch.int8, device=self.device)

        qkv_dim = (self.num_qo_heads + 2 * self.num_kv_heads) * self.head_dim
        self.qkv_m_buf = torch.empty((self.num_cfgs, 1, qkv_dim), dtype=self.dtype, device=self.device)
        self.q_rot_buf = torch.empty((self.num_qo_heads, self.head_dim), dtype=self.dtype, device=self.device)
        self.cand_d_buf = torch.empty((48, 4096), dtype=torch.float16, device=self.device)
        self.cand_i_buf = torch.empty((48, 4096), dtype=torch.int32, device=self.device)
        self.attn_out_m_buf = torch.empty(
            (self.num_cfgs, self.num_qo_heads, self.head_dim), dtype=self.dtype, device=self.device
        )

        self.static_input_ids = torch.zeros((self.num_cfgs, 1), dtype=torch.long, device=self.device)
        self.static_next_tokens = None
        self.static_logits = None
        self.decode_graph = None
        self.graph_stream = torch.npu.Stream(device=self.device)

    @torch.inference_mode()
    def prefill_prompt(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run 32-layer BF16 prefill once on input_ids [1, prompt_len], populating kv_buf & kcode_cache.
        Returns last-token logits [1, vocab_size]."""
        prompt_len = input_ids.shape[1]
        assert 1 <= prompt_len < (self.PREFILL_MAX_TILES - 4) * TILE_N, f"prompt_len={prompt_len} exceeds prefill slot"

        h = self.llama.embed_tokens(input_ids)
        cos_p = self.cos_all[:prompt_len].view(1, prompt_len, 1, self.head_dim)
        sin_p = self.sin_all[:prompt_len].view(1, prompt_len, 1, self.head_dim)

        qo_dim = self.num_qo_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        nh_kv = self.num_kv_heads

        residual = h
        h = rms_norm_forward_npu(
            h, self.llama.layers[0].input_layernorm.weight, self.llama.layers[0].input_layernorm.variance_epsilon
        )

        for idx, layer in enumerate(self.llama.layers):
            attn = layer.self_attn
            qkv = F.linear(h, attn._qkv_weight)
            q = qkv[:, :, :qo_dim].view(1, prompt_len, self.num_qo_heads, self.head_dim)
            k = qkv[:, :, qo_dim : qo_dim + kv_dim].view(1, prompt_len, nh_kv, self.head_dim)
            v = qkv[:, :, qo_dim + kv_dim :].view(1, prompt_len, nh_kv, self.head_dim)

            if getattr(attn, "q_norm", None) is not None and getattr(attn, "k_norm", None) is not None:
                q = rms_norm_forward_npu(q, attn.q_norm.weight, attn.q_norm.variance_epsilon)
                k = rms_norm_forward_npu(k, attn.k_norm.weight, attn.k_norm.variance_epsilon)

            q_rot = torch_npu.npu_rotary_mul(q, cos_p, sin_p)
            k_rot = torch_npu.npu_rotary_mul(k, cos_p, sin_p)

            q_bnsd = q_rot.transpose(1, 2).contiguous()
            k_bnsd = k_rot.transpose(1, 2).contiguous()
            v_bnsd = v.transpose(1, 2).contiguous()

            self.kv_buf[idx, 0, :nh_kv, :prompt_len, :].copy_(k_bnsd[0])
            self.kv_buf[idx, 0, nh_kv:, :prompt_len, :].copy_(v_bnsd[0])

            kcode = self.kcode_cache[idx]
            if kcode is not None:
                h_k = torch.matmul(k_rot.squeeze(0), self.hadamard_mat)
                _write_kcode_range_npu(h_k, kcode, 0, prompt_len, THRESHOLDS_K)

            if prompt_len > 1:
                attn_bnsd = torch_npu.npu_prompt_flash_attention(
                    q_bnsd,
                    k_bnsd,
                    v_bnsd,
                    num_heads=self.num_qo_heads,
                    num_key_value_heads=nh_kv,
                    scale_value=self.scale,
                    input_layout="BNSD",
                    atten_mask=self.causal_mask_2k,
                    sparse_mode=2,
                )
            else:
                attn_bnsd = F.scaled_dot_product_attention(
                    q_bnsd, k_bnsd, v_bnsd, is_causal=False, enable_gqa=True
                )

            attn_out = attn_bnsd.transpose(1, 2).contiguous().view(1, prompt_len, qo_dim)
            attn_proj = F.linear(attn_out, attn.o_proj.weight)

            h, residual = add_rms_norm_forward_npu(
                residual,
                attn_proj,
                layer.post_attention_layernorm.weight,
                layer.post_attention_layernorm.variance_epsilon,
            )

            mlp = layer.mlp
            gu_w = mlp._gate_up_weight
            if prompt_len <= 16384:
                mlp_out = F.linear(torch_npu.npu_swiglu(F.linear(h, gu_w), dim=-1), mlp.down_proj.weight)
            else:
                mlp_out = torch.empty_like(h)
                for cs in range(0, prompt_len, 16384):
                    ce = min(cs + 16384, prompt_len)
                    mlp_out[:, cs:ce] = F.linear(
                        torch_npu.npu_swiglu(F.linear(h[:, cs:ce], gu_w), dim=-1), mlp.down_proj.weight
                    )

            if idx + 1 < self.num_layers:
                next_norm = self.llama.layers[idx + 1].input_layernorm
                h, residual = add_rms_norm_forward_npu(
                    residual, mlp_out, next_norm.weight, next_norm.variance_epsilon
                )
            else:
                h, _ = add_rms_norm_forward_npu(
                    residual, mlp_out, self.llama.norm.weight, self.llama.norm.variance_epsilon
                )

        return self.lm_head(h[:, -1:, :]).squeeze(1)

    def sync_sample_state(self, prompt_len: int):
        """Reset decode pointers & masks to start decoding right after prompt_len."""
        self.state_buf.zero_()
        self.state_buf[0] = prompt_len
        self.state_buf[1] = 0
        self.state_buf[2] = prompt_len

        for b in range(self.num_cfgs):
            wpos = prompt_len if b == 0 else (self.tail_base_tiles[b] * TILE_N)
            self.write_pos_bufs[b].zero_()
            self.write_pos_bufs[b][0] = wpos
            m = self.full_masks[b]
            m.fill_(1)
            if prompt_len > 0:
                m[..., :prompt_len].zero_()

    def _execute_m_decode_step_body(self, input_ids_m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Static-shape M=B 32-layer decode forward pass + lm_head + argmax."""
        num_qo = self.num_qo_heads
        num_kv = self.num_kv_heads
        head_dim = self.head_dim
        qo_dim = num_qo * head_dim
        kv_dim = num_kv * head_dim
        qk_heads = num_qo + num_kv

        # 1. Prologue: unmask current write_pos in each stream's full_mask & select RoPE cos/sin
        for b in range(self.num_cfgs):
            torch_npu.scatter_update_(
                self.full_masks_2d[b], self.write_pos_slices[b], self.zero_i8_1x1, axis=1
            )

        cos_step = torch.index_select(self.cos_all, 0, self.rope_pos_slice).view(1, 1, 1, head_dim)
        sin_step = torch.index_select(self.sin_all, 0, self.rope_pos_slice).view(1, 1, 1, head_dim)

        hidden_in = self.llama.embed_tokens(input_ids_m)  # [B, 1, 4096]
        residual = hidden_in
        h = rms_norm_forward_npu(
            hidden_in, self.llama.layers[0].input_layernorm.weight, self.llama.layers[0].input_layernorm.variance_epsilon
        )

        # 2. 32-layer loop
        for idx, layer in enumerate(self.llama.layers):
            attn = layer.self_attn
            torch.matmul(h, attn._qkv_weight_t, out=self.qkv_m_buf)
            kcode_layer = self.kcode_cache[idx]

            if idx < self.skip_layers:
                # Dense skip layers (0 & 1): rotate all B streams together, scatter KV, run IFA per stream
                qk_all = self.qkv_m_buf[:, :, : qo_dim + kv_dim].view(self.num_cfgs, 1, qk_heads, head_dim)
                v_all = self.qkv_m_buf[:, :, qo_dim + kv_dim :].view(self.num_cfgs, num_kv, head_dim)
                if getattr(attn, "q_norm", None) is not None and getattr(attn, "k_norm", None) is not None:
                    q_part = rms_norm_forward_npu(
                        qk_all[:, :, :num_qo, :], attn.q_norm.weight, attn.q_norm.variance_epsilon
                    )
                    k_part = rms_norm_forward_npu(
                        qk_all[:, :, num_qo:, :], attn.k_norm.weight, attn.k_norm.variance_epsilon
                    )
                    qk_all = torch.cat([q_part, k_part], dim=2)
                qk_rot_all = torch_npu.npu_rotary_mul(qk_all, cos_step, sin_step).view(
                    self.num_cfgs, qk_heads, head_dim
                )
                q_rot_all = qk_rot_all[:, :num_qo]
                k_rot_all = qk_rot_all[:, num_qo:]
                kv_upd_all = torch.cat([k_rot_all, v_all], dim=1).view(self.num_cfgs, 2 * num_kv, 1, head_dim)

                k_full = self.kv_buf[idx, :, :num_kv, :, :]
                v_full = self.kv_buf[idx, :, num_kv:, :, :]
                for b in range(self.num_cfgs):
                    torch_npu.scatter_update_(
                        self.kv_buf[idx], self.write_pos_slices[b], kv_upd_all[b : b + 1], axis=2
                    )
                    ifa_out = torch_npu.npu_incre_flash_attention(
                        q_rot_all[b].view(1, num_qo, 1, head_dim),
                        k_full,
                        v_full,
                        atten_mask=self.full_masks[b],
                        num_heads=num_qo,
                        num_key_value_heads=num_kv,
                        scale_value=self.scale,
                        input_layout="BNSD",
                    )
                    self.attn_out_m_buf[b].copy_(ifa_out.view(num_qo, head_dim))
            else:
                # Stream 0: Full attention via IFA
                qkv0 = self.qkv_m_buf[0:1]
                qk0 = qkv0[:, :, : qo_dim + kv_dim].view(1, 1, qk_heads, head_dim)
                v0 = qkv0[:, :, qo_dim + kv_dim :].view(num_kv, head_dim)
                if getattr(attn, "q_norm", None) is not None and getattr(attn, "k_norm", None) is not None:
                    q0_part = rms_norm_forward_npu(
                        qk0[:, :, :num_qo, :], attn.q_norm.weight, attn.q_norm.variance_epsilon
                    )
                    k0_part = rms_norm_forward_npu(
                        qk0[:, :, num_qo:, :], attn.k_norm.weight, attn.k_norm.variance_epsilon
                    )
                    qk0 = torch.cat([q0_part, k0_part], dim=2)
                qk_rot0 = torch_npu.npu_rotary_mul(qk0, cos_step, sin_step).view(qk_heads, head_dim)
                q_rot0 = qk_rot0[:num_qo]
                k_rot0 = qk_rot0[num_qo:]
                kv_upd0 = torch.cat([k_rot0, v0], dim=0).view(1, 2 * num_kv, 1, head_dim)
                torch_npu.scatter_update_(self.kv_buf[idx], self.write_pos_slices[0], kv_upd0, axis=2)

                ifa_out0 = torch_npu.npu_incre_flash_attention(
                    q_rot0.view(1, num_qo, 1, head_dim),
                    self.kv_buf[idx, :, :num_kv, :, :],
                    self.kv_buf[idx, :, num_kv:, :, :],
                    atten_mask=self.full_masks[0],
                    num_heads=num_qo,
                    num_key_value_heads=num_kv,
                    scale_value=self.scale,
                    input_layout="BNSD",
                )
                self.attn_out_m_buf[0].copy_(ifa_out0.view(num_qo, head_dim))

                # Streams 1..B-1: Fused AscendC BF16 (with optional Qwen3 QK-norm) 2-bit Manhattan + Top-K + FP32 GQA
                qkn_w = getattr(attn, "_qk_norm_weight", None)
                qkn_ptr = qkn_w.data_ptr() if qkn_w is not None else 0
                qkn_eps = getattr(attn, "_qk_norm_eps", 1e-6)
                for b in range(1, self.num_cfgs):
                    budget = self.configs[b]
                    tail_tile = self.tail_base_tiles[b]
                    self.pta_bridge.pta_launch_adamas_sparse_sublayer_qk(
                        self.dev_idx,
                        self.qkv_m_buf[b].data_ptr(),
                        cos_step.data_ptr(),
                        sin_step.data_ptr(),
                        self.q_rot_buf.data_ptr(),
                        self.kv_buf[idx].data_ptr(),
                        kcode_layer.data_ptr(),
                        self.ascendc_tables.data_ptr(),
                        self.state_buf.data_ptr(),
                        self.cand_d_buf.data_ptr(),
                        self.cand_i_buf.data_ptr(),
                        self.attn_out_m_buf[b].data_ptr(),
                        qkn_ptr,
                        self.alloc_seq_len,
                        self.max_tiles,
                        budget,
                        tail_tile,
                        1,  # include_cur = 1 (matches adamas_forward_4_51_0!)
                        1,  # is_bf16 = 1
                        self.scale,
                        qkn_eps,
                    )

            attn_proj = F.linear(self.attn_out_m_buf.view(self.num_cfgs, 1, qo_dim), attn.o_proj.weight)
            h, residual = add_rms_norm_forward_npu(
                residual,
                attn_proj,
                layer.post_attention_layernorm.weight,
                layer.post_attention_layernorm.variance_epsilon,
            )

            mlp = layer.mlp
            mlp_out = F.linear(torch_npu.npu_swiglu(F.linear(h, mlp._gate_up_weight), dim=-1), mlp.down_proj.weight)

            if idx + 1 < self.num_layers:
                next_norm = self.llama.layers[idx + 1].input_layernorm
                h, residual = add_rms_norm_forward_npu(
                    residual, mlp_out, next_norm.weight, next_norm.variance_epsilon
                )
            else:
                h, _ = add_rms_norm_forward_npu(
                    residual, mlp_out, self.llama.norm.weight, self.llama.norm.variance_epsilon
                )

        # 3. Epilogue: advance step counters & KV write positions on NPU, compute logits + greedy next_tokens
        self.state_buf[1:3].add_(1)
        for b in range(self.num_cfgs):
            self.write_pos_slices[b].add_(1)

        logits = self.lm_head(h).squeeze(1)  # [B, vocab]
        next_tokens = logits.argmax(dim=-1, keepdim=True)  # [B, 1]
        return next_tokens, logits

    @torch.inference_mode()
    def step_decode(self, input_ids_m: torch.Tensor, return_logits: bool = False):
        if os.environ.get("ADAMAS_DISABLE_NPU_GRAPH", "0") == "1":
            nxt, lgt = self._execute_m_decode_step_body(input_ids_m)
            return (nxt, lgt) if return_logits else nxt

        if self.decode_graph is not None:
            self.static_input_ids.copy_(input_ids_m)
            self.decode_graph.replay()
            return (self.static_next_tokens, self.static_logits) if return_logits else self.static_next_tokens

        # Capture static M=B graph once for the entire LongBench run!
        saved_state = self.state_buf.clone()
        saved_wpos = [buf.clone() for buf in self.write_pos_bufs]

        def _restore_step():
            self.state_buf.copy_(saved_state)
            for b in range(self.num_cfgs):
                wpos = int(saved_wpos[b][0].item())
                self.write_pos_bufs[b].copy_(saved_wpos[b])
                self.full_masks[b][..., wpos] = 1

        self.static_input_ids.copy_(input_ids_m)
        synchronize()
        with torch.npu.stream(self.graph_stream):
            for _ in range(2):
                _restore_step()
                _ = self._execute_m_decode_step_body(self.static_input_ids)
        synchronize()

        _restore_step()
        synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=self.graph_stream):
            self.static_next_tokens, self.static_logits = self._execute_m_decode_step_body(self.static_input_ids)
        synchronize()

        _restore_step()
        graph.replay()
        self.decode_graph = graph
        return (self.static_next_tokens, self.static_logits) if return_logits else self.static_next_tokens

    @torch.inference_mode()
    def generate_sample_all_configs(
        self,
        prompt_ids: torch.Tensor,
        q_ids: torch.Tensor,
        max_gen: int,
        eos_token_id: int,
        return_first_logits: bool = False,
    ):
        """Run shared prefill + M=B lockstep question simulation & generation for one sample."""
        prompt_len = prompt_ids.shape[1]
        prefill_logits = self.prefill_prompt(prompt_ids)
        self.sync_sample_state(prompt_len)

        q_len = q_ids.shape[1]
        first_logits = None
        if q_len > 0:
            for qi in range(q_len):
                tok_m = q_ids[0, qi].view(1, 1).expand(self.num_cfgs, 1).contiguous()
                if return_first_logits and qi == q_len - 1:
                    pred_toks, lgt = self.step_decode(tok_m, return_logits=True)
                    first_logits = lgt.clone()
                else:
                    pred_toks = self.step_decode(tok_m, return_logits=False)
        else:
            init_tok = prefill_logits.argmax(dim=-1, keepdim=True)
            pred_toks = init_tok.expand(self.num_cfgs, 1).contiguous()
            if return_first_logits:
                first_logits = prefill_logits.expand(self.num_cfgs, -1).clone()

        cur_toks = pred_toks.clone()
        tok_cpu = cur_toks.squeeze(1).tolist()
        gen_lists: List[List[int]] = [[tok_cpu[b]] for b in range(self.num_cfgs)]
        finished = [False] * self.num_cfgs

        # Note: in pred.py, the first token is appended BEFORE checking eos, and the loop checks eos after appending
        for _ in range(max_gen - 1):
            nxt_toks = self.step_decode(cur_toks, return_logits=False)
            cur_toks.copy_(nxt_toks)
            nxt_cpu = nxt_toks.squeeze(1).tolist()
            all_done = True
            for b in range(self.num_cfgs):
                if not finished[b]:
                    t_id = nxt_cpu[b]
                    gen_lists[b].append(t_id)
                    if t_id == eos_token_id:
                        finished[b] = True
                    else:
                        all_done = False
            if all_done:
                break

        if return_first_logits:
            return gen_lists, first_logits
        return gen_lists


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Meta-Llama-3.1-8B-Instruct")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["qasper", "narrativeqa", "hotpotqa", "multifieldqa_en", "triviaqa", "gov_report"],
    )
    parser.add_argument("--budgets", nargs="+", type=int, default=[256, 512, 1024, 2048, 4096])
    parser.add_argument("--data_dir", type=str, default="/data/datasets/LongBench")
    parser.add_argument("--out_root", type=str, default="/data/Adamas/evaluation/LongBench/pred")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable Qwen3 thinking mode (defaults to False / non-thinking, matching pred.py & pred_qwen3.py)",
    )
    args = parser.parse_args()

    seed_everything(42)
    lb_dir = "/data/Adamas/evaluation/LongBench"
    model2path = json.load(open(os.path.join(lb_dir, "config/model2path.json"), "r"))
    model2maxlen = json.load(open(os.path.join(lb_dir, "config/model2maxlen.json"), "r"))
    dataset2prompt = json.load(open(os.path.join(lb_dir, "config/dataset2prompt.json"), "r"))
    dataset2maxlen = json.load(open(os.path.join(lb_dir, "config/dataset2maxlen.json"), "r"))

    device = torch.device("npu:0")
    model_path = model2path[args.model]
    max_length = model2maxlen[args.model]

    print(f"[LongBench-NPU] Loading {args.model} from {model_path} in BF16...", flush=True)
    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()

    configs: List[Optional[int]] = [None] + list(args.budgets)
    runner = MultiBudgetNpuRunner(model, configs=configs, device=device, skip_layers=2)
    synchronize()
    print(
        f"[LongBench-NPU] Ready in {time.perf_counter() - t_load0:.1f}s | configs={configs} | alloc_seq_len={runner.alloc_seq_len}",
        flush=True,
    )

    out_model_dir = os.path.join(args.out_root, args.model)
    os.makedirs(out_model_dir, exist_ok=True)

    t_all0 = time.perf_counter()
    for task in args.tasks:
        t_task0 = time.perf_counter()
        data_file = os.path.join(args.data_dir, f"{task}.jsonl")
        with open(data_file, "r", encoding="utf-8") as f:
            data = [json.loads(line) for line in f if line.strip()]
        if args.limit is not None:
            data = data[: args.limit]

        prompt_format = dataset2prompt[task]
        max_gen = dataset2maxlen[task]
        is_qwen3 = "qwen3" in args.model.lower()
        if is_qwen3 and args.thinking:
            reasoning_tasks = {"gov_report", "multi_news", "qmsum", "lcc", "repobench-p", "qasper"}
            max_gen = max(max_gen * 4, 512) if task in reasoning_tasks else max(max_gen * 4, 256)
        preds_per_cfg: Dict[Optional[int], List[dict]] = {c: [] for c in configs}

        pbar = tqdm(data, desc=f"{task} (n={len(data)})")
        for idx_s, json_obj in enumerate(pbar):
            prompt_ids, q_ids = prepare_longbench_inputs(
                json_obj,
                tokenizer,
                prompt_format,
                max_length,
                task,
                args.model,
                device,
                enable_thinking=args.thinking,
            )
            assert q_ids.shape[1] + max_gen <= runner.TAIL_TILES_PER_CFG * TILE_N, (
                f"q_len ({q_ids.shape[1]}) + max_gen ({max_gen}) exceeds tail capacity"
            )
            gen_lists = runner.generate_sample_all_configs(
                prompt_ids, q_ids, max_gen=max_gen, eos_token_id=tokenizer.eos_token_id
            )
            for b_idx, cfg_val in enumerate(configs):
                gen_toks = gen_lists[b_idx]
                if is_qwen3 and args.thinking:
                    try:
                        think_end = len(gen_toks) - gen_toks[::-1].index(151668)
                    except ValueError:
                        think_end = 0
                    gen_toks = gen_toks[think_end:]
                pred_str = tokenizer.decode(gen_toks, skip_special_tokens=True)
                preds_per_cfg[cfg_val].append(
                    {
                        "pred": pred_str,
                        "answers": json_obj["answers"],
                        "all_classes": json_obj["all_classes"],
                        "length": json_obj["length"],
                    }
                )
            if (idx_s + 1) % 25 == 0 or (idx_s + 1) == len(data):
                elapsed = time.perf_counter() - t_task0
                pbar.set_postfix(avg_s=f"{elapsed / (idx_s + 1):.2f}")

        for cfg_val in configs:
            tag = "full" if cfg_val is None else str(cfg_val)
            out_path = os.path.join(out_model_dir, f"{task}-{tag}.jsonl")
            with open(out_path, "w", encoding="utf-8") as f:
                for row in preds_per_cfg[cfg_val]:
                    json.dump(row, f, ensure_ascii=False)
                    f.write("\n")

        dt_task = time.perf_counter() - t_task0
        print(f"[LongBench-NPU] Finished task={task} ({len(data)} samples x {len(configs)} cfgs) in {dt_task:.1f}s", flush=True)

    print(f"[LongBench-NPU] All tasks completed in {time.perf_counter() - t_all0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
