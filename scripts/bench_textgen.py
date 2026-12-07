# Based on Punica Project
# Check: https://github.com/efeslab/Atom/blob/main/e2e/punica-atom/benchmarks/bench_textgen.py

import argparse
import dataclasses
from pathlib import Path
import time
import numpy as np
import torch
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
from tqdm.auto import tqdm
from transformers import AutoConfig

from adamas import LlamaForCausalLM, Qwen3ForCausalLM
from adamas.npu_backend import is_npu_available, synchronize, empty_cache

DEFAULT_DEVICE = "npu:0" if is_npu_available() else "cuda:0"


@dataclasses.dataclass
class ModelConfig:
    model_path: str
    dtype: str = dataclasses.field(default="float16")
    device: str = dataclasses.field(default=DEFAULT_DEVICE)


MODEL_CFGS = {
    "Llama-3.1-8B-Instruct": ModelConfig(
        model_path="/data/models/Meta-Llama-3.1-8B-Instruct"
    ),
    "Qwen3-8B": ModelConfig(
        model_path="/data/models/Qwen3-8B"
    ),
    "longchat-7b-v1.5-32k": ModelConfig(
        model_path="/data0/ysy/models/lmsys/longchat-7b-v1.5-32k"
    ),
}


def load_model(model_cfg: ModelConfig):
    device = torch.device(model_cfg.device)
    dtype = getattr(torch, model_cfg.dtype)
    torch.set_default_dtype(dtype)
    hf_cfg = AutoConfig.from_pretrained(model_cfg.model_path)
    cls = Qwen3ForCausalLM if getattr(hf_cfg, "model_type", "") == "qwen3" else LlamaForCausalLM
    model = cls.from_pretrained(
        model_cfg.model_path,
        torch_dtype=dtype,
    ).to(device).eval()
    return model


@torch.inference_mode()
def benchmark_Adamas():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_CFGS.keys(), default="Llama-3.1-8B-Instruct")
    parser.add_argument("--context_len", type=int, default=2 * 1024)
    parser.add_argument("--decode_len", type=int, default=256)
    parser.add_argument("--page_size", type=int, default=1)
    parser.add_argument("--token_budget", type=int, default=256)
    parser.add_argument("--iteration", type=int, default=10)
    args = parser.parse_args()

    assert args.model in MODEL_CFGS, f"Model {args.model} not found in MODEL_CFGS"
    model_cfg = MODEL_CFGS[args.model]

    max_seq_len = args.context_len + args.decode_len + 512
    page_size = args.page_size
    token_budget = args.token_budget
    context_len = args.context_len
    decode_len = args.decode_len

    model = load_model(model_cfg)

    dtype = getattr(torch, model_cfg.dtype)
    device = torch.device(model_cfg.device)
    model.Adamas_init(
        page_size=page_size,
        max_seq_len=max_seq_len,
        token_budget=token_budget,
        dtype=dtype,
        device=device,
    )
    hidden_size = model._config.hidden_size

    # warmup
    hidden_states = torch.randn(1, context_len, hidden_size, dtype=dtype, device=device)
    model.model(inputs_embeds=hidden_states)
    # Also warm up decode path once
    decode_step = torch.randn(1, 1, hidden_size, dtype=dtype, device=device)
    model.model(inputs_embeds=decode_step)
    synchronize(device)
    model.Adamas_clear()

    prefill_latency = []
    decode_latency = []

    for _ in tqdm(range(args.iteration)):
        empty_cache()

        # Prefill Stage
        synchronize(device)
        ts = time.perf_counter()
        hidden_states = torch.randn(1, context_len, hidden_size, dtype=dtype, device=device)
        model.model(inputs_embeds=hidden_states)
        synchronize(device)
        te = time.perf_counter()
        prefill_latency.append(te - ts)

        # Start decoding decode_len tokens
        for _ in range(decode_len):
            ts = time.perf_counter()
            hidden_states = torch.randn(1, 1, hidden_size, dtype=dtype, device=device)
            model.model(inputs_embeds=hidden_states)
            synchronize(device)
            te = time.perf_counter()
            decode_latency.append(te - ts)

        model.Adamas_clear()

    avg_prefill_latency = float(np.mean(prefill_latency))
    avg_decode_latency = float(np.mean(decode_latency))

    print("page_size,token_budget,context_len,decode_len,avg_prefill_latency,avg_decode_latency")
    print(f"{page_size},{token_budget},{context_len},{decode_len},{avg_prefill_latency},{avg_decode_latency}")

    output_file = Path(__file__).resolve().parents[1] / "test_results" / args.model / "e2e_Adamas.txt"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "a") as f:
        f.write(f"{page_size},{token_budget},{context_len},{decode_len},{avg_prefill_latency},{avg_decode_latency}\n")


if __name__ == "__main__":
    benchmark_Adamas()
