"""Ascend 910B2 / Adamas Qwen3 model implementation (Transformers 4.51.0 compatible)."""

from typing import Optional, Tuple, Union

import torch
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3ForCausalLM as _HFQwen3ForCausalLM,
    Qwen3Model as _HFQwen3Model,
)

from adamas.npu_backend import (
    forward_model_prefill_npu,
    is_npu_available,
    pack_model_weights_npu,
)
from adamas.utils.controller import InferenceController


class Qwen3Model(_HFQwen3Model):
    """Qwen3Model wired to Adamas NpuInferenceController, AscendC 2-bit kernels, and 36-layer NPUGraph."""

    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        self.iController = None
        self._Adamas_page_size = 1
        self._Adamas_page_budget = 256
        self._Adamas_max_page_limit = 1024 * 1024
        self._Adamas_skip_layer = 2

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        if self.iController is None:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                cache_position=cache_position,
                **kwargs,
            )

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        assert getattr(self.iController, "is_npu", False), (
            "Adamas Qwen3Model controller fast path requires Ascend NPU controller; "
            "use e2e-qwen3/bench_textgen.py on CUDA."
        )
        assert not output_attentions and not output_hidden_states, (
            "output_attentions / output_hidden_states are not supported in fused NPU controller mode"
        )

        hidden_states = forward_model_prefill_npu(self, inputs_embeds)
        next_cache = (None,) * len(self.layers) if use_cache else None
        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, None, None] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=None,
            attentions=None,
        )


class Qwen3ForCausalLM(_HFQwen3ForCausalLM):
    """Qwen3ForCausalLM with `Adamas_init` and `Adamas_clear` matching `adamas.LlamaForCausalLM`."""

    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        self.model = Qwen3Model(config)
        self._config = config
        self.post_init()

    def Adamas_init(
        self,
        page_size: int,
        max_seq_len: int,
        token_budget: int = 256,
        dtype: torch.dtype = torch.float16,
        device=None,
    ):
        assert self.model.iController is None, "Can't init Adamas Controller twice."
        if device is None:
            device = torch.device("npu:0" if is_npu_available() else "cuda:0")

        config = self.config
        head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.model._Adamas_page_size = page_size
        self.model._Adamas_page_budget = token_budget // page_size
        self.model._Adamas_max_page_limit = 1024 * 1024
        self.model._Adamas_skip_layer = 2

        if torch.device(device).type == "npu":
            pack_model_weights_npu(self.model)

        self.model.iController = InferenceController(
            num_layers=config.num_hidden_layers,
            num_qo_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=head_dim,
            page_size=page_size,
            page_budget=self.model._Adamas_page_budget,
            max_seq_len=max_seq_len,
            dtype=dtype,
            device=device,
        )
        print(f"Adamas allocates KV-Cache of {max_seq_len} tokens")
        print(f"Token budget is set to {token_budget}")

    def Adamas_clear(self):
        assert self.model.iController is not None, "Must be called after init."
        self.model.iController.clean_states()

    def adamas_clear(self):
        self.Adamas_clear()
