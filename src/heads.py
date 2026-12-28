"""Per-head interventions in the decoder's attention: block attention to speech, scale outputs, record."""

import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager

import torch
from torch import Tensor, nn
from transformers import AttentionInterface, PreTrainedModel
from transformers.masking_utils import AttentionMaskInterface, eager_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.llama.modeling_llama import repeat_kv

Head = tuple[int, int]  # (layer, head)

# Called at every layer with the layer index, the attention probabilities (B, H, Q, K),
# the head outputs (B, H, Q, head_dim) and the values each head reads (B, H, K, head_dim).
Recorder = Callable[[int, Tensor, Tensor, Tensor], None]


def top_heads(scores: Tensor, k: int) -> list[Head]:
    """The k heads with the highest scores (layers, heads), highest first."""
    n_heads = scores.shape[1]
    return [divmod(i, n_heads) for i in scores.flatten().argsort(descending=True)[:k].tolist()]


def output_projection(lm: PreTrainedModel, layer: int) -> Tensor:
    """(hidden, heads, head_dim) each head's chunk of the output projection, in float32.
    Gemma-2 normalizes the attention output; its norm weight is included."""
    decoder_layer = lm.model.layers[layer]
    attn = decoder_layer.self_attn
    w_o = attn.o_proj.weight.float().view(-1, lm.config.num_attention_heads, attn.head_dim)
    if lm.config.model_type == "gemma2":
        w_o = w_o * (decoder_layer.post_attention_layernorm.weight.float() + 1)[:, None, None]
    return w_o


class Heads:
    """Replaces the decoder's attention; layers without an intervention run the original one."""

    def __init__(self, lm: PreTrainedModel) -> None:
        self.n_heads = lm.config.num_attention_heads
        self.block: dict[int, Tensor] = {}  # layer -> (copies, heads) True: blocked from the speech
        self.scale: dict[int, dict[int, float]] = {}  # layer -> head -> output factor
        self.record: Recorder | None = None
        self.speech: tuple[int, Tensor] | None = None  # first speech position, (B,) count
        self.impl = lm.config._attn_implementation
        name = f"heads_{id(self)}"
        AttentionInterface.register(name, self.attention)
        AttentionMaskInterface.register(name, eager_mask)
        lm.config._attn_implementation = name

    @contextmanager
    def intervene(
        self,
        block: Iterable[Head] = (),
        block_per_copy: Sequence[Head] = (),
        scale: dict[Head, float] | None = None,
        record: Recorder | None = None,
    ) -> Iterator[None]:
        """Within the context, block the attention of heads to the speech positions,
        multiply the outputs of heads by a factor, and call record at every layer.
        block_per_copy is for a batch of len(block_per_copy) copies of the input
        (Batch.repeat): copy i also has head block_per_copy[i] blocked."""
        copies = max(len(block_per_copy), 1)
        for i, (layer, head) in enumerate(block_per_copy):
            self.blocked(layer, copies)[i, head] = True
        for layer, head in block:
            self.blocked(layer, copies)[:, head] = True
        for (layer, head), factor in (scale or {}).items():
            self.scale.setdefault(layer, {})[head] = factor
        self.record = record
        try:
            yield
        finally:
            self.block, self.scale, self.record = {}, {}, None

    def blocked(self, layer: int, copies: int) -> Tensor:
        """(copies, heads) blocked heads of a layer, created on first use."""
        if layer not in self.block:
            self.block[layer] = torch.zeros(copies, self.n_heads, dtype=torch.bool)
        return self.block[layer]

    def speech_mask(self, n_keys: int) -> Tensor:
        """(B, n_keys) True at the speech positions."""
        start, count = self.speech
        position = torch.arange(n_keys, device=count.device) - start
        return (position >= 0) & (position < count[:, None])

    def original(self, module: nn.Module) -> Callable:
        if self.impl == "eager":
            return sys.modules[type(module).__module__].eager_attention_forward
        return ALL_ATTENTION_FUNCTIONS[self.impl]

    def attention(
        self,
        module: nn.Module,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None,
        scaling: float,
        dropout: float = 0.0,
        **kwargs,
    ) -> tuple[Tensor, Tensor | None]:
        layer = module.layer_idx
        block, scale = self.block.get(layer), self.scale.get(layer)
        if block is None and not scale and self.record is None:
            return self.original(module)(
                module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs
            )

        key = repeat_kv(key, module.num_key_value_groups)
        value = repeat_kv(value, module.num_key_value_groups)
        logits = (query @ key.transpose(2, 3)).float() * scaling
        softcap = kwargs.get("softcap")
        if self.impl == "eager" and softcap:  # Gemma-2; the other implementations ignore it
            logits = torch.tanh(logits / softcap) * softcap
        if attention_mask is not None:
            logits = logits + attention_mask[:, :, :, : key.shape[-2]].float()
        if block is not None:
            rows = logits.shape[0]
            blocked = block.to(logits.device).repeat_interleave(rows // len(block), 0)  # (B, H)
            speech = self.speech_mask(logits.shape[-1])  # (B, K)
            logits = logits.masked_fill(blocked[:, :, None, None] & speech[:, None, None, :], float("-inf"))
        probs = torch.softmax(logits, -1)
        outputs = probs.to(value.dtype) @ value
        for head, factor in (scale or {}).items():
            outputs[:, head] *= factor
        if self.record is not None:
            self.record(layer, probs, outputs, value)
        return outputs.transpose(1, 2).contiguous(), None
