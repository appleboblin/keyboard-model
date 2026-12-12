"""A small Llama-style model that reads taps as blended letter embeddings.

The architecture is the one the keyboard can run through llama.cpp: 8 layers,
width 512, 8 heads, a 1024-wide feed-forward, RoPE and RMSNorm.  The parameter
names are Hugging Face's ``LlamaForCausalLM`` names, so llama.cpp's own
converter can turn a checkpoint into a GGUF file without custom code.

The one difference from a plain Llama is the typed part.  Each tap is not a
token id but a weighted mix of the bare letter pieces.  ``KeyboardModel``
overwrites the embedding rows at the tap positions with those mixes before the
layers run, so a tap can carry several letters at once and no new vocabulary is
needed for it.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


@dataclass(frozen=True)
class ModelConfig:
    """The model shape and the metadata llama.cpp needs."""

    vocab_size: int = 16000
    hidden_size: int = 512
    intermediate_size: int = 1024
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 8
    max_position_embeddings: int = 2048
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    initializer_range: float = 0.02
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must divide by num_attention_heads")
        if self.hidden_size % self.num_key_value_heads:
            raise ValueError("hidden_size must divide by num_key_value_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must divide by num_key_value_heads")
        head_dim = self.hidden_size // self.num_attention_heads
        if head_dim % 2:
            raise ValueError("the RoPE head dimension must be even")
        if self.vocab_size < 100:
            raise ValueError("vocab_size is too small")
        if self.max_position_embeddings < 2:
            raise ValueError("max_position_embeddings is too small")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def to_hf_dict(self) -> dict[str, Any]:
        """The config.json shape llama.cpp's converter expects."""
        return {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "max_position_embeddings": self.max_position_embeddings,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "vocab_size": self.vocab_size,
            "initializer_range": self.initializer_range,
            "pad_token_id": self.pad_token_id,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "tie_word_embeddings": self.tie_word_embeddings,
            "torch_dtype": "bfloat16",
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden.dtype
        hidden = hidden.float()
        variance = hidden.pow(2).mean(-1, keepdim=True)
        hidden = hidden * torch.rsqrt(variance + self.eps)
        return (self.weight * hidden).to(input_dtype)


def _rotate_half(hidden: torch.Tensor) -> torch.Tensor:
    first = hidden[..., : hidden.shape[-1] // 2]
    second = hidden[..., hidden.shape[-1] // 2 :]
    return torch.cat((-second, first), dim=-1)


def precompute_rope(
    head_dim: int, max_positions: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine and sine tables, ``[max_positions, head_dim]``."""
    inverse = 1.0 / (
        theta
        ** (
            torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
        )
    )
    positions = torch.arange(max_positions, dtype=torch.float32)
    frequencies = torch.outer(positions, inverse)
    embeddings = torch.cat((frequencies, frequencies), dim=-1)
    return embeddings.cos(), embeddings.sin()


_ATTENTION_BACKENDS = [
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.MATH,
]
_FLOAT32_GPU_BACKENDS = [SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]


class LlamaAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_key_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_key_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_key_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=False
        )

    def forward(
        self,
        hidden: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
    ) -> torch.Tensor:
        batch, length, _ = hidden.shape
        query = self.q_proj(hidden).view(
            batch, length, self.num_heads, self.head_dim
        )
        key = self.k_proj(hidden).view(
            batch, length, self.num_key_heads, self.head_dim
        )
        value = self.v_proj(hidden).view(
            batch, length, self.num_key_heads, self.head_dim
        )

        # RoPE, with the same layout as Hugging Face's Llama.
        cosine = cosine[:length].to(query.dtype).view(
            1, length, 1, self.head_dim
        )
        sine = sine[:length].to(query.dtype).view(1, length, 1, self.head_dim)
        query = query * cosine + _rotate_half(query) * sine
        key = key * cosine + _rotate_half(key) * sine

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        if self.num_key_heads != self.num_heads:
            repeats = self.num_heads // self.num_key_heads
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)

        # Right padding is safe with a causal mask: real positions never see
        # the padding, and padded positions are ignored by the loss.
        # On ROCm (seen on an RX 7900 XTX with PyTorch 2.14), the memory-efficient
        # kernel gives wrong results in float32; bfloat16 and the other kernels
        # are right. Leave it out for float32 on the GPU.
        backends = _ATTENTION_BACKENDS
        if query.is_cuda and query.dtype == torch.float32:
            backends = _FLOAT32_GPU_BACKENDS
        with sdpa_kernel(backends):
            attended = F.scaled_dot_product_attention(
                query,
                key,
                value,
                is_causal=True,
                scale=1.0 / math.sqrt(self.head_dim),
            )
        attended = attended.transpose(1, 2).reshape(batch, length, -1)
        return self.o_proj(attended)


class LlamaMLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class LlamaBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.self_attn = LlamaAttention(config)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

    def forward(
        self,
        hidden: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
    ) -> torch.Tensor:
        hidden = hidden + self.self_attn(
            self.input_layernorm(hidden), cosine, sine
        )
        hidden = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return hidden


class LlamaModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.layers = nn.ModuleList(
            [LlamaBlock(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        cosine, sine = precompute_rope(
            config.head_dim, config.max_position_embeddings, config.rope_theta
        )
        self.register_buffer("rope_cosine", cosine, persistent=False)
        self.register_buffer("rope_sine", sine, persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        tap_ids: torch.Tensor | None = None,
        tap_weights: torch.Tensor | None = None,
        tap_positions: torch.Tensor | None = None,
        tap_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the layers and return the final hidden states.

        ``tap_ids`` and ``tap_weights`` are ``[batch, taps, blend_k]``,
        ``tap_positions`` are ``[batch, taps]`` and ``tap_mask`` is
        ``[batch, taps]``.  Each masked tap replaces the embedding at its
        position with the weighted sum of its letter-piece embeddings.
        """
        batch, length = input_ids.shape
        hidden = self.embed_tokens(input_ids)
        if tap_ids is not None and tap_positions is not None and tap_mask is not None:
            tap_weights = (
                torch.ones_like(tap_ids, dtype=hidden.dtype)
                if tap_weights is None
                else tap_weights
            )
            mixed = (self.embed_tokens(tap_ids) * tap_weights.unsqueeze(-1)).sum(-2)
            mixed = mixed.to(hidden.dtype)
            batch_offsets = torch.arange(batch, device=hidden.device) * length
            flat_positions = (tap_positions + batch_offsets.unsqueeze(-1))[tap_mask]
            hidden = hidden.reshape(batch * length, -1)
            hidden = hidden.index_copy(0, flat_positions, mixed[tap_mask])
            hidden = hidden.view(batch, length, -1)

        cosine = self.rope_cosine
        sine = self.rope_sine
        for layer in self.layers:
            hidden = layer(hidden, cosine, sine)
        return self.norm(hidden)


class KeyboardModel(nn.Module):
    """``LlamaForCausalLM`` with blended tap embeddings at the input."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.model = LlamaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].fill_(0.0)

    def forward(
        self,
        input_ids: torch.Tensor,
        tap_ids: torch.Tensor | None = None,
        tap_weights: torch.Tensor | None = None,
        tap_positions: torch.Tensor | None = None,
        tap_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        return_logits: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return ``(logits, loss)``; the loss covers the shifted labels.

        With ``return_logits=False`` and labels, the output layer runs only
        where a label is set (the word, a few tokens per example) instead of
        at every position, and the logits come back as ``None``. The loss is
        the same; training uses it because the output layer is most of the
        work.
        """
        hidden = self.model(
            input_ids,
            tap_ids=tap_ids,
            tap_weights=tap_weights,
            tap_positions=tap_positions,
            tap_mask=tap_mask,
        )
        if labels is not None and not return_logits:
            targets = labels[:, 1:]
            keep = targets != -100
            picked = self.lm_head(hidden[:, :-1][keep])
            return None, F.cross_entropy(picked, targets[keep])
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    def labelled_logprobs(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        tap_ids: torch.Tensor | None = None,
        tap_weights: torch.Tensor | None = None,
        tap_positions: torch.Tensor | None = None,
        tap_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Each row's total log probability of its labelled tokens: for a
        word with its end token, the log probability of that whole word."""
        hidden = self.model(
            input_ids,
            tap_ids=tap_ids,
            tap_weights=tap_weights,
            tap_positions=tap_positions,
            tap_mask=tap_mask,
        )
        targets = labels[:, 1:]
        keep = targets != -100
        logprobs = self.lm_head(hidden[:, :-1][keep]).float().log_softmax(-1)
        picked = logprobs.gather(1, targets[keep].unsqueeze(1)).squeeze(1)
        rows = keep.nonzero()[:, 0]
        return torch.zeros(input_ids.shape[0], device=picked.device).index_add(0, rows, picked)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
