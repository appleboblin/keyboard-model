"""Model tests: shape, causality, tap blending and Hugging Face names."""

from __future__ import annotations

import pytest
import torch

from keyboard_model.model import KeyboardModel, ModelConfig, precompute_rope


def tiny_config(**overrides) -> ModelConfig:
    values = {
        "vocab_size": 128,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "max_position_embeddings": 32,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
    }
    values.update(overrides)
    return ModelConfig(**values)


def test_rope_tables_have_the_head_shape():
    cosine, sine = precompute_rope(8, 16, 10000.0)
    assert cosine.shape == (16, 8)
    assert sine.shape == (16, 8)
    assert torch.allclose(cosine[0], torch.ones(8))
    assert torch.allclose(sine[0], torch.zeros(8))


def test_forward_gives_logits_and_a_finite_loss():
    model = KeyboardModel(tiny_config())
    input_ids = torch.randint(0, 64, (3, 7))
    labels = input_ids.clone()
    logits, loss = model(input_ids, labels=labels)
    assert logits.shape == (3, 7, 128)
    assert loss is not None
    assert torch.isfinite(loss)


def test_a_single_letter_tap_behaves_like_that_token():
    config = tiny_config()
    model = KeyboardModel(config)
    model.eval()
    with torch.no_grad():
        model.model.embed_tokens.weight.zero_()
        model.model.embed_tokens.weight[10, 0] = 1.0
        model.model.embed_tokens.weight[11, 0] = -1.0

        plain = model.model(torch.tensor([[1, 10, 12]]))
        tapped = model.model(
            torch.tensor([[1, 0, 12]]),
            tap_ids=torch.tensor([[[10]]]),
            tap_weights=torch.tensor([[[1.0]]]),
            tap_positions=torch.tensor([[1]]),
            tap_mask=torch.tensor([[True]]),
        )
    assert torch.allclose(plain, tapped)


def test_a_blended_tap_is_the_weighted_sum_of_its_letters():
    config = tiny_config()
    model = KeyboardModel(config)
    model.eval()
    with torch.no_grad():
        table = model.model.embed_tokens.weight
        blended = 0.75 * table[10] + 0.25 * table[11]
        table[12] = blended
        plain = model.model(torch.tensor([[1, 12, 12]]))
        tapped = model.model(
            torch.tensor([[1, 0, 12]]),
            tap_ids=torch.tensor([[[10, 11]]]),
            tap_weights=torch.tensor([[[0.75, 0.25]]]),
            tap_positions=torch.tensor([[1]]),
            tap_mask=torch.tensor([[True]]),
        )
    assert torch.allclose(plain, tapped, atol=1e-6)


def test_earlier_logits_do_not_depend_on_later_tokens():
    model = KeyboardModel(tiny_config())
    model.eval()
    first = torch.tensor([[1, 4, 5, 6, 7]])
    second = torch.tensor([[1, 4, 5, 6, 9]])
    with torch.no_grad():
        logits_first, _ = model(first)
        logits_second, _ = model(second)
    assert torch.allclose(logits_first[:, :4], logits_second[:, :4])
    assert not torch.allclose(logits_first[:, 4], logits_second[:, 4])


def test_right_padding_does_not_change_real_positions():
    model = KeyboardModel(tiny_config())
    model.eval()
    short = torch.tensor([[1, 4, 5]])
    padded = torch.tensor([[1, 4, 5, 0, 0]])
    with torch.no_grad():
        logits_short, _ = model(short)
        logits_padded, _ = model(padded)
    assert torch.allclose(logits_short, logits_padded[:, :3], atol=1e-6)


def test_state_dict_uses_hugging_face_llama_names():
    model = KeyboardModel(tiny_config())
    names = set(model.state_dict())
    for name in (
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.norm.weight",
        "lm_head.weight",
    ):
        assert name in names
    assert not any("rope" in name for name in names)


def test_hf_config_names_the_llama_architecture():
    config = tiny_config()
    hf = config.to_hf_dict()
    assert hf["architectures"] == ["LlamaForCausalLM"]
    assert hf["model_type"] == "llama"
    assert hf["hidden_size"] == config.hidden_size
    assert hf["num_hidden_layers"] == config.num_hidden_layers
    assert hf["num_key_value_heads"] == config.num_key_value_heads
    assert hf["rope_theta"] == config.rope_theta


def test_parameter_count_for_the_smoke_model():
    config = ModelConfig()
    model = KeyboardModel(config)
    expected = (
        2 * config.vocab_size * config.hidden_size
        + config.num_hidden_layers
        * (
            4 * config.hidden_size * config.hidden_size
            + 3 * config.hidden_size * config.intermediate_size
            + 2 * config.hidden_size
        )
        + config.hidden_size
    )
    assert model.parameter_count() == expected
    assert 35_000_000 < model.parameter_count() < 40_000_000


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_float32_on_the_gpu_matches_the_cpu():
    # ROCm's memory-efficient attention kernel is wrong in float32 on some
    # cards, so the model must not use it there. The sequence is long enough
    # for PyTorch to pick that kernel when it's allowed.
    torch.manual_seed(0)
    model = KeyboardModel(tiny_config(max_position_embeddings=64)).eval()
    input_ids = torch.randint(3, model.config.vocab_size, (2, 40))
    with torch.no_grad():
        on_cpu, _ = model(input_ids)
        on_gpu, _ = model.cuda()(input_ids.cuda())
    assert torch.allclose(on_gpu.cpu(), on_cpu, atol=1e-3)


def test_the_output_layer_on_labelled_positions_gives_the_same_loss():
    model = KeyboardModel(tiny_config())
    input_ids = torch.randint(0, 64, (3, 9))
    labels = torch.full_like(input_ids, -100)
    labels[:, -3:] = input_ids[:, -3:]
    labels[1, -3] = -100  # rows can have different numbers of labels
    logits, full = model(input_ids, labels=labels)
    none, picked = model(input_ids, labels=labels, return_logits=False)
    assert none is None
    assert torch.allclose(full, picked, atol=1e-6)
