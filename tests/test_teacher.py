from __future__ import annotations

import dataclasses
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from keyboard_model import teacher as teacher_module
from keyboard_model.evaluate import load_run
from keyboard_model.model import KeyboardModel
from keyboard_model.teacher import (
    build_teacher_cache,
    cache_record,
    candidate_rows,
    load_teacher_cache,
    teacher_loss,
    word_token_ids,
)
from test_model import tiny_config
from test_train import trained  # noqa: F401  (the tiny trained run, a fixture)

WORDS = ["the", "cat", "is", "on", "mat"]


class FakeTokenizer:
    """SmolLM2-like vocab: some tokens are a space and a word, some aren't."""

    pieces = [" the", "the", " cat", "!", " is", " a1", " on", " mat", " don't"]

    def __len__(self):
        return len(self.pieces)

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)


def test_only_space_then_whole_word_tokens_are_words():
    ids, words = word_token_ids(FakeTokenizer())
    assert words == ["the", "cat", "is", "on", "mat", "don't"]
    assert ids.tolist() == [0, 2, 4, 6, 7, 8]


def test_the_teacher_loss_is_zero_only_when_the_probabilities_match():
    teacher = torch.tensor([[0.5, 0.2, 0.1, 0.0]])  # 0.2 left for other words
    matching = torch.log(torch.tensor([[0.5, 0.2, 0.1, 1.0]]))
    matching[0, 3] = float("-inf")  # an empty slot
    assert teacher_loss(matching, teacher).item() == pytest.approx(0.0, abs=1e-5)
    same_shape_less_sure = matching - 2.0
    assert teacher_loss(same_shape_less_sure, teacher).item() > 0.1
    wrong = torch.log(torch.tensor([[0.1, 0.2, 0.5, 1.0]]))
    wrong[0, 3] = float("-inf")
    assert teacher_loss(wrong, teacher).item() > 0.1


def test_an_unsure_teacher_pulls_less_than_a_sure_one():
    student = torch.log(torch.tensor([[0.01, 0.01, 0.01]]))
    sure = teacher_loss(student, torch.tensor([[0.90, 0.05, 0.03]]))
    unsure = teacher_loss(student, torch.tensor([[0.009, 0.0005, 0.0003]]))
    assert unsure.item() < 0.1 * sure.item()


def test_labelled_logprobs_is_each_rows_whole_word_log_probability():
    model = KeyboardModel(tiny_config())
    input_ids = torch.randint(0, 64, (3, 9))
    labels = torch.full_like(input_ids, -100)
    labels[:, -3:] = input_ids[:, -3:]
    labels[2, -3] = -100
    got = model.labelled_logprobs(input_ids, labels)
    logits, _ = model(input_ids)
    logprobs = logits.float().log_softmax(-1)
    for row in range(3):
        want = sum(
            logprobs[row, position - 1, labels[row, position]].item()
            for position in range(1, 9)
            if labels[row, position] != -100
        )
        assert got[row].item() == pytest.approx(want, abs=1e-4)


@pytest.fixture(scope="module")
def cached(trained, tmp_path_factory):  # noqa: F811
    loaded = load_run(trained, device="cpu")
    manifest = json.loads((trained / "manifest.json").read_text(encoding="utf-8"))
    resolved = manifest["config"]["resolved"]
    record = cache_record(
        teacher_module.Path(resolved["data_path"]), loaded.tokenizer, int(manifest["config"]["raw"]["seed"]),
        int(resolved["context_tokens"]), int(resolved["max_taps"]), int(resolved["max_target_tokens"]),
        float(resolved["val_fraction"]),
    )
    ids, words = word_token_ids(FakeTokenizer())
    order = [words.index(word) for word in WORDS]  # the fake teacher's ranking

    def fake_probabilities(model, hf_tokenizer, contexts, word_ids, device, top, continues=None):
        count = len(contexts)
        indices = torch.tensor([order[:top]] * count)
        values = torch.tensor([[0.4, 0.2, 0.1, 0.05, 0.05][:top]] * count)
        return indices, values

    original = teacher_module.teacher_probabilities
    teacher_module.teacher_probabilities = fake_probabilities
    try:
        output = tmp_path_factory.mktemp("teacher")
        built = build_teacher_cache(
            loaded.examples, loaded.tokenizer, output, model=None, hf_tokenizer=FakeTokenizer(),
            device=torch.device("cpu"), contexts=100_000, top=3, max_target_tokens=int(resolved["max_target_tokens"]),
            seed=0, record=record,
        )
    finally:
        teacher_module.teacher_probabilities = original
    return SimpleNamespace(loaded=loaded, output=output, record=record, built=built)


def test_the_cache_holds_the_teachers_words_for_training_contexts(cached):
    examples, tokenizer = cached.loaded.examples, cached.loaded.tokenizer
    cache = load_teacher_cache(cached.output, examples, cached.record)
    assert len(cache.rows) > 0
    for word in cache.rows:
        assert word in set(examples.next_pool.tolist())
        spelled, probs = cache.candidates(word)
        assert [tokenizer.decode(ids.tolist()) for ids in spelled] == WORDS[:3]
        assert np.allclose(probs, [0.4, 0.2, 0.1])


def test_a_teacher_row_is_the_next_word_frame_with_the_teachers_word(cached):
    examples, tokenizer = cached.loaded.examples, cached.loaded.tokenizer
    cache = load_teacher_cache(cached.output, examples, cached.record)
    word = next(iter(cache.rows))
    spelled, _ = cache.candidates(word)
    real = examples.example(tokenizer, word)
    prompt = real.input_ids[: -(len(examples.target(word)) + 1)]
    for ids, row in zip(spelled, candidate_rows(examples, tokenizer, word, spelled)):
        assert row.input_ids == prompt + (*ids.tolist(), tokenizer.eos_id)
        assert row.labels[len(prompt):] == (*ids.tolist(), tokenizer.eos_id)
        assert set(row.labels[: len(prompt)]) == {-100}


def test_a_cache_for_other_settings_is_refused(cached):
    other = dict(cached.record, context_tokens=cached.record["context_tokens"] + 1)
    with pytest.raises(RuntimeError, match="context_tokens"):
        load_teacher_cache(cached.output, cached.loaded.examples, other)


def test_a_cache_built_before_the_content_split_is_refused(cached, tmp_path):
    old = tmp_path / "old-cache"
    shutil.copytree(cached.output, old)
    manifest_path = old / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["split_rule"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="split_rule"):
        load_teacher_cache(old, cached.loaded.examples, cached.record)


def test_a_cache_built_before_the_stream_format_is_refused(cached, tmp_path):
    old = tmp_path / "old-format"
    shutil.copytree(cached.output, old)
    manifest_path = old / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["examples_format"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="examples_format"):
        load_teacher_cache(old, cached.loaded.examples, cached.record)


def test_a_cache_holding_held_out_words_is_refused(cached):
    examples = cached.loaded.examples
    every_word_held_out = dataclasses.replace(examples, is_val=np.ones_like(examples.is_val))
    with pytest.raises(RuntimeError, match="held-out"):
        load_teacher_cache(cached.output, every_word_held_out, cached.record)


def test_training_with_the_teacher_logs_its_loss(cached, trained, tmp_path):  # noqa: F811
    from keyboard_model.train import load_run_config, run

    config = load_run_config(trained.parent / "tiny.toml")
    config = dataclasses.replace(config, teacher_path=cached.output, teacher_share=1.0, max_steps=4, eval_every=0)
    run_dir = tmp_path / "with-teacher"
    assert run(config, SimpleNamespace(run=run_dir, dry_run=False)) == 0
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["resolved"]["teacher"]["cache_sha256"] == cached.built["cache_sha256"]
    teacher_losses = [entry.get("teacher_loss") for entry in manifest["training"]["history"]]
    assert any(value is not None and value > 0 for value in teacher_losses)


def test_a_contexts_probabilities_dont_depend_on_what_it_is_batched_with():
    from transformers import LlamaConfig, LlamaForCausalLM

    from keyboard_model.teacher import teacher_probabilities

    class PieceTokenizer:
        """Each character is a token; pads on the left like the real run."""

        pad_token_id = 0

        def __call__(self, texts, return_tensors, padding):
            longest = max(len(text) for text in texts)
            ids = [[0] * (longest - len(text)) + [ord(c) % 60 + 4 for c in text] for text in texts]
            mask = [[0] * (longest - len(text)) + [1] * len(text) for text in texts]
            return _Encoded(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, initializer_range=1.0,
    )
    model = LlamaForCausalLM(config).eval()
    word_ids = torch.arange(10, 30)
    continues = torch.zeros(64, dtype=torch.bool)
    continues[40:50] = True
    device = torch.device("cpu")
    with torch.no_grad():
        alone_ids, alone = teacher_probabilities(model, PieceTokenizer(), ["ab"], word_ids, device, 4, continues)
        both_ids, both = teacher_probabilities(
            model, PieceTokenizer(), ["ab", "a much longer context here"], word_ids, device, 4, continues
        )
    assert both_ids[0].tolist() == alone_ids[0].tolist()
    assert torch.allclose(both[0], alone[0], atol=1e-5)


class _Encoded(dict):
    def to(self, device):
        return _Encoded({key: value.to(device) for key, value in self.items()})


def test_a_teacher_run_resumes_with_the_same_weights_and_teacher_state(cached, trained, tmp_path, monkeypatch):  # noqa: F811
    """The teacher's random state lives in the prefetch process too."""
    import threading

    import keyboard_model.train as training

    config = dataclasses.replace(
        training.load_run_config(trained.parent / "tiny.toml"),
        teacher_path=cached.output,
        teacher_share=0.5,
        max_steps=4,
        eval_every=0,
        checkpoint_every=1,
        checkpoint_minutes=0.0,
        checkpoint_keep=3,
        log_every=1,
    )
    full = tmp_path / "teacher-full"
    assert training.run(config, SimpleNamespace(run=full, dry_run=False)) == 0

    split = tmp_path / "teacher-split"
    stop = threading.Event()
    real = training.save_checkpoint

    def save_then_stop(*args, **kwargs):
        saved = real(*args, **kwargs)
        if saved["step"] == 2:
            stop.set()
        return saved

    monkeypatch.setattr(training, "save_checkpoint", save_then_stop)
    assert (
        training.run(config, SimpleNamespace(run=split, dry_run=False), stop=stop)
        == 0
    )
    monkeypatch.setattr(training, "save_checkpoint", real)
    assert (
        training.run(
            config, SimpleNamespace(run=split, dry_run=False, resume=True)
        )
        == 0
    )

    full_payload = torch.load(full / "final.pt", map_location="cpu", weights_only=False)
    split_payload = torch.load(split / "final.pt", map_location="cpu", weights_only=False)
    for name, tensor in full_payload["model"].items():
        assert torch.equal(tensor, split_payload["model"][name]), name
    assert full_payload["teacher_rng"] is not None
    stopped = torch.load(
        split / "step-000002.pt", map_location="cpu", weights_only=False
    )
    assert isinstance(stopped["teacher_rng"], dict)
