"""Tests for scripts/eval_val_loss.py: exact token-weighted validation loss.

Covers:
  - Exact reproduction of the train/val split used by joyce/train/run.py
    (train_test_split(test_size=0.05, seed=42), only above 100 examples)
  - Collator parity with the trainer's DataCollatorForSeq2Seq padding
  - Chunked cross-entropy exactness against direct computation
  - Token-weighted (not batch-weighted) loss on a tiny mock nn.Module
  - Causal shift alignment: labels[t] is scored against logits[t-1]
  - torch.no_grad() discipline (no autograd graph is built)
"""

from __future__ import annotations

import importlib.util
import math
import random
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset, load_from_disk

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "eval_val_loss.py"
_SPEC = importlib.util.spec_from_file_location("eval_val_loss", _SCRIPT_PATH)
evl = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(evl)

VOCAB = 16
PAD_ID = 15  # reserved for padding; never appears in raw rows


class TableLookupLM(torch.nn.Module):
    """Deterministic mock causal LM: logits[b, t] = table[input_ids[b, t]].

    Every forward output is an exact function of input_ids, so expected
    losses can be computed independently (per row, unbatched, unchunked).
    """

    def __init__(self, vocab: int, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.table = torch.nn.Parameter(torch.randn(vocab, vocab, generator=gen))

    def forward(self, input_ids=None, attention_mask=None, **_):
        return self.table[input_ids]


@pytest.fixture
def mock_model():
    return TableLookupLM(VOCAB, seed=42)


def make_row(rng: random.Random, min_len: int = 8, max_len: int = 16) -> dict:
    """One synthetic tokenized row with a contiguous masked block."""
    n = rng.randint(min_len, max_len)
    ids = [rng.randrange(VOCAB - 1) for _ in range(n)]
    labels = list(ids)
    lo = rng.randint(0, n - 4)
    for i in range(lo, lo + 4):  # like a user/tool block: -100, inclusive
        labels[i] = -100
    return {"input_ids": ids, "labels": labels, "attention_mask": [1] * n}


def save_dataset(tmp_path: Path, rows: list[dict]) -> Path:
    ds = Dataset.from_dict(
        {
            "input_ids": [r["input_ids"] for r in rows],
            "labels": [r["labels"] for r in rows],
            "attention_mask": [r["attention_mask"] for r in rows],
        }
    )
    out = tmp_path / "tokenized"
    ds.save_to_disk(str(out))
    return out


def row_ce_list(model: TableLookupLM, row: dict) -> list[float]:
    """Independent per-token CE for one row: unbatched, unchunked, no padding."""
    ces: list[float] = []
    with torch.no_grad():
        ids = row["input_ids"]
        for t in range(1, len(row["labels"])):  # position 0 is never scored
            y = row["labels"][t]
            if y == -100:
                continue
            logits = model.table[ids[t - 1]].unsqueeze(0)
            ces.append(float(F.cross_entropy(logits, torch.tensor([y]))))
    return ces


def reference_stats(model: TableLookupLM, rows: list[dict]) -> tuple[float, int]:
    """Token-weighted mean CE and scored-token count over rows."""
    ces = [ce for row in rows for ce in row_ce_list(model, row)]
    return sum(ces) / len(ces), len(ces)


@pytest.fixture
def tiny_dataset(tmp_path):
    """A 120-row tokenized dataset (above run.py's 100-row split threshold)."""
    rng = random.Random(1234)
    rows = [make_row(rng) for _ in range(120)]
    return save_dataset(tmp_path, rows), rows


class TestSplitReproduction:
    """load_validation_split must match run.py's split row-for-row."""

    def test_matches_run_py_split_exactly(self, tiny_dataset):
        path, _ = tiny_dataset
        val = evl.load_validation_split(path)
        expected = (
            load_from_disk(str(path)).train_test_split(test_size=0.05, seed=42)["test"]
        )
        assert val.to_list() == expected.to_list()
        assert len(val) == 6  # 5% of 120

    def test_custom_fraction_and_seed_reproduced(self, tiny_dataset):
        path, _ = tiny_dataset
        val = evl.load_validation_split(path, eval_fraction=0.1, seed=7)
        expected = (
            load_from_disk(str(path)).train_test_split(test_size=0.1, seed=7)["test"]
        )
        assert val.to_list() == expected.to_list()

    def test_train_split_is_complement(self, tiny_dataset):
        """The scored rows must be disjoint from the training rows."""
        path, _ = tiny_dataset
        split = load_from_disk(str(path)).train_test_split(test_size=0.05, seed=42)
        val_ids = {tuple(r["input_ids"]) for r in evl.load_validation_split(path)}
        train_ids = {tuple(r["input_ids"]) for r in split["train"]}
        assert val_ids.isdisjoint(train_ids)

    def test_zero_fraction_raises(self, tiny_dataset):
        path, _ = tiny_dataset
        with pytest.raises(ValueError, match="eval_fraction"):
            evl.load_validation_split(path, eval_fraction=0.0)

    def test_small_dataset_raises(self, tmp_path):
        """run.py skips the split at <= 100 rows, so no validation exists."""
        rng = random.Random(0)
        path = save_dataset(tmp_path, [make_row(rng) for _ in range(100)])
        with pytest.raises(ValueError, match="100"):
            evl.load_validation_split(path)

    def test_just_above_threshold_splits(self, tmp_path):
        rng = random.Random(1)
        path = save_dataset(tmp_path, [make_row(rng) for _ in range(101)])
        val = evl.load_validation_split(path)
        expected = (
            load_from_disk(str(path)).train_test_split(test_size=0.05, seed=42)["test"]
        )
        assert val.to_list() == expected.to_list()


class TestCollate:
    def test_pads_like_trainer_collator(self):
        rows = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, -100], "attention_mask": [1, 1, 1]},
            {"input_ids": [4, 5], "labels": [-100, -100], "attention_mask": [1, 1]},
        ]
        batch = evl.collate_batch(rows, PAD_ID)
        assert batch["input_ids"].tolist() == [[1, 2, 3], [4, 5, PAD_ID]]
        assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
        assert batch["labels"].tolist() == [[1, 2, -100], [-100, -100, -100]]
        for tensor in batch.values():
            assert tensor.dtype == torch.long

    def test_single_row_left_untouched(self):
        row = make_row(random.Random(7))
        batch = evl.collate_batch([row], PAD_ID)
        assert batch["input_ids"].tolist() == [row["input_ids"]]
        assert batch["labels"].tolist() == [row["labels"]]
        assert batch["attention_mask"].tolist() == [row["attention_mask"]]


class TestChunkedCrossEntropy:
    def test_matches_direct_sum(self):
        gen = torch.Generator().manual_seed(0)
        logits = torch.randn(50, 8, generator=gen)
        labels = torch.randint(0, 8, (50,), generator=gen)
        labels[::3] = -100  # mask a third of positions
        loss_sum, count = evl.chunked_cross_entropy_sum(logits, labels, chunk_size=7)
        keep = labels != -100
        direct = F.cross_entropy(logits[keep], labels[keep], reduction="sum")
        assert loss_sum == pytest.approx(float(direct), rel=1e-6)
        assert count == int(keep.sum())

    def test_chunk_size_one_still_exact(self):
        gen = torch.Generator().manual_seed(1)
        logits = torch.randn(20, 5, generator=gen)
        labels = torch.randint(0, 5, (20,), generator=gen)
        labels[5:10] = -100
        loss_sum, count = evl.chunked_cross_entropy_sum(logits, labels, chunk_size=1)
        keep = labels != -100
        direct = F.cross_entropy(logits[keep], labels[keep], reduction="sum")
        assert loss_sum == pytest.approx(float(direct), rel=1e-6)
        assert count == int(keep.sum())

    def test_all_masked_returns_zero(self):
        logits = torch.randn(10, 4)
        labels = torch.full((10,), -100, dtype=torch.long)
        assert evl.chunked_cross_entropy_sum(logits, labels) == (0.0, 0)

    def test_rejects_bad_chunk_size(self):
        with pytest.raises(ValueError, match="chunk_size"):
            evl.chunked_cross_entropy_sum(torch.randn(4, 4), torch.zeros(4), chunk_size=0)


class TestEvaluateModel:
    def test_exact_token_weighted_loss(self, mock_model):
        rows = [make_row(random.Random(i)) for i in range(5)]
        stats = evl.evaluate_model(mock_model, rows, PAD_ID)
        exp_loss, exp_count = reference_stats(mock_model, rows)
        assert stats["loss"] == pytest.approx(exp_loss, rel=1e-6)
        assert stats["num_tokens"] == exp_count
        assert stats["num_examples"] == 5
        assert stats["num_batches"] == 5
        assert stats["perplexity"] == pytest.approx(math.exp(exp_loss), rel=1e-6)

    def test_batch_size_does_not_change_result(self, mock_model):
        rows = [make_row(random.Random(i)) for i in range(7)]
        solo = evl.evaluate_model(mock_model, rows, PAD_ID, batch_size=1)
        batched = evl.evaluate_model(mock_model, rows, PAD_ID, batch_size=3)
        all_at_once = evl.evaluate_model(mock_model, rows, PAD_ID, batch_size=7)
        assert batched["loss"] == pytest.approx(solo["loss"], rel=1e-6)
        assert all_at_once["loss"] == pytest.approx(solo["loss"], rel=1e-6)
        assert batched["num_batches"] == 3
        assert all_at_once["num_batches"] == 1

    def test_token_weighted_not_batch_weighted(self, mock_model):
        """A row with one scored token must not count as much as a full row."""
        rng = random.Random(99)
        row_a = make_row(rng, min_len=12, max_len=12)  # 11 scored tokens
        row_a["labels"] = list(row_a["input_ids"])  # nothing masked
        row_b = {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, -100],
                 "attention_mask": [1, 1, 1, 1]}  # exactly one scored token

        stats = evl.evaluate_model(mock_model, [row_a, row_b], PAD_ID, batch_size=2)
        ces_a = row_ce_list(mock_model, row_a)
        ces_b = row_ce_list(mock_model, row_b)

        token_weighted = (sum(ces_a) + sum(ces_b)) / (len(ces_a) + len(ces_b))
        batch_weighted = (sum(ces_a) / len(ces_a) + sum(ces_b) / len(ces_b)) / 2
        assert stats["loss"] == pytest.approx(token_weighted, rel=1e-6)
        assert stats["loss"] != pytest.approx(batch_weighted)
        assert stats["num_tokens"] == len(ces_a) + len(ces_b) == 12

    def test_causal_shift_alignment(self, mock_model):
        """labels[t] must be scored against logits[t-1] (position 0 dropped)."""
        ids = [2, 5, 9, 1]
        row = {
            "input_ids": ids,
            "labels": [-100, 7, 4, -100],  # scored: t=1 vs ids[0], t=2 vs ids[1]
            "attention_mask": [1, 1, 1, 1],
        }
        stats = evl.evaluate_model(mock_model, [row], PAD_ID)
        with torch.no_grad():
            ce_1 = float(F.cross_entropy(mock_model.table[ids[0]].unsqueeze(0),
                                         torch.tensor([7])))
            ce_2 = float(F.cross_entropy(mock_model.table[ids[1]].unsqueeze(0),
                                         torch.tensor([4])))
        assert stats["loss"] == pytest.approx((ce_1 + ce_2) / 2, rel=1e-6)
        assert stats["num_tokens"] == 2

    def test_unmasked_first_label_is_never_scored(self, mock_model):
        """A label at position 0 has no preceding logit; HF drops it too."""
        ids = [3, 3, 3]
        row = {"input_ids": ids, "labels": [3, -100, -100], "attention_mask": [1, 1, 1]}
        with pytest.raises(ValueError, match="unmasked"):
            evl.evaluate_model(mock_model, [row], PAD_ID)

    def test_no_autograd_graph_is_built(self, mock_model):
        grad_states: list[bool] = []
        orig_forward = mock_model.forward

        def spy_forward(*args, **kwargs):
            grad_states.append(torch.is_grad_enabled())
            return orig_forward(*args, **kwargs)

        mock_model.forward = spy_forward
        rows = [make_row(random.Random(5))]
        evl.evaluate_model(mock_model, rows, PAD_ID)
        assert grad_states == [False]
        assert mock_model.table.grad is None

    def test_all_masked_raises(self, mock_model):
        row = {"input_ids": [1, 2, 3], "labels": [-100, -100, -100],
               "attention_mask": [1, 1, 1]}
        with pytest.raises(ValueError, match="unmasked"):
            evl.evaluate_model(mock_model, [row], PAD_ID)

    def test_rejects_bad_batch_size(self, mock_model):
        with pytest.raises(ValueError, match="batch_size"):
            evl.evaluate_model(mock_model, [], PAD_ID, batch_size=0)

    def test_accepts_hf_dataset_rows(self, mock_model, tiny_dataset):
        path, _ = tiny_dataset
        val = evl.load_validation_split(path)
        stats = evl.evaluate_model(mock_model, val, PAD_ID)
        assert stats["num_examples"] == len(val) == 6
        exp_loss, exp_count = reference_stats(mock_model, list(val))
        assert stats["loss"] == pytest.approx(exp_loss, rel=1e-6)
        assert stats["num_tokens"] == exp_count


class TestPadTokenResolution:
    def test_explicit_override_wins(self):
        tok = types.SimpleNamespace(pad_token_id=4, eos_token_id=9)
        assert evl.resolve_pad_token_id(tok, 7) == 7

    def test_falls_back_to_eos(self):
        tok = types.SimpleNamespace(pad_token_id=None, eos_token_id=9)
        assert evl.resolve_pad_token_id(tok, None) == 9

    def test_uses_pad_when_set(self):
        tok = types.SimpleNamespace(pad_token_id=4, eos_token_id=9)
        assert evl.resolve_pad_token_id(tok, None) == 4

    def test_raises_when_neither_set(self):
        tok = types.SimpleNamespace(pad_token_id=None, eos_token_id=None)
        with pytest.raises(ValueError, match="pad_token_id"):
            evl.resolve_pad_token_id(tok, None)


class TestCliParser:
    def test_defaults_match_run_py(self):
        args = evl.build_arg_parser().parse_args([])
        assert args.model == "outputs/joyce-v1-merged"
        assert args.dataset == Path("data/tokenized")
        assert args.eval_fraction == 0.05
        assert args.seed == 42
        assert args.batch_size == 1
        assert args.chunk_size == 512
        assert args.fourbit is False
        assert args.dtype == "auto"
        assert args.adapter is None
        assert args.output is None

    def test_parses_overrides(self):
        args = evl.build_arg_parser().parse_args(
            [
                "--model", "matchcase/joyce",
                "--adapter", "outputs/joyce-v1",
                "--fourbit",
                "--batch-size", "2",
                "--dtype", "bf16",
            ]
        )
        assert args.model == "matchcase/joyce"
        assert args.adapter == "outputs/joyce-v1"
        assert args.fourbit is True
        assert args.batch_size == 2
        assert args.dtype == "bf16"


class TestSpawnMaterializePatchGuard:
    def test_version_guard_skips_modern_transformers(self, monkeypatch):
        import transformers
        import transformers.core_model_loading as cml

        from joyce import _transformers_patch as tp

        calls: list[str] = []

        def fake_spawn(pool, tensor, device, dtype, **kw):
            calls.append(str(device))
            return device

        monkeypatch.setattr(cml, "spawn_materialize", fake_spawn)
        monkeypatch.delattr(cml, tp._PATCH_FLAG, raising=False)
        monkeypatch.setattr(transformers, "__version__", "5.27.1")

        tp.patch_spawn_materialize()
        cml.spawn_materialize(None, None, "cuda:0", None)
        assert calls == ["cuda:0"]

    def test_version_guard_patches_older_transformers(self, monkeypatch):
        import transformers
        import transformers.core_model_loading as cml

        from joyce import _transformers_patch as tp

        calls: list[str] = []

        def fake_spawn(pool, tensor, device, dtype, **kw):
            calls.append(str(device))
            return device

        monkeypatch.setattr(cml, "spawn_materialize", fake_spawn)
        monkeypatch.delattr(cml, tp._PATCH_FLAG, raising=False)
        monkeypatch.setattr(transformers, "__version__", "5.2.0")

        tp.patch_spawn_materialize()
        cml.spawn_materialize(None, None, "cuda:0", None)
        assert calls == ["cpu"]
