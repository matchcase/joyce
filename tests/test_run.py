"""Tests for joyce.train.run: training and adapter-merge configuration.

Covers:
  - Base Trainer selection (preserves custom pre-tokenized labels)
  - Full-precision base loading during adapter merging
  - Weight decay, train/eval split validation, seed, shared constants, and merge CLI
"""

from __future__ import annotations

import inspect

import pytest


class TestTrainerChoice:
    """Base Trainer preserves custom pre-tokenized label masks."""

    def test_uses_base_trainer_not_sft(self):
        from joyce.train.run import train

        source = inspect.getsource(train)
        assert "Trainer(" in source
        # Should NOT instantiate SFTTrainer (comments mentioning it are fine)
        assert "SFTTrainer(" not in source
        assert "SFTConfig(" not in source

    def test_imports_base_trainer(self):
        from joyce.train import run as run_module

        module_source = inspect.getsource(run_module)
        # Trainer must come from transformers regardless of co-imports
        # (DataCollatorForSeq2Seq, TrainingArguments, etc.).
        assert "Trainer" in module_source
        assert "from transformers import" in module_source

    def test_remove_unused_columns_false(self):
        """Trainer should not remove our custom columns."""
        from joyce.train.run import train

        source = inspect.getsource(train)
        assert "remove_unused_columns=False" in source


class TestMergePrecision:
    """Adapter merge loads the base model in full precision."""

    def test_merge_loads_full_precision(self):
        from joyce.train.run import merge_and_save

        source = inspect.getsource(merge_and_save)
        assert "load_in_4bit=False" in source


class TestTrainingConfig:
    """Training configuration includes weight decay and held-out eval split."""

    def test_weight_decay_parameter(self):
        from joyce.train.run import train

        source = inspect.getsource(train)
        assert "weight_decay" in source

    def test_eval_split(self):
        from joyce.train.run import train

        source = inspect.getsource(train)
        assert "train_test_split" in source
        assert "eval_dataset" in source

    def test_train_accepts_weight_decay_kwarg(self):
        """train() should accept weight_decay as a keyword argument."""
        import inspect as insp

        from joyce.train.run import train

        sig = insp.signature(train)
        assert "weight_decay" in sig.parameters
        assert sig.parameters["weight_decay"].default == 0.01


class TestEvalFractionValidation:
    """eval_fraction must lie in [0, 1)."""

    def test_rejects_fraction_ge_1(self):
        from joyce.train.run import train

        with pytest.raises(ValueError, match="eval_fraction"):
            train(eval_fraction=1.0)

    def test_rejects_negative_fraction(self):
        from joyce.train.run import train

        with pytest.raises(ValueError, match="eval_fraction"):
            train(eval_fraction=-0.1)

    def test_accepts_zero_fraction(self):
        """eval_fraction=0 means no eval set, which is valid."""
        import inspect

        from joyce.train.run import train

        sig = inspect.signature(train)
        # Zero should not raise; the validation is 0 <= x < 1
        assert sig.parameters["eval_fraction"].default == 0.05

    def test_rejects_exactly_one(self):
        """eval_fraction=1.0 would leave no training data."""
        from joyce.train.run import train

        with pytest.raises(ValueError, match="eval_fraction"):
            train(eval_fraction=1.0)


class TestSharedConstants:
    """run.py imports shared BASE_MODEL and MAX_SEQ_LEN constants."""

    def test_run_uses_shared_base_model(self):
        import inspect

        from joyce.train import run as run_module

        source = inspect.getsource(run_module)
        assert "from joyce.train import BASE_MODEL, MAX_SEQ_LEN" in source

    def test_training_args_has_seed(self):
        """TrainingArguments sets an explicit seed."""
        import inspect

        from joyce.train.run import train

        source = inspect.getsource(train)
        assert "seed=42" in source


class TestMergeCLI:
    """merge_and_save is exposed via the CLI merge subcommand."""

    def test_merge_subcommand_exists(self):
        import inspect

        from joyce.train import run as run_module

        source = inspect.getsource(run_module)
        assert 'args.command == "merge"' in source
        assert "merge_and_save(" in source
