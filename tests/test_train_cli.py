"""Regression checks for training CLI configuration without loading a model."""

import sys

import pytest

from demma import train_sft


def test_default_training_config(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_sft.py"])

    assert train_sft.parse_args() == train_sft.Config()


@pytest.mark.parametrize(
    ("flags", "fp16", "gradient_checkpointing"),
    [
        (["--no_fp16"], False, True),
        (["--no_gradient_checkpointing"], True, False),
        (["--no_fp16", "--no_gradient_checkpointing"], False, False),
    ],
)
def test_disable_training_features(monkeypatch, flags, fp16, gradient_checkpointing):
    monkeypatch.setattr(sys, "argv", ["train_sft.py", *flags])

    config = train_sft.parse_args()

    assert config.fp16 is fp16
    assert config.gradient_checkpointing is gradient_checkpointing


def test_training_options_are_preserved(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_sft.py",
            "--train_data_path", "data/example.jsonl",
            "--base_model", "local/checkpoint",
            "--output_dir", "runs/example",
            "--batch_size", "4",
            "--learning_rate", "0.0002",
            "--num_workers", "2",
            "--save_every_epoch",
            "--quiet_logs",
        ],
    )

    config = train_sft.parse_args()

    assert config.train_data_path == "data/example.jsonl"
    assert config.base_model == "local/checkpoint"
    assert config.output_dir == "runs/example"
    assert config.batch_size == 4
    assert config.learning_rate == 0.0002
    assert config.num_workers == 2
    assert config.save_every_epoch is True
    assert config.quiet_logs is True
    assert config.fp16 is True
    assert config.gradient_checkpointing is True


def test_help_exits_before_training(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["train_sft.py", "--help"])

    with pytest.raises(SystemExit) as error:
        train_sft.main()

    assert error.value.code == 0
    output = capsys.readouterr().out
    assert "--no_fp16" in output
    assert "--no_gradient_checkpointing" in output
