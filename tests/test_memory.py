"""Offline checks for memory examples and the local-checkpoint CLI."""

import json
from pathlib import Path

import pytest

from demma import inference_with_mem as memory


def test_default_examples_load_from_another_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = memory.parse_args([])

    assert Path(args.short_memory).name == "weekly_schedule.jsonl"
    loaded = memory.load_patient_memory(26, args.long_memory, args.short_memory)

    assert loaded["long_term"]["id"] == 26
    assert loaded["short_term"]["id"] == 26


def test_classifier_defaults_to_selected_checkpoint():
    args = memory.parse_args(["--model", "custom/checkpoint"])
    assert args.classifier == str(Path("custom/checkpoint/action_classifier.pt"))


@pytest.mark.parametrize("interactive", [False, True])
def test_cli_dispatches_options(interactive, monkeypatch):
    calls = []
    monkeypatch.setattr(memory, "main_single", lambda args: calls.append((False, args)))
    monkeypatch.setattr(memory, "main_interactive", lambda args: calls.append((True, args)))
    argv = [
        "--model", "checkpoint", "--classifier", "heads/custom.pt",
        "--patient-id", "7", "--long-memory", "long.json",
        "--short-memory", "schedule.jsonl", "--device", "cpu",
    ]
    if interactive:
        argv.append("--interactive")

    memory.main(argv)

    selected_mode, args = calls.pop()
    assert selected_mode is interactive
    assert (args.model, args.classifier, args.patient_id, args.device) == (
        "checkpoint", "heads/custom.pt", 7, "cpu",
    )
    assert (args.long_memory, args.short_memory) == ("long.json", "schedule.jsonl")


def test_single_run_uses_selected_memory_records(tmp_path, monkeypatch):
    long_path = tmp_path / "long.json"
    short_path = tmp_path / "schedule.jsonl"
    long_record = {"id": 7, "paragraphs": [{"topic": "school", "text": "A memory"}]}
    short_record = {"id": 7, "text": "Lunch at noon"}
    long_path.write_text(json.dumps([{"id": 0}, long_record]), encoding="utf-8")
    short_path.write_text(
        json.dumps({"id": 0, "text": "Another schedule"}) + "\n\n"
        + json.dumps(short_record) + "\n",
        encoding="utf-8",
    )
    loaded_models = []
    generated = []

    def fake_load(*args):
        loaded_models.append(args)
        return "tokenizer", "model", "classifier"

    def fake_generate(*args):
        generated.append(args)
        return {"planner": {}, "utterance": "Hello", "actions": {}}

    monkeypatch.setattr(memory, "load_model_with_classifier", fake_load)
    monkeypatch.setattr(memory, "generate_response", fake_generate)
    memory.main([
        "--model", "checkpoint", "--patient-id", "7", "--device", "cpu",
        "--long-memory", str(long_path), "--short-memory", str(short_path),
    ])

    assert loaded_models == [("checkpoint", "checkpoint/action_classifier.pt", "cpu")]
    assert generated[0][6] == {"long_term": long_record, "short_term": short_record}


def test_interactive_run_passes_selected_paths(tmp_path, monkeypatch):
    calls = []

    def fake_chatbot(*args, **kwargs):
        calls.append((args, kwargs))
        return object()

    monkeypatch.setattr(memory, "DementiaPatientChatbot", fake_chatbot)
    monkeypatch.setattr("builtins.input", lambda _: "/quit")
    memory.main([
        "--interactive", "--model", "checkpoint", "--classifier", "custom.pt",
        "--patient-id", "7", "--long-memory", "long.json",
        "--short-memory", "short.jsonl", "--device", "cpu",
    ])

    args, kwargs = calls.pop()
    assert args[:2] == ("checkpoint", "custom.pt")
    assert kwargs == {
        "patient_id": 7, "long_memory_path": "long.json",
        "short_memory_path": "short.jsonl", "device": "cpu",
    }


def test_missing_local_checkpoint_fails_before_hub_loading(tmp_path, monkeypatch):
    def unexpected_load(*args, **kwargs):
        pytest.fail("Missing local checkpoint must not be treated as a Hub model ID")

    monkeypatch.setattr(memory.AutoTokenizer, "from_pretrained", unexpected_load)
    with pytest.raises(FileNotFoundError, match="Local checkpoint directory not found"):
        memory.load_model_with_classifier(str(tmp_path / "missing"), "classifier.pt")


def test_missing_classifier_fails_before_model_loading(tmp_path, monkeypatch):
    def unexpected_load(*args, **kwargs):
        pytest.fail("The classifier path must be checked before loading large weights")

    monkeypatch.setattr(memory.AutoTokenizer, "from_pretrained", unexpected_load)
    with pytest.raises(FileNotFoundError, match="Action classifier not found"):
        memory.load_model_with_classifier(str(tmp_path), str(tmp_path / "missing.pt"))


def test_help_does_not_load_a_model(monkeypatch, capsys):
    def unexpected_load(*args, **kwargs):
        pytest.fail("--help must not load a model")

    monkeypatch.setattr(memory, "load_model_with_classifier", unexpected_load)
    with pytest.raises(SystemExit) as result:
        memory.main(["--help"])

    assert result.value.code == 0
    assert "--short-memory" in capsys.readouterr().out
