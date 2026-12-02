"""Offline checks for the chat entry point and optional action head."""

import copy
import json
from pathlib import Path
import sys

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chat


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """Save real local Transformers artifacts, including the legacy head format."""
    directory = tmp_path_factory.mktemp("qwen")
    words = [
        "[UNK]", "[PAD]", "[EOS]", "[BOS]", "Hello", "[PLAN]", "Emotion:",
        "calm", "[SPEAK]", "Yes,", "please.", "[ACT]", "ignored",
    ]
    backend = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="[EOS]",
        bos_token="[BOS]",
        model_input_names=["input_ids", "attention_mask"],
    )
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}"
    )
    tokenizer.save_pretrained(directory)
    config = Qwen3Config(
        vocab_size=len(words), hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=512,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    Qwen3ForCausalLM(config).save_pretrained(directory)

    # These tensor names and dimensions are the published classifier's format.
    weights = {
        "0.weight": torch.zeros(32, 32), "0.bias": torch.zeros(32),
        "1.weight": torch.ones(32), "1.bias": torch.zeros(32),
        "4.weight": torch.zeros(16, 32), "4.bias": torch.zeros(16),
        "5.weight": torch.ones(16), "5.bias": torch.zeros(16),
        "8.weight": torch.zeros(34, 16), "8.bias": torch.full((34,), -20.0),
    }
    weights["8.bias"][9] = 20.0   # movement: nodding
    weights["8.bias"][23] = 20.0  # facial_expression: smiling
    torch.save(weights, directory / "action_classifier.pt")
    return directory


def fixed_generation(bot, text, monkeypatch):
    calls = []
    reply_ids = bot.tokenizer.encode(text, add_special_tokens=False) + [bot.tokenizer.eos_token_id]

    def generate(**kwargs):
        calls.append({key: value for key, value in kwargs.items() if not isinstance(value, torch.Tensor)})
        suffix = torch.tensor([reply_ids], device=kwargs["input_ids"].device)
        return torch.cat([kwargs["input_ids"], suffix], dim=1)

    monkeypatch.setattr(bot.model, "generate", generate)
    return calls


def test_local_qwen_can_generate_without_classifier(checkpoint, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Text mode must not fetch or load an action classifier")

    monkeypatch.setattr(chat, "load_classifier", forbidden)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", forbidden)
    bot = chat.DemMAChat.from_pretrained(str(checkpoint), chat.load_patient(None), device="cpu")
    assert bot.classifier is None
    assert isinstance(bot.model, Qwen3ForCausalLM)
    inputs = bot.tokenizer("Hello", return_tensors="pt")
    with torch.inference_mode():
        result = bot.model.generate(**inputs, max_new_tokens=2, min_new_tokens=2, do_sample=False)
    assert result.shape == (1, inputs.input_ids.shape[1] + 2)


def test_actions_only_add_the_classifier_forward(checkpoint, monkeypatch):
    generation_calls = []
    for actions in (False, True):
        bot = chat.DemMAChat.from_pretrained(
            str(checkpoint), chat.load_patient(None), actions=actions, device="cpu"
        )
        calls = fixed_generation(bot, "[PLAN] Emotion: calm [SPEAK] Yes, please. [ACT] ignored", monkeypatch)
        forward_calls = []
        handle = bot.model.register_forward_pre_hook(lambda *args: forward_calls.append(1))
        try:
            reply = bot.chat("Would you like tea?", max_new_tokens=25, temperature=0.7)
        finally:
            handle.remove()
        generation_calls.append(calls)
        assert reply.text == "Yes, please."
        assert reply.plan == "Emotion: calm"
        assert len(forward_calls) == int(actions)
        assert reply.actions == (
            {"movement": ["nodding"], "facial_expression": ["smiling"], "voice": []}
            if actions else None
        )
        assert bot.history == [
            {"speaker": "Caregiver", "utterance": "Would you like tea?"},
            {"speaker": "Patient", "utterance": "Yes, please."},
        ]
    assert generation_calls[0] == generation_calls[1]
    assert generation_calls[0][0]["max_new_tokens"] == 25
    assert generation_calls[0][0]["temperature"] == 0.7


def test_incomplete_reply_does_not_change_history(checkpoint, monkeypatch):
    bot = chat.DemMAChat.from_pretrained(str(checkpoint), chat.load_patient(None), device="cpu")
    bot.history = [{"speaker": "Caregiver", "utterance": "Hello"}]
    before = copy.deepcopy(bot.history)
    fixed_generation(bot, "[PLAN] Emotion: calm", monkeypatch)
    with pytest.raises(ValueError, match="patient reply"):
        bot.chat("Would you like tea?")
    assert bot.history == before


def test_prompt_keeps_the_training_format_and_last_five_turns():
    history = [
        {"speaker": "Caregiver", "utterance": "discard this turn"},
        {"speaker": "Patient", "utterance": "One [Movement: nodding]"},
        {"speaker": "Caregiver", "utterance": "Two"},
        {"speaker": "Patient", "utterance": "Three"},
        {"speaker": "Caregiver", "utterance": "Four"},
        {"speaker": "Patient", "utterance": "Five"},
    ]
    assert chat.build_prompt(chat.load_patient(None), history, "Tea?") == (
        "Patient: AD-early\n"
        "ICF: E=-1, A=-1, C=-2, ES=-2\n"
        "Memory: encoding_deficit, Recent=✗, Cues=no\n\n"
        "History:\nPatient: One\nCaregiver: Two\nPatient: Three\n"
        "Caregiver: Four\nPatient: Five\n\nCaregiver: Tea?"
    )
    assert "History:\n(First turn)\n\nCaregiver: Tea?" in chat.build_prompt(chat.load_patient(None), [], "Tea?")
    assert history[1]["utterance"] == "One [Movement: nodding]"


def test_parser_skips_thought_and_action_text():
    reply = chat.parse_reply(
        "<think>[SPEAK] do not show this</think>\n"
        "[PLAN]\nEmotion: calm\n[SPEAK]\nYes, please.\n[ACT]\nmovement: nodding"
    )
    assert reply == chat.Reply(plan="Emotion: calm", text="Yes, please.")
    with pytest.raises(ValueError, match="ended before"):
        chat.parse_reply("<think>[SPEAK] this is still a thought")


def test_custom_patient_profile(tmp_path):
    patient = copy.deepcopy(chat.DEFAULT_PATIENT)
    patient["persona"] = "custom"
    patient["memory_profile"]["has_recent_episodic"] = True
    patient["memory_profile"]["benefits_from_cues"] = True
    path = tmp_path / "patient.json"
    path.write_text(json.dumps(patient))
    loaded = chat.load_patient(path)
    assert loaded == patient
    assert "Patient: custom" in chat.build_prompt(loaded, [], "Hello")
    assert "Recent=✓, Cues=yes" in chat.build_prompt(loaded, [], "Hello")


@pytest.mark.parametrize("bad_profile", [
    {}, [], {"persona": ""},
    {**chat.DEFAULT_PATIENT, "icf_b126_profile": {"extraversion": True}},
    {**chat.DEFAULT_PATIENT, "memory_profile": {"deficit_type": "encoding_deficit", "has_recent_episodic": "false"}},
])
def test_invalid_patient_profile_is_rejected(tmp_path, bad_profile):
    path = tmp_path / "patient.json"
    path.write_text(json.dumps(bad_profile))
    with pytest.raises(ValueError):
        chat.load_patient(path)


def test_invalid_patient_json_is_rejected(tmp_path):
    path = tmp_path / "patient.json"
    path.write_text("{not json}")
    with pytest.raises(ValueError):
        chat.load_patient(path)
