"""Chat with the DemMA checkpoint, with optional action predictions."""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path


MODEL_ID = "hulehule/DemMA-Planner-SFT"
DEFAULT_PATIENT = {
    "persona": "AD-early",
    "icf_b126_profile": {
        "extraversion": -1,
        "agreeableness": -1,
        "conscientiousness": -2,
        "emotional_stability": -2,
    },
    "memory_profile": {
        "deficit_type": "encoding_deficit",
        "has_recent_episodic": False,
        "has_remote_episodic": True,
        "benefits_from_cues": False,
    },
}

# Keep the label order used to train action_classifier.pt.
ACTION_LABELS = {
    "movement": [
        "standing up", "stepping back", "freezing mid-step", "rubbing fingers",
        "fiddling with clothing", "touching forehead", "clenching fist", "slapping table",
        "shaking hands", "nodding", "shaking head", "lowering head", "looking around",
        "throwing objects", "pacing back and forth", "fidgeting", "gripping armrest tightly",
        "covering ears", "holding caregiver's hand", "pushing caregiver away",
    ],
    "facial_expression": [
        "avoiding eye contact", "staring blankly", "frowning", "smiling",
        "laughing", "vacant expression", "very surprised (wow)",
    ],
    "voice": [
        "sighing", "verbal hesitation (um / uh)", "murmuring / self-talk",
        "silence for several seconds", "crying", "repetitive words", "groaning in pain",
    ],
}


@dataclass
class Reply:
    plan: str
    text: str
    actions: dict[str, list[str]] | None = None


def load_patient(path: Path | None) -> dict:
    patient = DEFAULT_PATIENT if path is None else json.loads(path.read_text())
    try:
        if not isinstance(patient["persona"], str) or not patient["persona"].strip():
            raise ValueError("persona must be a nonempty string")
        for key in DEFAULT_PATIENT["icf_b126_profile"]:
            if type(patient["icf_b126_profile"][key]) is not int:
                raise ValueError(f"icf_b126_profile.{key} must be an integer")
        memory = patient["memory_profile"]
        if not isinstance(memory["deficit_type"], str) or not memory["deficit_type"]:
            raise ValueError("memory_profile.deficit_type must be a nonempty string")
        for key in ("has_recent_episodic", "benefits_from_cues"):
            if type(memory[key]) is not bool:
                raise ValueError(f"memory_profile.{key} must be true or false")
    except (KeyError, TypeError) as error:
        raise ValueError("Patient JSON must include persona, icf_b126_profile and memory_profile") from error
    return patient


def build_prompt(patient: dict, history: list[dict], message: str) -> str:
    """Use the input format in the checkpoint's SFT script."""
    icf = patient["icf_b126_profile"]
    memory = patient["memory_profile"]
    prompt = (
        f"Patient: {patient['persona']}\n"
        f"ICF: E={icf['extraversion']}, A={icf['agreeableness']}, "
        f"C={icf['conscientiousness']}, ES={icf['emotional_stability']}\n"
        f"Memory: {memory['deficit_type']}, "
        f"Recent={'✓' if memory['has_recent_episodic'] else '✗'}, "
        f"Cues={'yes' if memory['benefits_from_cues'] else 'no'}\n\nHistory:\n"
    )
    if history:
        for turn in history[-5:]:
            utterance = turn["utterance"]
            if turn["speaker"] == "Patient":
                utterance = re.sub(r"\s*\[Movement:.*?\]\s*$", "", utterance).strip()
            prompt += f"{turn['speaker']}: {utterance}\n"
    else:
        prompt += "(First turn)\n"
    return prompt + f"\nCaregiver: {message}"


def parse_reply(text: str) -> Reply:
    # Qwen may emit a think block before the trained response sections.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        raise ValueError("The response ended before the patient reply. Try a larger --max-new-tokens.")
    plan = re.search(r"\[PLAN\](.*?)(?=\[SPEAK\]|$)", text, re.DOTALL)
    speech = re.search(r"\[SPEAK\](.*?)(?=\[ACT\]|$)", text, re.DOTALL)
    if speech is None or not speech.group(1).strip():
        raise ValueError("The model did not return a patient reply. Try again or increase --max-new-tokens.")
    return Reply(plan=plan.group(1).strip() if plan else "", text=speech.group(1).strip())


def load_classifier(model_source: str, hidden_size: int):
    import torch
    from huggingface_hub import hf_hub_download
    from torch import nn

    if Path(model_source).is_dir():
        path = Path(model_source) / "action_classifier.pt"
    else:
        path = hf_hub_download(model_source, "action_classifier.pt")
    classifier = nn.Sequential(
        nn.Linear(hidden_size, hidden_size),
        nn.LayerNorm(hidden_size),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(hidden_size, hidden_size // 2),
        nn.LayerNorm(hidden_size // 2),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(hidden_size // 2, sum(map(len, ACTION_LABELS.values()))),
    )
    classifier.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return classifier.eval()


def predict_actions(model, classifier, tokenizer, token_ids) -> dict[str, list[str]]:
    import torch

    attention_mask = token_ids.ne(tokenizer.pad_token_id)
    outputs = model(
        input_ids=token_ids.unsqueeze(0),
        attention_mask=attention_mask.unsqueeze(0),
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )
    # Match the original script's final non-padding, non-EOS token.
    last_index = int(attention_mask.sum()) - 1
    special = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    if getattr(tokenizer, "im_end_id", None) is not None:
        special.add(tokenizer.im_end_id)
    for index in range(last_index, max(0, last_index - 10), -1):
        if token_ids[index].item() not in special:
            last_index = index
            break
    hidden = outputs.hidden_states[-1][0, last_index]
    classifier.to(device=hidden.device, dtype=hidden.dtype)
    probabilities = torch.sigmoid(classifier(hidden.unsqueeze(0)))[0]
    actions = {}
    offset = 0
    for category, labels in ACTION_LABELS.items():
        values = probabilities[offset:offset + len(labels)]
        index = int(values.argmax())
        actions[category] = [labels[index]] if values[index].item() >= 0.5 else []
        offset += len(labels)
    return actions


class DemMAChat:
    def __init__(self, model, tokenizer, patient: dict, classifier=None):
        self.model = model
        self.tokenizer = tokenizer
        self.patient = patient
        self.classifier = classifier
        self.history = []

    @classmethod
    def from_pretrained(cls, model_source: str, patient: dict, actions=False, device="auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        target = torch.device(device)
        dtype = torch.float32 if target.type == "cpu" else torch.float16
        tokenizer = AutoTokenizer.from_pretrained(model_source)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_source, dtype=dtype).to(target).eval()
        classifier = load_classifier(model_source, model.config.hidden_size) if actions else None
        return cls(model, tokenizer, patient, classifier)

    def chat(self, message: str, max_new_tokens: int = 3200, temperature: float = 0.5) -> Reply:
        import torch

        if not message.strip():
            raise ValueError("Enter a message first.")
        messages = [
            {"role": "system", "content": "You are a dementia patient planner."},
            {"role": "user", "content": build_prompt(self.patient, self.history, message)},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )[0]
            text = self.tokenizer.decode(generated[inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            reply = parse_reply(text)
            if self.classifier is not None:
                reply.actions = predict_actions(self.model, self.classifier, self.tokenizer, generated)
        self.history.extend([
            {"speaker": "Caregiver", "utterance": message},
            {"speaker": "Patient", "utterance": reply.text},
        ])
        return reply


def print_reply(reply: Reply, show_plan: bool):
    if show_plan and reply.plan:
        print(f"\nPlan:\n{reply.plan}")
    print(f"\nPatient: {reply.text}")
    if reply.actions is not None:
        for category, labels in reply.actions.items():
            print(f"{category.replace('_', ' ').capitalize()}: {', '.join(labels) or '(none)'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face model ID or local model directory")
    parser.add_argument("--patient", type=Path, help="Patient profile JSON (default: AD-early)")
    parser.add_argument("--actions", action="store_true", help="Load the action classifier and predict behavior labels")
    parser.add_argument("--show-plan", action="store_true", help="Show the plan before each reply")
    parser.add_argument("--message", help="Send one message and exit")
    parser.add_argument("--device", default="auto", help="Device such as cuda, cuda:1, mps or cpu")
    parser.add_argument("--max-new-tokens", type=int, default=3200)
    parser.add_argument("--temperature", type=float, default=0.5)
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1 or not 0 < args.temperature < float("inf"):
        parser.error("--max-new-tokens and --temperature must be positive")
    if args.message is not None and not args.message.strip():
        parser.error("--message cannot be empty")
    try:
        patient = load_patient(args.patient)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Load {args.model}...")
    bot = DemMAChat.from_pretrained(args.model, patient, args.actions, args.device)
    if args.message is not None:
        print_reply(bot.chat(args.message, args.max_new_tokens, args.temperature), args.show_plan)
        return
    print(f"Patient: {patient['persona']}. Enter /reset for a new conversation or /quit to exit.")
    while True:
        try:
            message = input("\nCaregiver: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if message == "/quit":
            return
        if message == "/reset":
            bot.history.clear()
            print("Conversation reset.")
            continue
        if not message:
            continue
        try:
            print_reply(bot.chat(message, args.max_new_tokens, args.temperature), args.show_plan)
        except ValueError as error:
            print(f"No reply: {error}")


if __name__ == "__main__":
    main()
