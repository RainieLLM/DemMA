#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
inference_planner_chatbot_with_memory.py
----------------------------------
推理脚本（完整版：整合long/short memory + Chatbot模式）[1]
"""
import argparse
import json
import re
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "checkpoints/planner_true_multitask/best"
EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"
LONG_MEMORY_PATH = str(EXAMPLES_DIR / "memories_27_long.json")
SHORT_MEMORY_PATH = str(EXAMPLES_DIR / "weekly_schedule.jsonl")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run DemMA with example long- and short-term memories.")
    parser.add_argument("--model", default=MODEL_PATH, help="Local checkpoint directory.")
    parser.add_argument("--classifier", help="Local action classifier; defaults to MODEL/action_classifier.pt.")
    parser.add_argument("--patient-id", type=int, default=0, help="Patient ID to select from both memory files.")
    parser.add_argument("--long-memory", default=LONG_MEMORY_PATH, help="Long-term memory JSON array.")
    parser.add_argument("--short-memory", default=SHORT_MEMORY_PATH, help="Short-term schedule JSONL file.")
    parser.add_argument("--device", default="cuda", help="Torch device (default: cuda).")
    parser.add_argument("--interactive", action="store_true", help="Start an interactive conversation.")
    args = parser.parse_args(argv)
    if args.classifier is None:
        args.classifier = str(Path(args.model) / "action_classifier.pt")
    return args

ACTION_LABELS = {
    "movement": [
        "standing up", "stepping back", "freezing mid-step", "rubbing fingers",
        "fiddling with clothing", "touching forehead", "clenching fist", "slapping table",
        "shaking hands", "nodding", "shaking head", "lowering head", "looking around",
        "throwing objects", "pacing back and forth", "fidgeting", "gripping armrest tightly",
        "covering ears", "holding caregiver's hand", "pushing caregiver away"
    ],
    "facial_expression": [
        "avoiding eye contact", "staring blankly", "frowning", "smiling",
        "laughing", "vacant expression", "very surprised (wow)"
    ],
    "voice": [
        "sighing", "verbal hesitation (um / uh)", "murmuring / self-talk",
        "silence for several seconds", "crying", "repetitive words", "groaning in pain"
    ]
}

def build_action_vocab():
    vocab = {}
    idx_to_label = {}
    idx = 0
    for category, labels in ACTION_LABELS.items():
        for label in labels:
            key = f"{category}:{label}"
            vocab[key] = idx
            idx_to_label[idx] = (category, label)
            idx += 1
    return vocab, idx_to_label, idx

ACTION_VOCAB, IDX_TO_LABEL, NUM_ACTION_LABELS = build_action_vocab()

# ====== 加载患者记忆数据 ======
def load_patient_memory(patient_id: int,
                        long_memory_path: str,
                        short_memory_path: str) -> Dict:
    """
    加载患者的long-term和short-term记忆[1]

    Returns:
        {
            "long_term": {...},  # 远期记忆
            "short_term": {...}  # 近期记忆/日常安排
        }
    """
    print(f"📖 Loading patient {patient_id} memories...")

    # 加载long-term memory
    with open(long_memory_path, 'r', encoding='utf-8') as f:
        long_memories = json.load(f)

    long_mem = next((m for m in long_memories if m["id"] == patient_id), None)

    # 加载short-term memory (JSONL格式)
    short_mem = None
    with open(short_memory_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                mem = json.loads(line)
                if mem["id"] == patient_id:
                    short_mem = mem
                    break

    if long_mem:
        print(f"   ✅ Long-term: {len(long_mem.get('paragraphs', []))} memory topics")
    if short_mem:
        print(f"   ✅ Short-term: Daily schedule loaded")

    return {
        "long_term": long_mem,
        "short_term": short_mem
    }

# ====== 加载模型 ======
def load_model_with_classifier(model_path: str, classifier_path: str, device: str = "cuda"):
    if not Path(model_path).is_dir():
        raise FileNotFoundError(f"Local checkpoint directory not found: {model_path}. Download the model first and pass --model.")
    if not Path(classifier_path).is_file():
        raise FileNotFoundError(f"Action classifier not found: {classifier_path}.")
    print(f"📖 Loading model from {model_path}...")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float16,
        trust_remote_code=True,
        device_map=device,
        local_files_only=True
    )

    print(f"📖 Loading action classifier...")
    hidden_size = base_model.config.hidden_size

    action_classifier = nn.Sequential(
        nn.Linear(hidden_size, hidden_size),
        nn.LayerNorm(hidden_size),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(hidden_size, hidden_size // 2),
        nn.LayerNorm(hidden_size // 2),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(hidden_size // 2, NUM_ACTION_LABELS)
    )

    action_classifier.load_state_dict(torch.load(classifier_path, map_location=device))
    action_classifier = action_classifier.half().to(device)
    action_classifier.eval()
    base_model.eval()

    print(f"✅ Loaded on {device}")
    return tokenizer, base_model, action_classifier

# ====== 构造输入（整合memory内容）======
def build_inference_prompt(
        persona: str,
        icf_b126_profile: Dict[str, int],
        memory_profile: Dict[str, Any],
        patient_memories: Dict[str, Any],  # ✅ 具体记忆内容
        dialogue_history: List[Dict[str, str]],
        caregiver_utterance: str
) -> str:
    """构造推理输入（根据memory gate规则提供可访问记忆）[1]"""
    icf = icf_b126_profile
    mem = memory_profile

    prompt = f"""Patient: {persona}
ICF: E={icf['extraversion']}, A={icf['agreeableness']}, C={icf['conscientiousness']}, ES={icf['emotional_stability']}
Memory Deficit: {mem['deficit_type']}, Recent={'✓' if mem.get('has_recent_episodic') else '✗'}, Cues={'yes' if mem.get('benefits_from_cues') else 'no'}

"""

    # ✅ 根据memory_profile的gate规则提供记忆内容[1]
    prompt += "Accessible Memories:\n"

    # 远期记忆（根据has_remote_episodic gate）
    if mem.get('has_remote_episodic') and patient_memories.get('long_term'):
        long_mem = patient_memories['long_term']
        prompt += "Remote Memories (long-term accessible):\n"
        prompt += f"- Family: Spouse {long_mem.get('spouse', 'N/A')}, Children {', '.join(long_mem.get('children', []))}\n"

        # 选择前3个paragraph（避免prompt过长）
        paragraphs = long_mem.get('paragraphs', [])[:3]
        for p in paragraphs:
            prompt += f"- {p['topic']}: {p['text'][:120]}...\n"
    else:
        prompt += "Remote Memories: Not accessible\n"

    # 近期记忆（根据has_recent_episodic gate）
    if mem.get('has_recent_episodic') and patient_memories.get('short_term'):
        short_mem = patient_memories['short_term']
        prompt += f"\nRecent Memories (short-term accessible):\n"
        prompt += f"- Daily routine: {short_mem.get('text', '')[:200]}...\n"
    else:
        # ✅ AD-early: 近期记忆被gate阻断（encoding deficit）[1]
        prompt += "\nRecent Memories: Cannot access (encoding deficit blocks recent memory formation)\n"

    prompt += "\nHistory:\n"

    history = dialogue_history[-5:] if len(dialogue_history) > 5 else dialogue_history

    if history:
        for turn in history:
            utterance = turn['utterance']
            if turn['speaker'] == 'Patient':
                utterance = re.sub(r'\s*\[Movement:.*?\]\s*$', '', utterance)
                utterance = utterance.strip()
            prompt += f"{turn['speaker']}: {utterance}\n"
    else:
        prompt += "(First turn)\n"

    prompt += f"\nCaregiver: {caregiver_utterance}"

    prompt += """

Generate in this structure:
[PLAN]
Emotion: <emotion> (I=<intensity>)
Memory: <accessibility> | <deficit_type>
Intent: <response_intent>
Reason: <rationale>

[SPEAK]
<patient utterance>

[ACT]
(predicted by classifier)"""

    return prompt

# ====== 两步推理 ======
@torch.no_grad()
def generate_response(
        tokenizer,
        base_model,
        action_classifier,
        persona: str,
        icf_b126_profile: Dict,
        memory_profile: Dict,
        patient_memories: Dict,  # ✅ 具体记忆
        dialogue_history: List[Dict],
        caregiver_utterance: str,
        temperature: float = 0.5,
        max_new_tokens: int = 400
) -> Dict[str, Any]:
    """两步推理：生成+分类[1]"""

    user_content = build_inference_prompt(
        persona, icf_b126_profile, memory_profile,
        patient_memories,  # ✅ 传入记忆
        dialogue_history, caregiver_utterance
    )

    messages = [
        {"role": "system", "content": "You are a dementia patient planner."},
        {"role": "user", "content": user_content}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt").to(base_model.device)

    outputs = base_model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id
    )

    generated_ids = outputs[0]

    with torch.no_grad():
        attention_mask = (generated_ids != tokenizer.pad_token_id).long()

        full_outputs = base_model(
            input_ids=generated_ids.unsqueeze(0),
            attention_mask=attention_mask.unsqueeze(0),
            output_hidden_states=True,
            return_dict=True
        )

        hidden_states = full_outputs.hidden_states[-1]
        seq_length = attention_mask.sum().item() - 1

        special_tokens = {tokenizer.eos_token_id, tokenizer.pad_token_id}
        if hasattr(tokenizer, 'im_end_id'):
            special_tokens.add(tokenizer.im_end_id)

        actual_last_idx = seq_length
        for i in range(seq_length, max(0, seq_length - 10), -1):
            if generated_ids[i].item() not in special_tokens:
                actual_last_idx = i
                break

        last_valid_hidden = hidden_states[0, actual_last_idx, :]

        action_logits = action_classifier(last_valid_hidden.unsqueeze(0))
        action_probs = torch.sigmoid(action_logits).squeeze(0).cpu().numpy()

    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=False)

    m = re.search(r'<\|im_start\|>assistant\n(.*?)(?:<\|im_end\|>|$)', generated_text, re.DOTALL)
    if m:
        response_text = m.group(1).strip()
    else:
        response_text = generated_text.split("assistant")[-1].strip()

    parsed = parse_generated_text(response_text)
    parsed["actions"] = decode_action_predictions(action_probs, threshold=0.35)  # ✅ 阈值调整
    parsed["action_probs"] = action_probs.tolist()

    return parsed

# ====== 解析 ======
def parse_generated_text(text: str) -> Dict[str, Any]:
    result = {"planner": {}, "utterance": "", "raw_text": text}

    plan_match = re.search(r'\[PLAN\](.*?)(?:\[SPEAK\]|$)', text, re.DOTALL)
    if plan_match:
        result["planner"] = parse_planner_text(plan_match.group(1).strip())

    speak_match = re.search(r'\[SPEAK\](.*?)(?:\[ACT\]|$)', text, re.DOTALL)
    if speak_match:
        result["utterance"] = speak_match.group(1).strip()

    return result

def parse_planner_text(text: str) -> Dict:
    planner = {}

    if m := re.search(r'Emotion:\s*(\w+)\s*\(I=(\d+)\)', text):
        planner["emotion"] = m.group(1)
        planner["intensity"] = int(m.group(2))

    if m := re.search(r'Memory:\s*(\w+)\s*\|\s*([\w_]+)', text):
        planner["memory_accessibility"] = m.group(1)
        planner["deficit_type"] = m.group(2)

    if m := re.search(r'Intent:\s*(.+?)(?:\n|Reason:)', text):
        planner["intent"] = m.group(1).strip()

    if m := re.search(r'Reason:\s*(.+?)(?:\n\[|$)', text, re.DOTALL):
        planner["reason"] = m.group(1).strip()

    return planner

def decode_action_predictions(probs: np.ndarray, threshold: float = 0.35) -> Dict[str, List[str]]:
    """Per-category top-1"""
    res = {"movement": [], "facial_expression": [], "voice": []}

    for cat in ACTION_LABELS:
        indices = [i for i, (c, _) in IDX_TO_LABEL.items() if c == cat]
        best_idx = max(indices, key=lambda i: probs[i])
        best_prob = probs[best_idx]

        if best_prob >= threshold:
            _, label = IDX_TO_LABEL[best_idx]
            res[cat].append(label)

    return res

# ====== Chatbot类（整合memory）======
class DementiaPatientChatbot:
    """交互式Chatbot（完整版：整合long/short memory）[1]"""

    def __init__(self, model_path, classifier_path, patient_profile,
                 patient_id: int = 0,
                 long_memory_path: str = LONG_MEMORY_PATH,
                 short_memory_path: str = SHORT_MEMORY_PATH,
                 device="cuda"):
        self.tokenizer, self.base_model, self.action_classifier = load_model_with_classifier(
            model_path, classifier_path, device
        )
        self.patient_profile = patient_profile
        self.dialogue_history = []

        # ✅ 加载患者记忆数据[1]
        self.patient_memories = load_patient_memory(
            patient_id, long_memory_path, short_memory_path
        )

        patient_name = "Unknown"
        if self.patient_memories.get('long_term'):
            patient_name = self.patient_memories['long_term'].get('narrator_name', 'Unknown')

        print("\n" + "=" * 80)
        print(f"🧠 Dementia Patient Chatbot Initialized")
        print(f"   Patient: {patient_name} (ID: {patient_id})")
        print(f"   Persona: {patient_profile['persona']}")
        print(f"   Memory Deficit: {patient_profile['memory_profile']['deficit_type']}")
        print(f"   Memory Gate: Recent={'✓' if patient_profile['memory_profile']['has_recent_episodic'] else '✗'}, Remote={'✓' if patient_profile['memory_profile']['has_remote_episodic'] else '✗'}")
        print("=" * 80 + "\n")

    def chat(self, caregiver_utterance: str, temperature: float = 0.5) -> Dict[str, Any]:
        """处理一轮对话（根据memory gate规则生成）[1]"""
        result = generate_response(
            self.tokenizer, self.base_model, self.action_classifier,
            self.patient_profile["persona"],
            self.patient_profile["icf_b126_profile"],
            self.patient_profile["memory_profile"],
            self.patient_memories,  # ✅ 传入具体记忆
            self.dialogue_history,
            caregiver_utterance,
            temperature=temperature
        )

        # 自动更新历史
        self.dialogue_history.append({"speaker": "Caregiver", "utterance": caregiver_utterance})
        self.dialogue_history.append({"speaker": "Patient", "utterance": result["utterance"]})

        return result

    def reset(self):
        self.dialogue_history = []
        print("🔄 Dialogue history reset")

    def get_history(self):
        return self.dialogue_history

# ====== 交互式主函数 ======
def main_interactive(args):
    """交互式Chatbot模式（完整版）[1]"""

    # The profile defaults to AD-early; --patient-id selects the memory example.
    patient_profile = {
        "persona": "AD-early",
        "icf_b126_profile": {
            "extraversion": -1,
            "agreeableness": -1,
            "conscientiousness": -2,
            "emotional_stability": -2
        },
        "memory_profile": {
            "deficit_type": "encoding_deficit",
            "has_recent_episodic": False,  # ✅ 近期不可访问（encoding deficit）
            "has_remote_episodic": True,   # ✅ 远期可访问
            "benefits_from_cues": False
        }
    }

    chatbot = DementiaPatientChatbot(
        args.model,
        args.classifier,
        patient_profile,
        patient_id=args.patient_id,
        long_memory_path=args.long_memory,
        short_memory_path=args.short_memory,
        device=args.device
    )

    print("💬 Interactive Chatbot Mode")
    print("   Commands: /quit, /reset, /history")
    print("   Tip: Try asking about Linda, wedding, Chicago, or daily schedule")
    print("=" * 80 + "\n")

    while True:
        caregiver_input = input("\n🩺 Caregiver: ").strip()

        if caregiver_input == "/quit":
            print("👋 Goodbye!")
            break
        elif caregiver_input == "/reset":
            chatbot.reset()
            continue
        elif caregiver_input == "/history":
            print(json.dumps(chatbot.get_history(), indent=2, ensure_ascii=False))
            continue
        elif not caregiver_input:
            continue

        try:
            result = chatbot.chat(caregiver_input)

            # 打印结果
            print(f"\n🧠 [Planner]:")
            print(f"   Emotion: {result['planner'].get('emotion', 'N/A')} (I={result['planner'].get('intensity', 'N/A')})")
            print(f"   Memory: {result['planner'].get('memory_accessibility', 'N/A')} | {result['planner'].get('deficit_type', 'N/A')}")
            print(f"   Intent: {result['planner'].get('intent', 'N/A')}")

            if result['utterance']:
                print(f"\n👤 Patient: {result['utterance']}")
            else:
                print(f"\n⚠️  Patient: (EMPTY - generation truncated)")

            if any(result["actions"].values()):
                print(f"\n🎭 [Actions]:")
                for cat, labels in result["actions"].items():
                    if labels:
                        print(f"   {cat}: {', '.join(labels)}")

        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()

# ====== 单次测试 ======
def main_single(args):
    tokenizer, base_model, action_classifier = load_model_with_classifier(
        args.model, args.classifier, args.device
    )

    patient_profile = {
        "persona": "AD-early",
        "icf_b126_profile": {
            "extraversion": -1,
            "agreeableness": -1,
            "conscientiousness": -2,
            "emotional_stability": -2
        },
        "memory_profile": {
            "deficit_type": "encoding_deficit",
            "has_recent_episodic": False,
            "has_remote_episodic": True,
            "benefits_from_cues": False
        }
    }

    # ✅ 加载患者记忆
    patient_memories = load_patient_memory(args.patient_id, args.long_memory, args.short_memory)

    dialogue_history = [
        {"speaker": "Caregiver", "utterance": "Good morning. Did you have breakfast?"},
        {"speaker": "Patient", "utterance": "Um... I don't remember. Did I?"}
    ]

    caregiver_utterance = "Do you remember when you married Linda?"

    print("\n" + "=" * 80)
    print("🧠 Planner Inference (with memory gate)[1]")
    print("=" * 80)

    result = generate_response(
        tokenizer, base_model, action_classifier,
        patient_profile["persona"],
        patient_profile["icf_b126_profile"],
        patient_profile["memory_profile"],
        patient_memories,  # ✅ 传入记忆
        dialogue_history,
        caregiver_utterance
    )

    print("\n📊 Result:")
    print("=" * 80)
    print("\n🧠 Planner:")
    print(json.dumps(result["planner"], indent=2, ensure_ascii=False))
    print(f"\n💬 Utterance:\n   \"{result['utterance']}\"")
    print("\n🎭 Actions:")
    for cat, labels in result["actions"].items():
        if labels:
            print(f"   {cat}: {', '.join(labels)}")
    print("=" * 80)

def main(argv=None):
    args = parse_args(argv)
    if args.interactive:
        main_interactive(args)
    else:
        main_single(args)


if __name__ == "__main__":
    main()
