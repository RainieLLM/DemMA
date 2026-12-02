#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
L_total = w_p * L_planner + w_u * L_utterance + w_a * L_action [1]
"""
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime

import bitsandbytes as bnb
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_cosine_schedule_with_warmup,
    set_seed
)
from tqdm import tqdm
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

@dataclass
class Config:
    train_data_path: str = "DemMa_planner_labeled_dialogue_corpus.jsonl"
    val_split: float = 0.15
    base_model: str = "Qwen/Qwen3-8B"
    output_dir: str = "checkpoints/planner_true_multitask"
    batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 5e-6
    num_epochs: int = 5
    max_length: int = 1536
    warmup_ratio: float = 0.15
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    weight_planner: float = 0.35
    weight_utterance: float = 0.45
    weight_action: float = 0.20
    dropout: float = 0.1
    label_smoothing: float = 0.1
    seed: int = 42
    logging_steps: int = 5
    early_stopping_patience: int = 3
    fp16: bool = True
    gradient_checkpointing: bool = True

config = Config()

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
    idx = 0
    for category, labels in ACTION_LABELS.items():
        for label in labels:
            vocab[f"{category}:{label}"] = idx
            idx += 1
    return vocab, idx

ACTION_VOCAB, NUM_ACTION_LABELS = build_action_vocab()

PLAN_START = "[PLAN]"
SPEAK_START = "[SPEAK]"
ACT_START = "[ACT]"

class TrueMultiTaskDataset(Dataset):
    def __init__(self, data_path: str, tokenizer, max_length: int = 1536):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = []

        print(f"📖 Loading {data_path}...")
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.data.append(json.loads(line))
        print(f"✅ Loaded {len(self.data)} samples")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        messages = [
            {"role": "system", "content": "You are a dementia patient planner."},
            {"role": "user", "content": self._build_input(sample)},
            {"role": "assistant", "content": self._build_output(sample)}
        ]

        full_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

        if idx == 0:
            print("=" * 80)
            print("🔍 FIRST SAMPLE DEBUG")
            print("=" * 80)
            print(f"\n==== FULL TEXT (first 1000 chars) ====")
            print(full_text[:1000])
            print("\n...(truncated)")

        # Tokenize
        encoding = self.tokenizer(
            full_text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        planner_mask, utterance_mask, full_mask = self._create_segment_masks(
            full_text, input_ids
        )

        if idx == 0:
            print(f"\n==== MASK STATISTICS ====")
            print(f"Total tokens: {attention_mask.sum().item()}")
            print(f"Planner mask: {planner_mask.sum().item()} tokens")
            print(f"Utterance mask: {utterance_mask.sum().item()} tokens")
            print("=" * 80 + "\n")

        action_labels = self._extract_action_labels(sample)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "planner_mask": planner_mask,
            "utterance_mask": utterance_mask,
            "full_mask": full_mask,
            "action_labels": torch.tensor(action_labels, dtype=torch.float),
            "persona": sample["persona"]
        }

    def _build_input(self, sample: Dict) -> str:
        icf = sample["icf_b126_profile"]
        mem = sample["memory_profile"]

        prompt = f"""Patient: {sample['persona']}
ICF: E={icf['extraversion']}, A={icf['agreeableness']}, C={icf['conscientiousness']}, ES={icf['emotional_stability']}
Memory: {mem['deficit_type']}, Recent={'✓' if mem['has_recent_episodic'] else '✗'}, Cues={'yes' if mem['benefits_from_cues'] else 'no'}

History:
"""
        history = sample["dialogue_history"][-5:]
        if history:
            for t in history:
                utterance = t['utterance']
                if t['speaker'] == 'Patient':
                    utterance = re.sub(r'\s*\[Movement:.*?\]\s*$', '', utterance)
                    utterance = utterance.strip()
                prompt += f"{t['speaker']}: {utterance}\n"
        else:
            prompt += "(First turn)\n"

        prompt += f"\nCaregiver: {sample['caregiver_utterance']}"
        return prompt

    def _build_output(self, sample: Dict) -> str:
        planner = sample["planner_rationale"]
        utterance = sample["patient_utterance"]
        actions = sample["actions"]

        output = f"""{PLAN_START}
Emotion: {planner['step4_emotion_prediction']['emotion']} (I={planner['step4_emotion_prediction']['intensity']})
Memory: {planner['step3_memory_query']['accessibility']} | {planner['step3_memory_query']['deficit_type']}
Intent: {planner['step5_action_plan']['response_intent']}
Reason: {planner['step4_emotion_prediction']['icf_b126_rationale'][:120]}

{SPEAK_START}
{utterance}

{ACT_START}
"""
        for cat in ["movement", "facial_expression", "voice"]:
            lbls = actions.get(cat, [])
            if lbls:
                output += f"{cat}: {', '.join(lbls)}\n"

        return output.strip()

    def _create_segment_masks(self, full_text: str, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc = self.tokenizer(
            full_text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_offsets_mapping=True
        )
        offsets = enc["offset_mapping"]

        seq_len = input_ids.size(0)
        planner_mask = torch.zeros(seq_len, dtype=torch.long)
        utterance_mask = torch.zeros(seq_len, dtype=torch.long)
        full_mask = torch.zeros(seq_len, dtype=torch.long)

        m = re.search(r'<\|im_start\|>assistant\n', full_text)
        if not m:
            return planner_mask, utterance_mask, full_mask

        assistant_start_char = m.end()

        plan_char = full_text.find(PLAN_START, assistant_start_char)
        speak_char = full_text.find(SPEAK_START, assistant_start_char)
        act_char = full_text.find(ACT_START, assistant_start_char)

        if plan_char == -1 or speak_char == -1:
            return planner_mask, utterance_mask, full_mask

        if act_char == -1:
            act_char = 10**9

        for i, (s, e) in enumerate(offsets):
            if s == 0 and e == 0 and i > 0:
                continue

            if s >= assistant_start_char:
                full_mask[i] = 1

            if plan_char <= s < speak_char:
                planner_mask[i] = 1

            if speak_char <= s < act_char:
                utterance_mask[i] = 1

        return planner_mask, utterance_mask, full_mask

    def _extract_action_labels(self, sample: Dict) -> List[float]:
        vector = [0.0] * NUM_ACTION_LABELS
        actions = sample["actions"]
        for category, labels in actions.items():
            for label in labels:
                key = f"{category}:{label}"
                if key in ACTION_VOCAB:
                    vector[ACTION_VOCAB[key]] = 1.0
        return vector

class TrueMultiTaskModel(nn.Module):
    def __init__(self, base_model_name: str, num_action_labels: int):
        super().__init__()

        attn_implementation = "eager"
        if config.fp16:
            try:
                import flash_attn
                attn_implementation = "flash_attention_2"
                print("⚡ Flash Attention 2 detected")
            except ImportError:
                print("⚠️  Flash Attention 2 not available, using eager mode")

        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            dtype=torch.float16 if config.fp16 else torch.float32,
            trust_remote_code=True,
            attn_implementation=attn_implementation
        )

        hidden_size = self.base_model.config.hidden_size
        self.action_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden_size // 2, num_action_labels)
        )

        if config.fp16:
            self.action_classifier = self.action_classifier.half()

        if config.gradient_checkpointing:
            self.base_model.gradient_checkpointing_enable()

    def forward(self, input_ids, attention_mask, planner_mask, utterance_mask, full_mask):
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True
        )

        logits = outputs.logits
        hidden_states = outputs.hidden_states[-1]

        batch_size = input_ids.size(0)
        seq_lengths = attention_mask.sum(dim=1) - 1
        action_features = hidden_states[torch.arange(batch_size), seq_lengths]
        action_logits = self.action_classifier(action_features)

        return logits, action_logits

class TrueMultiTaskLoss(nn.Module):
    def __init__(self, w_planner: float, w_utterance: float, w_action: float,
                 label_smoothing: float = 0.0, vocab_size: int = 151936):
        super().__init__()
        self.w_p = w_planner
        self.w_u = w_utterance
        self.w_a = w_action

        self.planner_criterion = nn.CrossEntropyLoss(
            ignore_index=-100,
            label_smoothing=label_smoothing,
            reduction='mean'
        )

        self.utterance_criterion = nn.CrossEntropyLoss(
            ignore_index=-100,
            label_smoothing=label_smoothing,
            reduction='mean'
        )

        self.action_criterion = nn.BCEWithLogitsLoss(reduction='none')

        print(f"📊 True Multi-Task Loss:")
        print(f"   w_p={w_planner}, w_u={w_utterance}, w_a={w_action}, label_smoothing={label_smoothing}")

    def forward(self, logits, input_ids, planner_mask, utterance_mask, action_logits, action_labels):
        batch_size, seq_len, vocab_size = logits.shape

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        shift_planner_mask = planner_mask[:, 1:].contiguous()
        shift_utterance_mask = utterance_mask[:, 1:].contiguous()

        planner_labels = shift_labels.clone()
        planner_labels[shift_planner_mask == 0] = -100

        if (planner_labels != -100).any():
            planner_logits_flat = shift_logits.view(-1, vocab_size).float()  # ✅ FP32
            planner_labels_flat = planner_labels.view(-1)
            loss_planner = self.planner_criterion(planner_logits_flat, planner_labels_flat)
        else:
            loss_planner = torch.tensor(0.0, device=logits.device, dtype=torch.float32)

        utterance_labels = shift_labels.clone()
        utterance_labels[shift_utterance_mask == 0] = -100

        if (utterance_labels != -100).any():
            utterance_logits_flat = shift_logits.view(-1, vocab_size).float()  # ✅ FP32
            utterance_labels_flat = utterance_labels.view(-1)
            loss_utterance = self.utterance_criterion(utterance_logits_flat, utterance_labels_flat)
        else:
            loss_utterance = torch.tensor(0.0, device=logits.device, dtype=torch.float32)

        bce_loss = self.action_criterion(action_logits.float(), action_labels)
        probs = torch.sigmoid(action_logits.float())
        pt = action_labels * probs + (1 - action_labels) * (1 - probs)
        focal_weight = (1 - pt) ** 2
        loss_action = (bce_loss * focal_weight).mean()

        total_loss = self.w_p * loss_planner + self.w_u * loss_utterance + self.w_a * loss_action

        return total_loss, {
            "loss_planner": loss_planner.item(),
            "loss_utterance": loss_utterance.item(),
            "loss_action": loss_action.item(),
            "total_loss": total_loss.item()
        }

class Metrics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.total = 0.0
        self.planner = 0.0
        self.utterance = 0.0
        self.action = 0.0
        self.count = 0
        self.action_preds = []
        self.action_targets = []

    def update(self, losses: Dict, action_logits: torch.Tensor, action_targets: torch.Tensor):
        self.total += losses["total_loss"]
        self.planner += losses["loss_planner"]
        self.utterance += losses["loss_utterance"]
        self.action += losses["loss_action"]
        self.count += 1

        probs = torch.sigmoid(action_logits)
        self.action_preds.append(probs.detach().cpu())
        self.action_targets.append(action_targets.detach().cpu())

    def compute(self) -> Dict:
        n = max(self.count, 1)
        metrics = {
            "loss": self.total / n,
            "loss_planner": self.planner / n,
            "loss_utterance": self.utterance / n,
            "loss_action": self.action / n
        }

        if self.action_preds:
            preds = torch.cat(self.action_preds, dim=0).numpy()
            targets = torch.cat(self.action_targets, dim=0).numpy()
            preds_binary = (preds > 0.5).astype(int)

            metrics["action_f1"] = f1_score(targets, preds_binary, average="micro", zero_division=0)
            metrics["action_precision"] = precision_score(targets, preds_binary, average="micro", zero_division=0)
            metrics["action_recall"] = recall_score(targets, preds_binary, average="micro", zero_division=0)

        return metrics

def train_epoch(model, loader, optimizer, scheduler, loss_fn, device, epoch):
    model.train()
    metrics = Metrics()
    optimizer.zero_grad()

    pbar = tqdm(loader, desc=f"Epoch {epoch}")

    for step, batch in enumerate(pbar):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        planner_mask = batch["planner_mask"].to(device)
        utterance_mask = batch["utterance_mask"].to(device)
        full_mask = batch["full_mask"].to(device)
        action_labels = batch["action_labels"].to(device)

        logits, action_logits = model(
            input_ids, attention_mask, planner_mask, utterance_mask, full_mask
        )

        loss, loss_dict = loss_fn(
            logits, input_ids, planner_mask, utterance_mask, action_logits, action_labels
        )

        loss = loss / config.gradient_accumulation_steps
        loss.backward()

        if (step + 1) % config.gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        metrics.update(loss_dict, action_logits, action_labels)

        if (step + 1) % config.logging_steps == 0:
            m = metrics.compute()
            pbar.set_postfix({
                "L": f"{m['loss']:.3f}",
                "Lp": f"{m['loss_planner']:.3f}",
                "Lu": f"{m['loss_utterance']:.3f}",
                "La": f"{m['loss_action']:.3f}",
                "F1": f"{m.get('action_f1', 0):.3f}"
            })

    return metrics.compute()

@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    metrics = Metrics()

    for batch in tqdm(loader, desc="Eval"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        planner_mask = batch["planner_mask"].to(device)
        utterance_mask = batch["utterance_mask"].to(device)
        full_mask = batch["full_mask"].to(device)
        action_labels = batch["action_labels"].to(device)

        logits, action_logits = model(
            input_ids, attention_mask, planner_mask, utterance_mask, full_mask
        )

        loss, loss_dict = loss_fn(
            logits, input_ids, planner_mask, utterance_mask, action_logits, action_labels
        )

        metrics.update(loss_dict, action_logits, action_labels)

    return metrics.compute()

def main():
    set_seed(config.seed)

    print("=" * 80)
    print("🧠 DemMa SFT training start:")
    print("=" * 80)
    print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📊 L_total = {config.weight_planner}*L_planner + {config.weight_utterance}*L_utterance + {config.weight_action}*L_action")
    print("=" * 80)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"🚀 CUDA: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device("cpu")
        print("⚠️  CPU")

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "config.json", 'w') as f:
        json.dump(asdict(config), f, indent=2)

    print("\n📖 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("\n📊 Loading data...")
    full_dataset = TrueMultiTaskDataset(config.train_data_path, tokenizer, config.max_length)

    val_size = int(len(full_dataset) * config.val_split)
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(config.seed)
    )

    print(f"✅ Train: {train_size}, Val: {val_size}")

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)

    print("\n🏗️  Building model...")
    model = TrueMultiTaskModel(config.base_model, NUM_ACTION_LABELS)
    model.to(device)

    print(f"📊 Params: {sum(p.numel() for p in model.parameters())/1e9:.2f}B")
    print(f"📖 Vocab: {model.base_model.config.vocab_size}")

    optimizer = bnb.optim.AdamW8bit([
        {"params": model.base_model.parameters(), "lr": config.learning_rate},
        {"params": model.action_classifier.parameters(), "lr": config.learning_rate * 5}
    ], weight_decay=config.weight_decay)

    total_steps = len(train_loader) * config.num_epochs // config.gradient_accumulation_steps
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(f"📈 Steps: {total_steps} (warmup: {warmup_steps})")
    print(f"🎓 Effective batch: {config.batch_size * config.gradient_accumulation_steps}")

    loss_fn = TrueMultiTaskLoss(
        config.weight_planner, config.weight_utterance, config.weight_action,
        config.label_smoothing, model.base_model.config.vocab_size
    )

    print("\n" + "=" * 80)
    print("🚀 Starting training...")
    print("=" * 80)

    best_val_loss = float('inf')
    patience = 0
    history = []

    for epoch in range(config.num_epochs):
        print(f"\n{'='*80}\n📅 Epoch {epoch+1}/{config.num_epochs}\n{'='*80}")

        train_m = train_epoch(model, train_loader, optimizer, scheduler, loss_fn, device, epoch+1)
        val_m = evaluate(model, val_loader, loss_fn, device)

        history.append({"epoch": epoch+1, "train": train_m, "val": val_m})

        print(f"\n📊 Epoch {epoch+1} Results:")
        print(f"{'='*80}")
        print(f"🔹 Training:")
        print(f"   Total: {train_m['loss']:.4f}")
        print(f"   ├─ L_planner: {train_m['loss_planner']:.4f}")
        print(f"   ├─ L_utterance: {train_m['loss_utterance']:.4f}")
        print(f"   └─ L_action: {train_m['loss_action']:.4f}")
        if 'action_f1' in train_m:
            print(f"   Action F1: {train_m['action_f1']:.4f}")

        print(f"\n🔹 Validation:")
        print(f"   Total: {val_m['loss']:.4f}")
        print(f"   ├─ L_planner: {val_m['loss_planner']:.4f}")
        print(f"   ├─ L_utterance: {val_m['loss_utterance']:.4f}")
        print(f"   └─ L_action: {val_m['loss_action']:.4f}")
        if 'action_f1' in val_m:
            print(f"   Action: F1={val_m['action_f1']:.4f}, P={val_m['action_precision']:.4f}, R={val_m['action_recall']:.4f}")

        if val_m['loss'] < best_val_loss:
            best_val_loss = val_m['loss']
            patience = 0

            best_dir = output_dir / "best"
            print(f"\n🌟 Best! Val: {best_val_loss:.4f}, Saving to {best_dir}")
            best_dir.mkdir(exist_ok=True)

            model.base_model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            torch.save(model.action_classifier.state_dict(), best_dir / "action_classifier.pt")

            with open(best_dir / "metrics.json", 'w') as f:
                json.dump({"epoch": epoch+1, "train": train_m, "val": val_m}, f, indent=2)
        else:
            patience += 1
            print(f"   No improvement ({patience}/{config.early_stopping_patience})")
            if patience >= config.early_stopping_patience:
                print(f"\n⏹️  Early stopping")
                break

    with open(output_dir / "history.json", 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\n✅ Done! Best: {best_val_loss:.4f}")
    print(f"💾 {output_dir / 'best'}")

if __name__ == "__main__":
    main()