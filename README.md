# 👵👴🏻 DemMA: Dementia Multi-Turn Dialogue Agent with Expert-Guided Reasoning and Action Simulation

---

## 📄 Abstract

Dementia care requires sustained, adaptive, and behaviorally appropriate interaction, yet existing AI systems primarily focus on diagnosis or text-only dialogue generation.
They fail to capture key characteristics of dementia communication, including memory impairment, behavioral variability, and nonverbal signals.

We propose **DemMA**, a clinically grounded large language model (LLM) agent for high-fidelity multi-turn dementia dialogue simulation.
DemMA explicitly models patient behavior through three components:

* **Structured planning (planner)** for internal reasoning
* **Natural language generation (utterance)** for dialogue
* **Nonverbal action prediction (action labels)** for behavioral simulation

To support training, we construct a scalable pipeline for generating high-quality synthetic dialogues with **persona constraints, memory gating, and expert-guided reasoning**.
We further introduce a **multi-task learning framework** that jointly optimizes planning, response generation, and action prediction.

Experiments and human evaluations demonstrate that DemMA produces more **clinically consistent, behaviorally realistic, and temporally coherent** interactions compared to standard LLM-based approaches.

---

## ✨ Contributions

* 🧠 **Behavior-aware LLM agent for dementia simulation**
  Introduces a unified framework modeling reasoning, language, and behavior.

* 🧬 **Clinically grounded persona & memory modeling**
  Captures subtype-specific traits and realistic memory impairments.

* 🎭 **Action-level behavioral simulation**
  Extends dialogue generation to nonverbal behaviors (movement, facial, voice).

* ⚙️ **Multi-task training paradigm**
  Jointly learns planner, utterance, and action prediction in a single model.

---

## 🖼️ Framework Overview
<p align="center">
  <img src="assets/demma_model.png" width="85%">
</p>
<p align="center">
  <em>DemMA integrates three components: 1. Clinically grounded patient persona formation module; 2.
Multi-agent dialogue dataset generation pipeline encompassing memory analysis, planning, language generation,
and action simulation; 3. CoT distillation multi-task training workflow for DemMA agent.</em>
</p>

---

## 🚀 Code Usage

Run these commands from the repository root, using Python 3.10 or later.

### 1. Chat with the published model

Request access to [hulehule/DemMA-Planner-SFT](https://huggingface.co/hulehule/DemMA-Planner-SFT). After approval, sign in with a Hugging Face token from the approved account:

```bash
python -m pip install -r requirements.txt
hf auth login
python src/demma/chat.py
```

The first run downloads the model and tokenizer. The weights are about 16.4 GB, and inference needs additional memory. The default mode shows the simulated patient's reply; type `/reset` to start over or `/quit` to exit.

```bash
python src/demma/chat.py --show-plan
python src/demma/chat.py --actions
python src/demma/chat.py --message "Would you like some tea?"
python src/demma/chat.py --patient examples/example_patient_profile.json
```

`--actions` also loads the optional action classifier. Use `--model /path/to/checkpoint` for a local model, or `--device cpu`, `mps`, or `cuda` to choose a device. `bash scripts/run_inference.sh` accepts the same options. The existing `src/demma/inference.py` remains available for older workflows that configure local checkpoint paths in the script.

### 2. Inference with example memories

The memory-aware entry point uses the 27 synthetic memory and schedule profiles in `examples/`. It requires a local checkpoint and its action classifier. Download the approved model once, then run:

```bash
hf download hulehule/DemMA-Planner-SFT --local-dir checkpoints/DemMA-Planner-SFT
python src/demma/inference_with_mem.py \
  --model checkpoints/DemMA-Planner-SFT \
  --patient-id 0 \
  --interactive
```

The default example files are `examples/memories_27_long.json` and `examples/weekly_schedule.jsonl`, located relative to the repository. Override them with `--long-memory` and `--short-memory`; the schedule file uses JSONL. `--classifier` overrides the default `action_classifier.pt` inside the model directory. This entry point loads local model files only and retains the original memory-gating prompt. It defaults to CUDA with float16 weights; `--device` selects another supported device. Use `--help` for available options.

### 3. Multi-task training

Install the additional training dependencies in an environment supported by bitsandbytes, then supply a prepared dialogue corpus:

```bash
python -m pip install -r requirements-train.txt
python src/demma/train_sft.py \
  --train_data_path data/DemMA_planner_labeled_dialogue_corpus.jsonl \
  --base_model Qwen/Qwen3-8B \
  --output_dir checkpoints/planner_true_multitask
```

Training jointly optimizes planning, utterance generation, and action prediction. `--no_fp16` and `--no_gradient_checkpointing` disable the corresponding defaults. `bash scripts/run_train.sh` accepts the same options.

The current training script and the original checkpoint's training script use different prompt formats. This integration preserves both: use the [archived training script](archives/DemMA-Planner-SFT/dema_sft_train.py) when inspecting the original checkpoint's input format, and adapt its historical local paths before running it.

### 4. Generate synthetic dialogues

The generation pipeline uses the OpenAI API. Install `openai`, set `OPENAI_API_KEY` in your environment, and select an output directory for the run:

```bash
python -m pip install openai
python src/demma/data_generation.py \
  --long_memory examples/memories_27_long.json \
  --short_memory examples/weekly_schedule.jsonl \
  --out_dir outputs/seed-run
```

This command makes API calls and overwrites files with the same output tag in that directory. The model, output tag, and generation settings are available through `--help`.

### Tests

```bash
python -m pip install -r requirements-dev.txt
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest
```

The tests exercise the chat entry point with a tiny local Qwen3 model, optional action predictions, training CLI options, and memory-file loading. They do not download the full checkpoint or start a training run.

---

## 📚 Citation

If you find this work useful, please cite:

```bibtex
@article{song2026demma,
  title={DemMA: Dementia Multi-Turn Dialogue Agent with Expert-Guided Reasoning and Action Simulation},
  author={Song, Yutong and Wu, Jiang and Sharif, Kazi and Xu, Honghui and Dutt, Nikil and Rahmani, Amir},
  journal={arXiv preprint arXiv:2601.06373},
  year={2026}
}
```

---

## ⚠️ Disclaimer

This repository is intended for **research purposes only** and is not a clinical tool.

## Hugging Face auxiliary-file archive

The original training and inference scripts, example memory and schedule files, metrics, and chat tests from `hulehule/DemMA-Planner-SFT` are preserved byte-for-byte in [`archives/DemMA-Planner-SFT`](archives/DemMA-Planner-SFT/README.md), with a checksum manifest. The integrated entry points are under `src/demma/`, tests under `tests/`, and example data under `examples/`. Model weights remain on [Hugging Face](https://huggingface.co/hulehule/DemMA-Planner-SFT).
