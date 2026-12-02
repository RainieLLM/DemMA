# DemMA Planner auxiliary-file archive

This directory preserves the auxiliary files from [hulehule/DemMA-Planner-SFT](https://huggingface.co/hulehule/DemMA-Planner-SFT) at revision [`882fe261e9df079c4d9e18d495f9cb54b77ec1f5`](https://huggingface.co/hulehule/DemMA-Planner-SFT/tree/882fe261e9df079c4d9e18d495f9cb54b77ec1f5).

The model weights, tokenizer, configuration, optional action classifier, `chat.py`, and `requirements.txt` remain on Hugging Face. Request model access there before downloading the weights.

## Archived files

- `dema_sft_train.py`: the original training script.
- `demma_planner_inference.py` and `inference_with_mem.py`: the original inference scripts.
- `memories_27_long.json` and `weekly_schedule.jsonl`: the original memory and schedule examples.
- `metrics.json`: the recorded metrics.
- `tests/test_chat.py`: the existing offline chat tests.

`chat.py` and `requirements.txt` are also copied here so the tests and chat entry point can be used together. `MODEL_CARD.md` preserves the model card before the move; its historical links may point to files now found in this directory. All source-file bytes are unchanged. See `manifest.json` for the original paths, byte counts, and SHA-256 checksums.

## Run the existing tests

From this directory, in a Python environment with the required packages:

```bash
pip install -r requirements.txt pytest
HF_HUB_OFFLINE=1 python -m pytest tests/test_chat.py
```

The tests use small local fixtures and do not download the 16.4 GB model.

The legacy training and inference scripts retain their original local paths and configuration. Review and adapt those values before running them. For the current chat quick start, use the [Hugging Face model card](https://huggingface.co/hulehule/DemMA-Planner-SFT). For the paper and main project code, see [RainieLLM/DemMA](https://github.com/RainieLLM/DemMA).
