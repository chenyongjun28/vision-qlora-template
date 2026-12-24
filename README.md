# vision-qlora-template

A small, readable template for QLoRA fine-tuning a vision-language model
(VLM) on text instruction data, then merging the adapter back on CPU.
Two scripts, no framework, no auto-installs, no hidden paths.

## Method

- **4-bit NF4 base** (double quantization) via bitsandbytes, so a
  mid-size VLM fits on a modest GPU.
- **Vision tower frozen.** LoRA adapters attach only to language-side
  projections (`q/k/v/o/gate/up/down_proj`, vision modules excluded).
  This tunes language behaviour; visual understanding is untouched.
- **Response-only loss.** Prompt tokens are masked with label `-100`.
- **Gradient checkpointing + accumulation** (micro-batch 1), length-bucket
  shuffling to keep padding low.
- **CPU merge.** Merging in fp16 needs roughly 2 bytes per parameter of
  RAM (about 16 GB for an 8B-class model), which is often easier to find
  than the same amount of free VRAM.

## Requirements

- Training: a CUDA GPU. Memory depends on model size, sequence length,
  and LoRA rank; 4-bit weights plus checkpointing keep it far below
  full fine-tuning, but measure on your hardware before a long run.
  Use `--dtype float16` on GPUs without bf16 support.
- Merging: CPU RAM of roughly 2 bytes per parameter, plus disk space
  for the merged checkpoint.
- Python packages: see `requirements.txt`.

```bash
pip install -r requirements.txt
```

## Data format

JSONL, one object per line. `system` is optional.

```json
{"instruction": "Classify this ticket as billing, technical, or other: 'I was charged twice.'", "response": "billing"}
{"system": "Answer in one short sentence.", "instruction": "What does a smoke detector do?", "response": "It warns occupants when it detects smoke."}
```

Note: training rows are text-only. If your task needs the model to learn
from images, extend the `encode` function in `train_qlora.py` to build
multimodal inputs through the processor.

## Train

```bash
python train_qlora.py \
  --base-model <hf-model-id-or-local-path> \
  --data train.jsonl \
  --output-dir lora_adapter \
  --epochs 1 --lr 1e-4 --lora-r 16 --grad-accum 16 \
  --smoke-prompt "Say hello in one sentence."
```

`BASE_MODEL`, `TRAIN_DATA`, and `OUTPUT_DIR` environment variables work
as defaults for the matching flags. Run `python train_qlora.py --help`
for all options; `--help` works without the GPU stack installed.

## Merge

```bash
python merge_lora.py \
  --base-model <hf-model-id-or-local-path> \
  --adapter lora_adapter \
  --output-dir merged
```

Optional GGUF conversion, if you already have a local
[llama.cpp](https://github.com/ggml-org/llama.cpp) checkout (with
`llama-quantize` built under `build/bin/`):

```bash
python merge_lora.py \
  --base-model <hf-model-id-or-local-path> \
  --adapter lora_adapter \
  --output-dir merged \
  --llama-cpp-dir /path/to/llama.cpp \
  --gguf-out model-q4_k_m.gguf --mmproj-out mmproj-f16.gguf
```

This writes a quantized language-model GGUF plus an f16 vision-projector
GGUF. Nothing is cloned, installed, or deleted for you; the f16
intermediate is left in place and reported.

## Limitations

- Text-only training data; the vision tower is frozen by design.
- Micro-batch is fixed at 1 (accumulation compensates); throughput is
  modest and this is a template, not a training framework.
- No evaluation harness, checkpoint resume, or LR schedule beyond AdamW
  defaults — add what your run needs and validate quality yourself.
- Model architecture support follows `AutoModelForImageTextToText` in
  your transformers version; check your base model loads before training.

## License

MIT. Base models and datasets keep their own licenses — check them
before publishing anything derived.
