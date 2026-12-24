#!/usr/bin/env python3
"""QLoRA fine-tuning template for vision-language models (text side only).

Method, kept deliberately small:
- Base model loaded in 4-bit NF4 (double quantization).
- Vision tower frozen; LoRA adapters attach to language-side projections only.
- Gradient checkpointing + gradient accumulation, so a modest GPU can train
  a mid-size VLM on short instruction/response pairs.
- Loss is masked to the assistant response (prompt tokens get label -100).

Training data is JSONL, one object per line:
    {"instruction": "...", "response": "..."}
An optional "system" field is prepended when present. Images are not fed
during training: this tunes language behaviour while leaving visual
understanding untouched. If you need image-grounded training, extend
``encode`` to build multimodal inputs with the processor.

Heavy dependencies (torch / transformers / peft) are imported inside main()
so that ``--help`` works without a GPU stack installed.
"""
import argparse
import json
import os
import random
import time


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-model", default=os.environ.get("BASE_MODEL"),
                   required=os.environ.get("BASE_MODEL") is None,
                   help="Hugging Face model id or local path (env: BASE_MODEL)")
    p.add_argument("--data", default=os.environ.get("TRAIN_DATA", "train.jsonl"),
                   help="JSONL with instruction/response rows (env: TRAIN_DATA)")
    p.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", "lora_adapter"),
                   help="where to save the adapter + processor (env: OUTPUT_DIR)")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--grad-accum", type=int, default=16,
                   help="micro-batches per optimizer step (batch size is 1)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16",
                   help="compute dtype; use float16 on GPUs without bf16")
    p.add_argument("--smoke-prompt", default=None,
                   help="optional prompt to generate from after training")
    return p.parse_args()


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for i, row in enumerate(rows):
        if "instruction" not in row or "response" not in row:
            raise ValueError(f"{path}:{i + 1} needs 'instruction' and 'response'")
    return rows


def main():
    args = parse_args()
    rows = load_rows(args.data)

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForImageTextToText, AutoProcessor,
                              BitsAndBytesConfig)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for 4-bit training")
    dtype = getattr(torch, args.dtype)
    print("torch", torch.__version__, "gpu", torch.cuda.get_device_name(0),
          "rows", len(rows), flush=True)

    processor = AutoProcessor.from_pretrained(args.base_model)
    tok = processor.tokenizer
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=dtype,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model, quantization_config=bnb, dtype=dtype,
        attn_implementation="sdpa", device_map={"": 0})
    model.config.use_cache = False

    # Freeze the vision tower explicitly; LoRA below also excludes it.
    frozen = 0
    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name:
            param.requires_grad = False
            frozen += 1
    print("vision tensors frozen:", frozen, flush=True)

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        exclude_modules=r".*(visual|vision).*")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    def encode(row):
        msgs = []
        if row.get("system"):
            msgs.append({"role": "system", "content": row["system"]})
        msgs.append({"role": "user", "content": row["instruction"]})
        prompt = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        full = processor.apply_chat_template(
            msgs + [{"role": "assistant", "content": row["response"]}],
            tokenize=False)
        ids = tok(full, truncation=True, max_length=args.max_length)["input_ids"]
        plen = min(len(tok(prompt)["input_ids"]), len(ids))
        return ids, [-100] * plen + ids[plen:]

    data = [encode(r) for r in rows]
    data = [(i, l) for i, l in data if len(i) > 8]
    if not data:
        raise SystemExit("no usable training rows after encoding")
    print("encoded", len(data), "avg len",
          round(sum(len(i) for i, _ in data) / len(data), 1), flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    rng = random.Random(args.seed)
    total_steps = int(len(data) * args.epochs) // args.grad_accum
    print("optimizer steps planned:", total_steps, flush=True)

    model.train()
    t0, step, seen, loss_sum = time.time(), 0, 0, 0.0
    done = False
    while not done:
        # Shuffle inside length buckets: varied order, low padding waste.
        order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
        buckets = [order[i:i + 512] for i in range(0, len(order), 512)]
        for bucket in buckets:
            rng.shuffle(bucket)
        for idx in (i for bucket in buckets for i in bucket):
            ids, labels = data[idx]
            x = torch.tensor([ids], device="cuda")
            y = torch.tensor([labels], device="cuda")
            loss = model(input_ids=x, labels=y).loss
            (loss / args.grad_accum).backward()
            loss_sum += loss.item()
            seen += 1
            if seen % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad()
                step += 1
                if step % 20 == 0:
                    print(f"step {step}/{total_steps} "
                          f"loss {loss_sum / (20 * args.grad_accum):.4f} "
                          f"elapsed {time.time() - t0:.0f}s "
                          f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f}GB",
                          flush=True)
                    loss_sum = 0.0
                if step >= total_steps:
                    done = True
                    break

    print("train done steps", step, "seconds", round(time.time() - t0), flush=True)
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print("saved adapter to", args.output_dir, flush=True)

    if args.smoke_prompt:
        model.eval()
        text = processor.apply_chat_template(
            [{"role": "user", "content": args.smoke_prompt}],
            tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=120, do_sample=False)
        print("Q:", args.smoke_prompt)
        print("A:", tok.decode(gen[0][inputs["input_ids"].shape[1]:],
                               skip_special_tokens=True))


if __name__ == "__main__":
    main()
