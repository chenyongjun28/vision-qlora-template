#!/usr/bin/env python3
"""Merge a LoRA adapter back into a vision-language base model on CPU.

CPU merging is the point: an fp16 8B-class model needs roughly 16 GB of
RAM, which many machines have, while the same merge may not fit in the
VRAM of the GPU that trained the adapter. The merged model is saved as a
standard Hugging Face checkpoint.

Optional: pass --llama-cpp-dir pointing at a local llama.cpp checkout to
also convert to GGUF (language model + vision projector) and quantize.
Nothing is downloaded, cloned, installed, or deleted by this script.

Heavy dependencies are imported inside main() so ``--help`` works without
a GPU stack installed.
"""
import argparse
import json
import os
import subprocess
import sys
import time


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-model", default=os.environ.get("BASE_MODEL"),
                   required=os.environ.get("BASE_MODEL") is None,
                   help="Hugging Face model id or local path (env: BASE_MODEL)")
    p.add_argument("--adapter", default=os.environ.get("ADAPTER_DIR"),
                   required=os.environ.get("ADAPTER_DIR") is None,
                   help="adapter directory from train_qlora.py (env: ADAPTER_DIR)")
    p.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", "merged"),
                   help="where to save the merged model (env: OUTPUT_DIR)")
    p.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    p.add_argument("--llama-cpp-dir", default=None,
                   help="optional local llama.cpp checkout for GGUF conversion")
    p.add_argument("--gguf-out", default="model-q4_k_m.gguf",
                   help="quantized GGUF output path (with --llama-cpp-dir)")
    p.add_argument("--mmproj-out", default="mmproj-f16.gguf",
                   help="vision projector GGUF output path (with --llama-cpp-dir)")
    p.add_argument("--quant-type", default="Q4_K_M")
    return p.parse_args()


def patch_tokenizer_configs(model_dir):
    """Drop a list-valued extra_special_tokens field if present.

    Some transformers versions save it as a list, which llama.cpp's
    converter does not expect; removing the field is safe because the
    tokens themselves live in the tokenizer files.
    """
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        path = os.path.join(model_dir, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data.get("extra_special_tokens"), list):
            del data["extra_special_tokens"]
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print("patched", name, flush=True)


def convert_gguf(args):
    convert = os.path.join(args.llama_cpp_dir, "convert_hf_to_gguf.py")
    quantize = os.path.join(args.llama_cpp_dir, "build", "bin", "llama-quantize")
    if not os.path.exists(convert):
        raise SystemExit(f"convert_hf_to_gguf.py not found in {args.llama_cpp_dir}")
    f16 = args.gguf_out + ".f16.gguf"
    subprocess.run([sys.executable, convert, args.output_dir,
                    "--outfile", f16, "--outtype", "f16"], check=True)
    subprocess.run([sys.executable, convert, args.output_dir, "--mmproj",
                    "--outfile", args.mmproj_out, "--outtype", "f16"], check=True)
    if os.path.exists(quantize):
        subprocess.run([quantize, f16, args.gguf_out, args.quant_type], check=True)
        print("quantized:", args.gguf_out,
              f"({os.path.getsize(args.gguf_out) / 1e9:.2f} GB)", flush=True)
        print("f16 intermediate kept at", f16, "- delete it if space is tight")
    else:
        print("llama-quantize not built; f16 GGUF left at", f16)
    print("vision projector:", args.mmproj_out, flush=True)


def main():
    args = parse_args()
    t0 = time.time()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = getattr(torch, args.dtype)
    print("loading base on CPU:", args.base_model, flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model, dtype=dtype, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    print("merged, elapsed", round(time.time() - t0), "s", flush=True)

    # Make sure generation stops: pin EOS / pad ids from the tokenizer.
    processor = AutoProcessor.from_pretrained(args.base_model)
    tok = processor.tokenizer
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.eos_token_id = tok.eos_token_id
        model.generation_config.pad_token_id = tok.pad_token_id or tok.eos_token_id
    print("eos_token_id:", tok.eos_token_id, flush=True)

    model.save_pretrained(args.output_dir, safe_serialization=True)
    processor.save_pretrained(args.output_dir)
    patch_tokenizer_configs(args.output_dir)
    del model
    print("saved merged model to", args.output_dir,
          "elapsed", round(time.time() - t0), "s", flush=True)

    if args.llama_cpp_dir:
        convert_gguf(args)


if __name__ == "__main__":
    main()
