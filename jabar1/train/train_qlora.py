#!/usr/bin/env python3
"""JABAR-1 QLoRA fine-tune pipeline -- Kaggle 2x NVIDIA T4 (16 GB each).

Base model: Qwen3-14B (pre-quantised 4-bit), fallback Qwen3-8B.
Backends: Unsloth (preferred on T4) or plain transformers+PEFT+bitsandbytes.
Trainer:  TRL SFTTrainer (with a version-tolerant argument adapter).

HONEST MEMORY NOTES (read before choosing settings)
----------------------------------------------------
* 2x T4 is NOT one 32 GB GPU. With DDP each card holds a FULL replica of
  the 4-bit weights + LoRA + optimizer + activations. The second card buys
  throughput (~1.5-1.8x in practice over PCIe, T4 has no NVLink), it does
  not let a bigger model or longer sequence fit.
* T4 is Turing (sm_75): NO native bf16 and NO FlashAttention-2. This script
  forces fp16 on T4. Do not "fix" that to bf16 -- it will be slow or crash.
* Qwen3-14B in NF4 4-bit: ~7.5-8.5 GB of weights per GPU. Add LoRA (r=16,
  all-linear, ~130M trainable params: grads + 8-bit Adam states ~0.7 GB),
  activations with gradient checkpointing at seq 2048 / batch 1 (~2-4 GB),
  and the logits tensor (vocab 151,936: seq 2048 x fp32 logits alone is
  ~1.25 GB, plus cross-entropy copies; Unsloth's fused CE avoids most of
  that). Total at seq 2048, batch 1: roughly 12-15 GB. It fits on one T4,
  but with little headroom. Seq 4096 on the 14B is likely to OOM; seq 8192
  will OOM. Qwen3-8B 4-bit (~5 GB weights) is comfortable at seq 4096.
* Defaults are therefore: 14B, seq 2048, per-device batch 1, grad-accum 16
  (effective batch 16), paged_adamw_8bit, gradient checkpointing on.
* Download size matters on Kaggle: `Qwen/Qwen3-14B` is ~28 GB of bf16.
  The default `unsloth/Qwen3-14B-bnb-4bit` is ~9 GB pre-quantised. Keep it.
* Kaggle sessions die (~12 h, ~30 GPU-h/week) and /kaggle/working is only
  kept if you Save Version / download outputs. Checkpoints on the session
  disk do NOT survive into a brand-new session unless you download them or
  push them to Hugging Face / re-attach them as a Kaggle Dataset. See
  README.md ("Checkpoint persistence") and use --push-to-hub if you can.

Data formats (JSONL or JSON list, one example per line / item):
  {"messages": [{"role": "system", "content": "..."},
                {"role": "user", "content": "..."},
                {"role": "assistant", "content": "..."}]}
  {"instruction": "...", "input": "...", "output": "..."}   (input optional)
  {"prompt": "...", "completion": "..."}
  {"text": "already-rendered chat text"}                     (used as-is)

Examples:
  # Smoke test first (8B, 20 steps) -- always do this on a fresh session:
  python train_qlora.py --data data.jsonl --smoke-test

  # Full run, 14B, resume automatically if a checkpoint exists:
  python train_qlora.py --data data.jsonl --output-dir /kaggle/working/jabar1-out

  # 2-GPU DDP (throughput only; see memory notes above):
  torchrun --nproc_per_node=2 train_qlora.py --data data.jsonl --multi-gpu

  # Validate data + print the memory estimate, load nothing:
  python train_qlora.py --data data.jsonl --dry-run
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

PRIMARY_MODEL = "unsloth/Qwen3-14B-bnb-4bit"
FALLBACK_MODEL = "unsloth/Qwen3-8B-bnb-4bit"
DEFAULT_SYSTEM = (
    "أنت جبّار (JABAR)، وكيل ذكاء اصطناعي عربي. "
    "رد بلغة المستخدم ولهجته، كن نافعاً فعلاً وموجزاً افتراضياً، "
    "ولا تخترع حقائق أو روابط أو أرقاماً."
)
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]


def log(msg: str) -> None:
    print(f"[jabar1-train] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Args
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="JABAR-1 QLoRA fine-tune (Qwen3-14B, fallback 8B) for Kaggle 2xT4.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # Model / backend
    p.add_argument("--model", default=PRIMARY_MODEL,
                   help="HF model id or local path. Prefer a *-bnb-4bit repo on Kaggle.")
    p.add_argument("--fallback-model", default=FALLBACK_MODEL)
    p.add_argument("--auto-fallback", action="store_true",
                   help="If the primary model OOMs while LOADING, retry with the "
                        "fallback model in-process. Training OOMs are not retried "
                        "in-process (CUDA state is unreliable after OOM); the script "
                        "saves an emergency adapter and prints the rerun command.")
    p.add_argument("--backend", choices=["auto", "unsloth", "hf"], default="auto",
                   help="auto = Unsloth if importable, else transformers+PEFT.")
    p.add_argument("--multi-gpu", action="store_true",
                   help="Expect torchrun/DDP launch. Throughput only: each GPU "
                        "still holds a full replica (see module docstring).")
    # Data
    p.add_argument("--data", nargs="+", default=None,
                   help="JSONL/JSON training file(s). See docstring for formats.")
    p.add_argument("--hf-dataset", default=None,
                   help="HF dataset id instead of / in addition to --data.")
    p.add_argument("--hf-dataset-split", default="train")
    p.add_argument("--eval-data", default=None, help="Optional JSONL eval file.")
    p.add_argument("--eval-ratio", type=float, default=0.0,
                   help="Hold out this fraction of train data for eval (0 = off).")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--system-prompt", default=DEFAULT_SYSTEM,
                   help="Inserted when an example has no system message. '' = none.")
    p.add_argument("--thinking", action="store_true",
                   help="Render Qwen3 chat template with thinking enabled. Default "
                        "is non-thinking (faster, matches JABAR serving). Your data "
                        "must then contain <think>...</think> traces to be useful.")
    p.add_argument("--seed", type=int, default=3407)
    # Sequence / batch -- the memory knobs
    p.add_argument("--max-seq-length", type=int, default=2048,
                   help="14B on T4: 2048 fits, 4096 likely OOM. 8B: 4096 is fine.")
    p.add_argument("--per-device-batch", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--packing", action="store_true",
                   help="TRL packing (better GPU use, but examples share a sequence "
                        "and completion masking is weaker). Off by default.")
    p.add_argument("--train-on-completions", action="store_true",
                   help="Mask prompt tokens, loss on assistant replies only. Needs "
                        "a TRL version with completion_only_loss; if unsupported "
                        "the script warns and trains on full text instead of failing.")
    # LoRA
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.0,
                   help="0.0 is required for Unsloth's fast kernels.")
    p.add_argument("--target-modules", nargs="+", default=TARGET_MODULES)
    p.add_argument("--init-adapter", default=None,
                   help="Warm-start LoRA weights from this adapter dir (no optimizer "
                        "state; for continuing from a downloaded adapter).")
    # Optimisation
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-steps", type=int, default=-1, help="Overrides epochs if > 0.")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--lr-scheduler", default="cosine")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--optim", default="paged_adamw_8bit",
                   help="8-bit paged Adam keeps optimizer states ~0.3 GB for r=16.")
    p.add_argument("--no-grad-checkpointing", action="store_true",
                   help="Faster but much more activation memory. Not for 14B/T4.")
    # Checkpointing / resume / output
    p.add_argument("--output-dir", default="/kaggle/working/jabar1-out"
                   if Path("/kaggle/working").exists() else "jabar1-out")
    p.add_argument("--save-steps", type=int, default=100,
                   help="Checkpoint every N optimizer steps. On Kaggle, smaller = "
                        "less lost work when the session dies, more disk churn.")
    p.add_argument("--save-total-limit", type=int, default=3)
    p.add_argument("--save-only-model", action="store_true",
                   help="Save adapter-only checkpoints (~0.3 GB vs ~1-3 GB with "
                        "optimizer state). Resume then restarts optimizer/scheduler "
                        "-- acceptable, but not an exact continuation.")
    p.add_argument("--resume", default="auto",
                   help="'auto' = latest checkpoint-* in --output-dir if any; "
                        "'none' = fresh start; or an explicit checkpoint path.")
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--push-to-hub", default=None, metavar="REPO_ID",
                   help="Push adapter checkpoints + final adapter to this HF repo "
                        "(needs HF_TOKEN). The only checkpoint store that survives "
                        "a dead Kaggle session without manual download.")
    p.add_argument("--report-to", default="none", help="'none', 'wandb', ...")
    # Modes
    p.add_argument("--smoke-test", action="store_true",
                   help="8B fallback model, 20 steps, tiny save interval. Run first.")
    p.add_argument("--dry-run", action="store_true",
                   help="Validate + render data, print memory estimate, exit. "
                        "Loads no model and needs no GPU.")
    args = p.parse_args(argv)
    if args.smoke_test:
        args.model = args.fallback_model
        args.max_steps = 20
        args.save_steps = min(args.save_steps, 10)
        args.max_samples = args.max_samples or 256
        log("SMOKE TEST: fallback 8B model, 20 steps. This proves the pipeline, "
            "not the quality.")
    return args


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_raw_examples(args) -> list[dict]:
    examples: list[dict] = []
    for path in args.data or []:
        p = Path(path)
        if not p.exists():
            sys.exit(f"Data file not found: {p}")
        text = p.read_text(encoding="utf-8").strip()
        if not text:
            sys.exit(f"Data file is empty: {p}")
        if p.suffix == ".json" or text.startswith("["):
            rows = json.loads(text)
            if not isinstance(rows, list):
                sys.exit(f"{p}: expected a JSON list of examples")
        else:  # JSONL
            rows = []
            for i, line in enumerate(text.splitlines(), 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    sys.exit(f"{p}:{i}: invalid JSON: {e}")
        log(f"{p}: {len(rows)} examples")
        examples.extend(rows)
    if args.hf_dataset:
        from datasets import load_dataset  # imported lazily: not needed for dry-run of files
        ds = load_dataset(args.hf_dataset, split=args.hf_dataset_split)
        log(f"HF dataset {args.hf_dataset}[{args.hf_dataset_split}]: {len(ds)} examples")
        examples.extend(dict(r) for r in ds)
    if not examples:
        sys.exit("No training examples. Pass --data file.jsonl and/or --hf-dataset.")
    random.Random(args.seed).shuffle(examples)
    if args.max_samples:
        examples = examples[: args.max_samples]
    return examples


def to_messages(ex: dict, system_prompt: str) -> list[dict] | None:
    """Normalise one raw example to chat messages, or None for raw text."""
    if "messages" in ex:
        msgs = [dict(m) for m in ex["messages"]]
    elif "instruction" in ex and "output" in ex:
        user = str(ex["instruction"])
        if ex.get("input"):
            user += "\n\n" + str(ex["input"])
        msgs = [{"role": "user", "content": user},
                {"role": "assistant", "content": str(ex["output"])}]
    elif "prompt" in ex and "completion" in ex:
        msgs = [{"role": "user", "content": str(ex["prompt"])},
                {"role": "assistant", "content": str(ex["completion"])}]
    elif "text" in ex:
        return None
    else:
        raise ValueError(f"Unrecognised example keys: {sorted(ex.keys())} "
                         "(want messages / instruction+output / prompt+completion / text)")
    if system_prompt and not any(m.get("role") == "system" for m in msgs):
        msgs.insert(0, {"role": "system", "content": system_prompt})
    if not any(m.get("role") == "assistant" for m in msgs):
        raise ValueError("Example has no assistant message -- nothing to learn from.")
    return msgs


def render_examples(examples, tokenizer, args) -> list[str]:
    """Render to Qwen3 ChatML text. tokenizer may be None (dry-run fallback)."""
    texts, bad = [], 0
    for ex in examples:
        try:
            msgs = to_messages(ex, args.system_prompt)
        except (ValueError, TypeError, KeyError) as e:
            bad += 1
            if bad <= 3:
                log(f"WARNING: skipping example: {e}")
            continue
        if msgs is None:
            texts.append(str(ex["text"]))
        elif tokenizer is not None:
            try:
                texts.append(tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False,
                    enable_thinking=args.thinking))
            except TypeError:  # older tokenizer without enable_thinking kwarg
                texts.append(tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False))
        else:  # dry-run without a tokenizer: approximate ChatML by hand
            parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in msgs]
            texts.append("\n".join(parts) + "\n")
    if bad:
        log(f"WARNING: skipped {bad}/{len(examples)} malformed examples.")
    if not texts:
        sys.exit("All examples were malformed; nothing to train on.")
    return texts


def data_stats(texts: list[str], max_seq_length: int) -> dict:
    # ~3 chars/token is a rough Arabic+English mix estimate; labelled as such.
    est_tokens = sorted(len(t) / 3.0 for t in texts)
    n = len(est_tokens)
    stats = {
        "examples": n,
        "est_tokens_total": int(sum(est_tokens)),
        "est_tokens_p50": int(est_tokens[n // 2]),
        "est_tokens_p95": int(est_tokens[min(n - 1, int(n * 0.95))]),
        "est_tokens_max": int(est_tokens[-1]),
        "est_frac_over_seq_len": round(
            sum(1 for t in est_tokens if t > max_seq_length) / n, 4),
        "note": "token counts estimated at ~3 chars/token, not measured",
    }
    log(f"Data: {stats}")
    if stats["est_frac_over_seq_len"] > 0.05:
        log(f"WARNING: ~{stats['est_frac_over_seq_len']:.0%} of examples likely exceed "
            f"max_seq_length={max_seq_length} and will be truncated (the assistant "
            "ending, including <|im_end|>, may be cut). Filter or split them.")
    return stats


# --------------------------------------------------------------------------- #
# Memory estimate / preflight
# --------------------------------------------------------------------------- #
def memory_estimate(args) -> dict:
    is_14b = "14b" in args.model.lower()
    weights = 8.0 if is_14b else 5.0 if "8b" in args.model.lower() else 6.0
    # LoRA r=16 all-linear on 14B ~= 130M params; scales with r.
    lora_params_m = (130 if is_14b else 85) * args.lora_r / 16
    grads_opt = lora_params_m * 1e6 * (2 + 1) / 1e9  # fp16 grads + 8-bit Adam x2 states, GB
    act = 0.0016 * args.max_seq_length * args.per_device_batch  # w/ grad ckpt, rough
    if args.no_grad_checkpointing:
        act *= 4
    logits = args.max_seq_length * args.per_device_batch * 151_936 * 4 / 1e9
    total = weights + grads_opt + act + min(logits, 1.3) + 0.8  # + CUDA ctx/fragmentation
    est = {"model": args.model, "weights_4bit_gb": weights,
           "lora_trainable_params_m": round(lora_params_m),
           "grads_plus_8bit_adam_gb": round(grads_opt, 2),
           "activations_gb_rough": round(act, 2),
           "logits_fp32_gb": round(logits, 2),
           "estimated_peak_gb_per_gpu": round(total, 1),
           "t4_usable_gb": "~15 (16 GB nominal)",
           "verdict": ("fits one T4, tight" if total < 14.5 else
                       "LIKELY OOM on one T4 -- use 8B or shorter seq")}
    log(f"Memory estimate (per GPU, DDP does not pool): {json.dumps(est)}")
    return est


def gpu_preflight(args) -> None:
    try:
        import torch
    except ImportError:
        sys.exit("PyTorch not installed. On Kaggle it is preinstalled -- do not "
                 "pip-install torch there. See requirements.txt.")
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible. Kaggle: right panel -> Accelerator -> "
                 "GPU T4 x2, Internet -> On. (Use --dry-run for CPU data checks.)")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        log(f"GPU {i}: {props.name}, {props.total_memory / 1e9:.1f} GB, "
            f"sm_{props.major}{props.minor}")
        if props.major < 8:
            log("  -> Turing/older: fp16 only (no native bf16, no FlashAttention-2). "
                "This script already forces fp16.")
    free, total = torch.cuda.mem_get_info(0)
    log(f"GPU 0 free: {free / 1e9:.1f} / {total / 1e9:.1f} GB")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if args.multi_gpu and world < 2:
        log("WARNING: --multi-gpu set but WORLD_SIZE<2. Launch with "
            "`torchrun --nproc_per_node=2 train_qlora.py --multi-gpu ...`.")
    if world > 1 and not args.multi_gpu:
        log("NOTE: WORLD_SIZE>1 detected; DDP will be used by the Trainer anyway.")


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def load_unsloth(args, model_name):
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=args.max_seq_length,
        dtype=None,            # Unsloth picks fp16 on T4 automatically
        load_in_4bit=True,
        token=os.environ.get("HF_TOKEN") or None,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=args.target_modules,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        use_gradient_checkpointing=False if args.no_grad_checkpointing else "unsloth",
        random_state=args.seed,
        use_rslora=False,
        loftq_config=None,
    )
    return model, tokenizer


def load_hf(args, model_name):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    # DDP: each process pins its own GPU; never device_map="auto" (that is
    # pipeline parallelism and fights DDP). Single GPU: plain cuda:0.
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb, dtype=torch.float16,
        attn_implementation="sdpa",  # T4: no flash_attention_2
        device_map={"": local_rank},
        token=os.environ.get("HF_TOKEN") or None)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=not args.no_grad_checkpointing)
    peft_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=args.target_modules, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, peft_cfg)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, token=os.environ.get("HF_TOKEN") or None)
    return model, tokenizer


def load_model(args):
    backend = args.backend
    if backend == "auto":
        try:
            import unsloth  # noqa: F401
            backend = "unsloth"
        except ImportError:
            backend = "hf"
            log("Unsloth not importable; falling back to transformers+PEFT backend "
                "(slower, more VRAM, same adapter format).")
    loader = load_unsloth if backend == "unsloth" else load_hf
    log(f"Backend: {backend}; model: {args.model}")
    try:
        model, tokenizer = loader(args, args.model)
    except Exception as e:  # CUDA OOM class name varies by torch version
        if "out of memory" not in str(e).lower() or not args.auto_fallback \
                or args.model == args.fallback_model:
            raise
        log(f"OOM loading {args.model}; --auto-fallback -> {args.fallback_model}")
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        args.model = args.fallback_model
        model, tokenizer = loader(args, args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"Trainable LoRA params: {trainable / 1e6:.1f}M")
    if args.init_adapter:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        weights = Path(args.init_adapter) / "adapter_model.safetensors"
        if not weights.exists():
            sys.exit(f"--init-adapter: {weights} not found")
        set_peft_model_state_dict(model, load_file(str(weights)))
        log(f"Warm-started LoRA weights from {args.init_adapter} "
            "(optimizer/scheduler start fresh).")
    return model, tokenizer, backend


# --------------------------------------------------------------------------- #
# Trainer (version-tolerant TRL adapter)
# --------------------------------------------------------------------------- #
def filter_kwargs(cls, kwargs: dict, label: str) -> dict:
    """Keep only kwargs the installed version accepts; warn about the rest.

    TRL renames SFTConfig fields between releases (max_seq_length ->
    max_length, etc.). Filtering beats crashing mid-Kaggle-session, but a
    silently dropped field can change behaviour, so every drop is logged.
    """
    params = inspect.signature(cls.__init__).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    kept = {k: v for k, v in kwargs.items() if k in params}
    dropped = sorted(set(kwargs) - set(kept))
    if dropped:
        log(f"WARNING: installed {label} does not accept {dropped}; dropping them. "
            "Check requirements.txt versions if behaviour looks wrong.")
    return kept


def build_trainer(args, model, tokenizer, train_texts, eval_texts):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    train_ds = Dataset.from_dict({"text": train_texts})
    eval_ds = Dataset.from_dict({"text": eval_texts}) if eval_texts else None
    world = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    eff_batch = args.per_device_batch * args.grad_accum * world
    log(f"Effective batch: {args.per_device_batch} x {args.grad_accum} accum "
        f"x {world} GPU(s) = {eff_batch} sequences/step")

    cfg_kwargs = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type=args.lr_scheduler,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        optim=args.optim,
        fp16=True, bf16=False,  # T4: fp16 only, see docstring
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_only_model=args.save_only_model,
        eval_strategy="steps" if eval_ds else "no",
        eval_steps=args.save_steps if eval_ds else None,
        report_to=args.report_to,
        seed=args.seed,
        gradient_checkpointing=not args.no_grad_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=2,
        remove_unused_columns=False,
        # SFT-specific (names differ across TRL versions; both are offered and
        # filter_kwargs keeps whichever this version understands):
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        max_length=args.max_seq_length,
        packing=args.packing,
        completion_only_loss=args.train_on_completions,
    )
    if args.push_to_hub:
        cfg_kwargs.update(push_to_hub=True, hub_model_id=args.push_to_hub,
                          hub_strategy="checkpoint")
    config = SFTConfig(**filter_kwargs(SFTConfig, cfg_kwargs, "TRL SFTConfig"))
    if args.train_on_completions and not getattr(config, "completion_only_loss", False):
        log("WARNING: --train-on-completions requested but this TRL version did "
            "not honour completion_only_loss; training on full text (prompt "
            "included). Upgrade TRL or accept full-text loss.")
    trainer_kwargs = dict(model=model, args=config, train_dataset=train_ds,
                          eval_dataset=eval_ds, processing_class=tokenizer)
    # Older TRL wants tokenizer= instead of processing_class=.
    params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" not in params and "tokenizer" in params:
        trainer_kwargs["tokenizer"] = trainer_kwargs.pop("processing_class")
    return SFTTrainer(**filter_kwargs(SFTTrainer, trainer_kwargs, "TRL SFTTrainer"))


# --------------------------------------------------------------------------- #
# Checkpoint / resume
# --------------------------------------------------------------------------- #
def resolve_resume(args) -> str | None:
    if args.resume == "none":
        return None
    if args.resume != "auto":
        if not Path(args.resume).exists():
            sys.exit(f"--resume path does not exist: {args.resume}")
        return args.resume
    out = Path(args.output_dir)
    ckpts = sorted(out.glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[-1])
                   if p.name.split("-")[-1].isdigit() else -1)
    # A checkpoint is resumable only if the Trainer finished writing it.
    ckpts = [c for c in ckpts if (c / "trainer_state.json").exists()]
    if ckpts:
        log(f"Resume: found {ckpts[-1]} (use --resume none for a fresh start).")
        if args.save_only_model:
            log("NOTE: --save-only-model checkpoints carry no optimizer state; "
                "resume restarts optimizer/scheduler from the adapter weights.")
        return str(ckpts[-1])
    log("Resume: no checkpoint in output dir; starting fresh.")
    return None


def save_final(args, model, tokenizer, backend, summary):
    final = Path(args.output_dir) / "final-adapter"
    final.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final))
    tokenizer.save_pretrained(str(final))
    (final / "jabar1_training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Final adapter saved to {final}")
    log("Next: export_gguf.py --adapter " + str(final) + " --quant q4_k_m")
    if args.push_to_hub:
        model.push_to_hub(args.push_to_hub)
        tokenizer.push_to_hub(args.push_to_hub)
        log(f"Pushed final adapter to HF hub: {args.push_to_hub}")
    return final


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    args = parse_args(argv)
    started = time.time()
    examples = load_raw_examples(args)
    est = memory_estimate(args)

    if args.dry_run:
        texts = render_examples(examples, None, args)
        stats = data_stats(texts, args.max_seq_length)
        log("--- first rendered example (truncated) ---")
        print(texts[0][:1200])
        log(f"Dry run OK: {stats['examples']} examples valid. No model loaded.")
        return 0

    gpu_preflight(args)
    resume = resolve_resume(args)
    model, tokenizer, backend = load_model(args)

    texts = render_examples(examples, tokenizer, args)
    stats = data_stats(texts, args.max_seq_length)
    eval_texts: list[str] = []
    if args.eval_data:
        eval_args = argparse.Namespace(**{**vars(args), "data": [args.eval_data],
                                          "hf_dataset": None, "max_samples": None})
        eval_texts = render_examples(load_raw_examples(eval_args), tokenizer, args)
    elif args.eval_ratio > 0:
        k = max(1, int(len(texts) * args.eval_ratio))
        eval_texts, texts = texts[:k], texts[k:]
        log(f"Held out {k} examples for eval.")

    trainer = build_trainer(args, model, tokenizer, texts, eval_texts)
    summary = {"model": args.model, "backend": backend, "args": vars(args),
               "data": stats, "memory_estimate": est, "resumed_from": resume}
    try:
        result = trainer.train(resume_from_checkpoint=resume)
        summary["train_result"] = {k: float(v) for k, v in result.metrics.items()
                                   if isinstance(v, (int, float))}
    except Exception as e:
        if "out of memory" not in str(e).lower():
            raise
        # CUDA state after OOM is unreliable: save what we have, do not retry
        # in-process. The adapter on disk + a fresh process is the safe path.
        emergency = Path(args.output_dir) / "emergency-adapter"
        log(f"OOM DURING TRAINING: {e}")
        try:
            emergency.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(emergency))
            tokenizer.save_pretrained(str(emergency))
            log(f"Emergency adapter saved to {emergency}")
        except Exception as save_err:
            log(f"Could not save emergency adapter: {save_err}")
        log("Rerun in a FRESH process with one of: --model " + args.fallback_model +
            " | --max-seq-length 1024 | --per-device-batch 1 (already) | "
            "--init-adapter " + str(emergency))
        return 2
    summary["wall_seconds"] = round(time.time() - started, 1)
    save_final(args, model, tokenizer, backend, summary)
    disk = shutil.disk_usage(args.output_dir)
    log(f"Disk free at output dir: {disk.free / 1e9:.1f} GB. On Kaggle, download "
        "final-adapter (or Save Version) NOW -- the session disk is temporary.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
