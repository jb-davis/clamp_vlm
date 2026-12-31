"""SFT training and greedy validation script for clamp-vlm.

Supports:
    - All 4 2B-class VLMs (`qwen3.5-2b`, `qwen3-vl-2b`, `cosmos-reason2-2b`, `alpamayo2-edge`)
    - `--train-mode lora | full`
    - `--encoding bspline_6int | emma_dense`
    - `--subset 50 | 250 | 1000 | full`
    - `--exclude-reversing` (default True) / `--include-reversing`
    - Automatic checkpoint resume from `CLAMP_RUNS_DIR/<run_name>/checkpoint-*`

Usage:
    python scripts/03_train_sft.py --model qwen3-vl-2b --subset 1000 --train-mode lora --encoding bspline_6int
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from clamp.dataset import (
    ClampEvalCollator,
    ClampSFTCollator,
    ClampTrajectoryDataset,
    VALID_NAV_MODES,
    resolve_data_root,
)
from clamp.metrics import VALID_ENCODINGS, evaluate_predictions, max_tokens_for_encoding
from clamp.models import (
    count_parameters,
    generate_trajectory_texts,
    load_vlm_and_processor,
    resolve_model_spec,
)

_CKPT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")


def find_latest_checkpoint(run_dir: Path) -> Path | None:
    """Return the highest-step valid `checkpoint-<step>` directory under `run_dir`, or None."""
    if not run_dir.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for entry in run_dir.iterdir():
        if not entry.is_dir():
            continue
        m = _CKPT_DIR_RE.match(entry.name)
        if m is None:
            continue
        # Verify trainer_state.json exists and is valid non-empty JSON (ignore preempted partial writes)
        state_file = entry / "trainer_state.json"
        if state_file.is_file():
            try:
                parsed = json.loads(state_file.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    candidates.append((int(m.group(1)), entry))
            except (OSError, json.JSONDecodeError):
                continue
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def resolve_load_dtype(dtype: str, train_mode: str) -> str:
    """Keep FP32 master weights for `--train-mode full --dtype fp16` so GradScaler can unscale."""
    if train_mode == "full" and dtype.lower() in ("fp16", "float16"):
        return "float32"
    return dtype


def build_training_arguments_kwargs(
    training_args_cls: Any,
    args: argparse.Namespace,
    run_dir: Path,
    lr: float,
    use_bf16: bool,
    use_fp16: bool,
) -> dict[str, Any]:
    """Build TrainingArguments kwargs compatible with both Transformers v4 and v5.17+."""
    field_names = {f.name for f in dataclasses.fields(training_args_cls)}
    kwargs: dict[str, Any] = {
        "output_dir": str(run_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": lr,
        "weight_decay": args.weight_decay,
        "lr_scheduler_type": "cosine",
        "logging_steps": args.logging_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 3,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": True,
        "dataloader_num_workers": args.num_workers,
        "remove_unused_columns": False,
        "report_to": "none",
        "seed": args.seed,
    }
    # Transformers v5.2+ removed `warmup_ratio` and accepts a float ratio via `warmup_steps`
    if "warmup_ratio" in field_names:
        kwargs["warmup_ratio"] = args.warmup_ratio
    elif "warmup_steps" in field_names:
        kwargs["warmup_steps"] = args.warmup_ratio
    if "gradient_checkpointing_kwargs" in field_names:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    return kwargs


def run_greedy_validation(
    model: Any,
    processor: Any,
    val_dataset: ClampTrajectoryDataset,
    encoding: str,
    batch_size: int = 8,
    num_workers: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run batched deterministic greedy validation (`temperature=0.0, presence_penalty=0.0`)."""
    import time
    from torch.utils.data import DataLoader

    tok = getattr(processor, "tokenizer", processor)
    prev_padding_side = getattr(tok, "padding_side", None)
    if prev_padding_side is not None:
        tok.padding_side = "left"

    collator = ClampEvalCollator(processor=processor, encoding=encoding)
    loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collator,
    )
    gen_max = max_tokens_for_encoding(encoding)
    total_batches = len(loader)
    t_start = time.perf_counter()

    pred_texts: list[str] = []
    gt_trajs: list[Any] = []
    v0_egos: list[Any] = []
    sample_ids: list[str] = []
    target_texts: list[str] = []

    try:
        for batch_idx, batch in enumerate(loader, start=1):
            preds = generate_trajectory_texts(
                model=model,
                processor=processor,
                model_inputs=batch["model_inputs"],
                max_new_tokens=gen_max,
            )
            pred_texts.extend(preds)
            gt_trajs.extend(batch["gt_trajs_xy"])
            v0_egos.extend(batch["v0_egos"])
            sample_ids.extend(batch["sample_ids"])
            target_texts.extend(batch["target_texts"])
            if batch_idx == 1 or batch_idx % 25 == 0 or batch_idx == total_batches:
                elapsed = time.perf_counter() - t_start
                rate = batch_idx / max(elapsed, 1e-6)
                eta = (total_batches - batch_idx) / max(rate, 1e-6)
                print(
                    f"  [val] batch {batch_idx}/{total_batches} "
                    f"({len(pred_texts)}/{len(val_dataset)} clips) | "
                    f"elapsed={elapsed:.1f}s | eta={eta:.1f}s",
                    flush=True,
                )
    finally:
        if prev_padding_side is not None:
            tok.padding_side = prev_padding_side

    summary, per_sample = evaluate_predictions(
        pred_texts=pred_texts,
        gt_trajs_xy=gt_trajs,
        v0_egos=v0_egos,
        encoding=encoding,
        sample_ids=sample_ids,
    )
    records = [
        {
            "sample_id": r.sample_id,
            "target_text": tgt,
            "pred_text": r.pred_text,
            "valid_parse": r.valid_parse,
            "ade_m": r.ade_m,
            "fde_m": r.fde_m,
            "max_curvature": r.max_curvature,
            "curvature_violated": r.curvature_violated,
            "error": r.error,
        }
        for r, tgt in zip(per_sample, target_texts)
    ]
    return summary, records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train clamp-vlm SFT (LoRA or full) with auto-resume.")
    parser.add_argument("--model", type=str, default="qwen3-vl-2b")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--subset",
        type=str,
        choices=("50", "250", "1000", "full"),
        default="full",
    )
    parser.add_argument("--encoding", type=str, choices=VALID_ENCODINGS, default="bspline_6int")
    parser.add_argument("--nav-mode", type=str, choices=VALID_NAV_MODES, default="none")
    parser.add_argument("--train-mode", type=str, choices=("lora", "full"), default="lora")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--attn-implementation", type=str, default="sdpa")
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include-reversing",
        action="store_true",
        help="Include reversing clips in training/val (excluded by default)",
    )
    parser.add_argument(
        "--no-auto-resume",
        action="store_true",
        help="Disable automatic checkpoint resume from CLAMP_RUNS_DIR/<run_name>",
    )
    parser.add_argument("--skip-val", action="store_true")
    return parser


def main() -> None:
    import torch
    from transformers import Trainer, TrainingArguments

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = build_arg_parser().parse_args()
    spec = resolve_model_spec(args.model)
    data_root = resolve_data_root(args.data_root)
    runs_dir = (
        args.runs_dir
        if args.runs_dir is not None
        else Path(os.environ.get("CLAMP_RUNS_DIR", "artifacts/runs"))
    )
    rev_tag = "_withrev" if args.include_reversing else ""
    nav_tag = f"_nav-{args.nav_mode}" if args.nav_mode != "none" else ""
    run_name = (
        args.run_name
        or f"{spec.family}_{args.encoding}_{args.train_mode}_{args.subset}{nav_tag}{rev_tag}"
    )
    run_dir = runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    exclude_reversing = not args.include_reversing
    lr = args.lr if args.lr is not None else (1e-4 if args.train_mode == "lora" else 1e-5)

    train_dataset = ClampTrajectoryDataset(
        data_root=data_root,
        split="train",
        subset=args.subset,
        encoding=args.encoding,
        nav_mode=args.nav_mode,
        exclude_reversing=exclude_reversing,
    )
    val_dataset = ClampTrajectoryDataset(
        data_root=data_root,
        split="val",
        subset=None,
        encoding=args.encoding,
        nav_mode=args.nav_mode,
        exclude_reversing=exclude_reversing,
        max_samples=args.max_val_samples,
    )
    if len(train_dataset) == 0:
        raise RuntimeError(f"Empty training dataset for subset={args.subset} in {data_root}")

    model, processor, spec = load_vlm_and_processor(
        model_name_or_path=args.model,
        train_mode=args.train_mode,
        dtype=resolve_load_dtype(args.dtype, args.train_mode),
        attn_implementation=args.attn_implementation,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        gradient_checkpointing=True,
    )
    param_info = count_parameters(model)
    print(
        f"Run: {run_name} | model={spec.repo_id} | mode={args.train_mode} | "
        f"encoding={args.encoding} | train={len(train_dataset)} | val={len(val_dataset)} | "
        f"trainable={param_info['trainable_params']:,} ({param_info['trainable_pct']}%)"
    )

    use_bf16 = args.dtype.lower() in ("bf16", "bfloat16") and torch.cuda.is_available()
    use_fp16 = args.dtype.lower() in ("fp16", "float16") and torch.cuda.is_available()

    training_args = TrainingArguments(
        **build_training_arguments_kwargs(
            training_args_cls=TrainingArguments,
            args=args,
            run_dir=run_dir,
            lr=lr,
            use_bf16=use_bf16,
            use_fp16=use_fp16,
        )
    )

    collator = ClampSFTCollator(processor=processor, encoding=args.encoding)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
    )

    resume_ckpt = None if args.no_auto_resume else find_latest_checkpoint(run_dir)
    if resume_ckpt is not None:
        print(f"Auto-resuming from latest checkpoint: {resume_ckpt}")

    trainer.train(resume_from_checkpoint=str(resume_ckpt) if resume_ckpt is not None else None)

    final_dir = run_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    if hasattr(processor, "save_pretrained"):
        processor.save_pretrained(str(final_dir))
    print(f"Saved final checkpoint to {final_dir}")

    # Save run configuration metadata
    run_config = {
        "run_name": run_name,
        "model": spec.repo_id,
        "family": spec.family,
        "subset": args.subset,
        "encoding": args.encoding,
        "nav_mode": args.nav_mode,
        "train_mode": args.train_mode,
        "exclude_reversing": exclude_reversing,
        "num_train_samples": len(train_dataset),
        "num_val_samples": len(val_dataset),
        "lr": lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "params": param_info,
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    if not args.skip_val and len(val_dataset) > 0:
        print(f"\nRunning greedy validation on {len(val_dataset)} clips...")
        val_summary, val_records = run_greedy_validation(
            model=trainer.model,
            processor=processor,
            val_dataset=val_dataset,
            encoding=args.encoding,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
        )
        print("=== Validation Metrics (Greedy Decode) ===")
        print(json.dumps(val_summary, indent=2))
        (run_dir / "val_metrics.json").write_text(
            json.dumps(val_summary, indent=2), encoding="utf-8"
        )
        with (run_dir / "val_predictions.jsonl").open("w", encoding="utf-8", newline="\n") as pf:
            for rec in val_records:
                pf.write(json.dumps(rec) + "\n")
        print(f"Saved validation metrics & predictions to {run_dir}")


if __name__ == "__main__":
    main()
