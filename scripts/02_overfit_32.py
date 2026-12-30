"""32-sample overfit sanity check for clamp-vlm models and codecs.

Verifies end-to-end multimodal forward/backward pass, prompt-only label masking,
loss convergence, and greedy-decoded trajectory accuracy on 32 forward training clips.

Usage:
    python scripts/02_overfit_32.py --model qwen3-vl-2b --train-mode lora --encoding bspline_6int
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
)


def resolve_load_dtype(dtype: str, train_mode: str) -> str:
    """Keep FP32 master weights for `--train-mode full --dtype fp16` so GradScaler can unscale."""
    if train_mode == "full" and dtype.lower() in ("fp16", "float16"):
        return "float32"
    return dtype


def evaluate_dataset_greedy(
    model: Any,
    processor: Any,
    dataset: ClampTrajectoryDataset,
    encoding: str,
    batch_size: int = 8,
    max_new_tokens: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run batched deterministic greedy evaluation on a dataset."""
    from torch.utils.data import DataLoader

    tok = getattr(processor, "tokenizer", processor)
    prev_padding_side = getattr(tok, "padding_side", None)
    if prev_padding_side is not None:
        tok.padding_side = "left"

    gen_max = max_new_tokens if max_new_tokens is not None else max_tokens_for_encoding(encoding)
    collator = ClampEvalCollator(processor=processor, encoding=encoding)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

    pred_texts: list[str] = []
    gt_trajs: list[Any] = []
    v0_egos: list[Any] = []
    sample_ids: list[str] = []
    target_texts: list[str] = []

    try:
        for batch in loader:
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
    parser = argparse.ArgumentParser(description="Overfit 32 forward driving clips as a sanity check.")
    parser.add_argument("--model", type=str, default="qwen3-vl-2b")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--encoding", type=str, choices=VALID_ENCODINGS, default="bspline_6int")
    parser.add_argument("--nav-mode", type=str, choices=VALID_NAV_MODES, default="none")
    parser.add_argument("--train-mode", type=str, choices=("lora", "full"), default="lora")
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--attn-implementation", type=str, default="sdpa")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-reversing", action="store_true")
    return parser


def main() -> None:
    import torch
    from torch.utils.data import DataLoader

    args = build_arg_parser().parse_args()
    if args.steps <= 0:
        raise ValueError(f"--steps must be > 0, got {args.steps}")
    if args.num_samples <= 0:
        raise ValueError(f"--num-samples must be > 0, got {args.num_samples}")
    if args.batch_size <= 0 or args.grad_accum <= 0:
        raise ValueError("--batch-size and --grad-accum must be > 0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_root = resolve_data_root(args.data_root)
    lr = args.lr if args.lr is not None else (2e-4 if args.train_mode == "lora" else 2e-5)

    # Use subset="50" only for <=50 forward clips; otherwise load unfiltered train split up to max_samples
    subset_arg = None if (args.include_reversing or args.num_samples > 50) else "50"
    dataset = ClampTrajectoryDataset(
        data_root=data_root,
        split="train",
        subset=subset_arg,
        encoding=args.encoding,
        nav_mode=args.nav_mode,
        exclude_reversing=not args.include_reversing,
        max_samples=args.num_samples,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"No samples found in {data_root} for overfit test")

    model, processor, spec = load_vlm_and_processor(
        model_name_or_path=args.model,
        train_mode=args.train_mode,
        dtype=resolve_load_dtype(args.dtype, args.train_mode),
        attn_implementation=args.attn_implementation,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        gradient_checkpointing=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    param_info = count_parameters(model)
    print(
        f"Loaded {spec.repo_id} (family={spec.family}, mode={args.train_mode}, "
        f"trainable={param_info['trainable_params']:,}/{param_info['total_params']:,} "
        f"({param_info['trainable_pct']}%)) on {device}"
    )

    collator = ClampSFTCollator(processor=processor, encoding=args.encoding)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        warmup = max(1, int(0.05 * args.steps))
        if step < warmup:
            return float(step + 1) / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    use_cuda = device.type == "cuda"
    use_fp16 = use_cuda and args.dtype.lower() in ("fp16", "float16")
    use_bf16 = use_cuda and args.dtype.lower() in ("bf16", "bfloat16")
    amp_dtype = torch.float16 if use_fp16 else (torch.bfloat16 if use_bf16 else torch.float32)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    model.train()
    data_iter = iter(loader)
    loss_history: list[float] = []

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)
            batch_dev = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(use_fp16 or use_bf16),
            ):
                outputs = model(**batch_dev)
                loss = outputs.loss / args.grad_accum
            scaler.scale(loss).backward()
            step_loss += float(loss.detach().item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        loss_history.append(step_loss)

        if step == 1 or step % 10 == 0 or step == args.steps:
            print(
                f"  step {step:04d}/{args.steps:04d} | loss={step_loss:.4f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e}"
            )

    summary, pred_records = evaluate_dataset_greedy(
        model=model,
        processor=processor,
        dataset=dataset,
        encoding=args.encoding,
        batch_size=args.batch_size,
    )
    print("\n=== 32-Sample Overfit Greedy Eval ===")
    print(json.dumps(summary, indent=2))
    print("\nSample predictions:")
    for rec in pred_records[:5]:
        print(
            f"  [{rec['sample_id']}] valid={rec['valid_parse']} ade={rec['ade_m']} "
            f"| target={rec['target_text']!r} | pred={rec['pred_text']!r}"
        )

    runs_root = Path(os.environ.get("CLAMP_RUNS_DIR", "artifacts/runs"))
    out_dir = (
        args.out_dir
        if args.out_dir is not None
        else runs_root / f"overfit32_{spec.family}_{args.encoding}_{args.train_mode}_nav-{args.nav_mode}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "model": spec.repo_id,
        "family": spec.family,
        "encoding": args.encoding,
        "nav_mode": args.nav_mode,
        "train_mode": args.train_mode,
        "num_samples": len(dataset),
        "steps": args.steps,
        "initial_loss": loss_history[0],
        "final_loss": loss_history[-1],
        "metrics": summary,
        "sample_predictions": pred_records[:10],
    }
    (out_dir / "overfit_32_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved overfit report to {out_dir / 'overfit_32_report.json'}")


if __name__ == "__main__":
    main()
