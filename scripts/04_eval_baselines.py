"""Evaluate zero-vision kinematics baselines (CV, CTRV) and quantized 6-int oracle on val split.

Usage:
    python scripts/04_eval_baselines.py --data-root /workspace/data --out /workspace/runs/baselines_val_metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from clamp.bspline import ClampedBSpline
from clamp.dataset import load_manifest_records, resolve_data_root
from clamp.metrics import (
    DEFAULT_CURVATURE_SPEED_EPS,
    DEFAULT_MAX_CURVATURE_INV_M,
    SampleEvalResult,
    aggregate_trajectory_metrics,
    discrete_trajectory_curvature,
    evaluate_predictions,
)


def rollout_cv(vx: float, vy: float, t_grid: np.ndarray) -> np.ndarray:
    """Constant-velocity rollout in t=0 ego FLU frame."""
    return np.column_stack([vx * t_grid, vy * t_grid])


def rollout_ctrv(vx: float, vy: float, yaw_rate: float, t_grid: np.ndarray) -> np.ndarray:
    """Constant-turn-rate-and-velocity rollout in t=0 ego FLU frame."""
    if abs(yaw_rate) < 1e-6:
        return rollout_cv(vx, vy, t_grid)
    wt = yaw_rate * t_grid
    sin_wt = np.sin(wt)
    cos_wt = np.cos(wt)
    x = (vx * sin_wt + vy * (cos_wt - 1.0)) / yaw_rate
    y = (vx * (1.0 - cos_wt) + vy * sin_wt) / yaw_rate
    return np.column_stack([x, y])


def evaluate_numeric_rollouts(
    pred_trajs: list[np.ndarray],
    gt_trajs: list[np.ndarray],
    sample_ids: list[str],
    dt: float = 0.1,
    max_curvature_inv_m: float = DEFAULT_MAX_CURVATURE_INV_M,
    speed_eps: float = DEFAULT_CURVATURE_SPEED_EPS,
) -> dict[str, Any]:
    results: list[SampleEvalResult] = []
    for sid, pred, gt in zip(sample_ids, pred_trajs, gt_trajs):
        l2 = np.linalg.norm(pred - gt, axis=-1)
        ade = float(np.mean(l2))
        fde = float(l2[-1])
        kappa = discrete_trajectory_curvature(pred, dt=dt, speed_eps=speed_eps)
        max_k = float(np.max(kappa)) if len(kappa) > 0 else 0.0
        results.append(
            SampleEvalResult(
                sample_id=sid,
                pred_text="",
                valid_parse=True,
                ade_m=ade,
                fde_m=fde,
                max_curvature=max_k,
                curvature_violated=bool(max_k > max_curvature_inv_m),
            )
        )
    return aggregate_trajectory_metrics(results, max_curvature_inv_m=max_curvature_inv_m)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CV, CTRV, and Oracle baselines on val.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--include-reversing", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    data_root = resolve_data_root(args.data_root)
    records = load_manifest_records(
        data_root=data_root,
        split=args.split,
        subset=None,
        exclude_reversing=not args.include_reversing,
    )
    if not records:
        raise RuntimeError(f"No records found for split={args.split!r} in {data_root}")

    spline = ClampedBSpline()
    t_grid = spline.t_grid

    sample_ids: list[str] = []
    gt_trajs: list[np.ndarray] = []
    v0_egos: list[np.ndarray] = []
    bspline_texts: list[str] = []
    emma_texts: list[str] = []
    cv_trajs: list[np.ndarray] = []
    ctrv_trajs: list[np.ndarray] = []

    for row in records:
        vx = float(row.get("vx_mps", row["v0_ego"][0]))
        vy = float(row.get("vy_mps", row["v0_ego"][1]))
        wz = float(row.get("yaw_rate_rps", 0.0))
        gt = np.asarray(row["gt_traj_xy"], dtype=np.float64)

        sample_ids.append(row["sample_id"])
        gt_trajs.append(gt)
        v0_egos.append(np.array([vx, vy], dtype=np.float64))
        bspline_texts.append(row["bspline_text"])
        emma_texts.append(row["emma_dense_text"])
        cv_trajs.append(rollout_cv(vx, vy, t_grid))
        ctrv_trajs.append(rollout_ctrv(vx, vy, wz, t_grid))

    cv_summary = evaluate_numeric_rollouts(cv_trajs, gt_trajs, sample_ids, dt=spline.dt)
    ctrv_summary = evaluate_numeric_rollouts(ctrv_trajs, gt_trajs, sample_ids, dt=spline.dt)
    oracle_bspline, _ = evaluate_predictions(
        pred_texts=bspline_texts,
        gt_trajs_xy=gt_trajs,
        v0_egos=v0_egos,
        encoding="bspline_6int",
        sample_ids=sample_ids,
    )
    oracle_emma, _ = evaluate_predictions(
        pred_texts=emma_texts,
        gt_trajs_xy=gt_trajs,
        v0_egos=v0_egos,
        encoding="emma_dense",
        sample_ids=sample_ids,
    )

    report = {
        "split": args.split,
        "exclude_reversing": not args.include_reversing,
        "num_samples": len(records),
        "cv": cv_summary,
        "ctrv": ctrv_summary,
        "oracle_bspline_6int": oracle_bspline,
        "oracle_emma_dense": oracle_emma,
    }
    print(json.dumps(report, indent=2))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved baseline report to {args.out}")


if __name__ == "__main__":
    main()
