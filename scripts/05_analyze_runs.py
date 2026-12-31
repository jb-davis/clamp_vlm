"""Detailed post-hoc analysis of saved clamp-vlm validation predictions.

Computes:
    - Multi-horizon ADE (1.0s, 2.0s, 4.0s, 6.4s) and FDE@6.4s
    - Per-sequence paired breakdown across all held-out val sequences
    - Straight vs. turn (`|theta_end| > 15 deg`, `x_end > 3.0 m`) maneuver slices
    - Comparison against zero-vision CV and CTRV baselines on the exact same clips

Usage:
    python scripts/05_analyze_runs.py --data-root /workspace/data --runs-dir /workspace/runs
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from clamp.bspline import ClampedBSpline
from clamp.dataset import (
    NAV_CMD_STRAIGHT,
    compute_nav_command,
    load_manifest_records,
    resolve_data_root,
)
from clamp.metrics import decode_prediction_trajectory


def _rollout_cv(vx: float, vy: float, t_grid: np.ndarray) -> np.ndarray:
    return np.column_stack([vx * t_grid, vy * t_grid])


def _rollout_ctrv(vx: float, vy: float, wz: float, t_grid: np.ndarray) -> np.ndarray:
    if abs(wz) < 1e-6:
        return _rollout_cv(vx, vy, t_grid)
    wt = wz * t_grid
    x = (vx * np.sin(wt) + vy * (np.cos(wt) - 1.0)) / wz
    y = (vx * (1.0 - np.cos(wt)) + vy * np.sin(wt)) / wz
    return np.column_stack([x, y])


def _summarize_errors(
    l2_matrix: np.ndarray,
    kappas: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, float]:
    l2 = l2_matrix[valid_mask]
    k = kappas[valid_mask]
    if len(l2) == 0:
        return {"n": 0}
    return {
        "n": int(len(l2)),
        "ade_1s": float(np.mean(l2[:, :10])),
        "ade_2s": float(np.mean(l2[:, :20])),
        "ade_4s": float(np.mean(l2[:, :40])),
        "ade_6_4s": float(np.mean(l2)),
        "fde_6_4s": float(np.mean(l2[:, -1])),
        "curv_viol_pct": float(100.0 * np.mean(k > 0.25)),
        "curv_mean": float(np.mean(k)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-sequence & multi-horizon analysis of runs.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--run-names", nargs="*", default=None)
    args = parser.parse_args()

    data_root = resolve_data_root(args.data_root)
    records = load_manifest_records(
        data_root=data_root, split="val", subset=None, exclude_reversing=True
    )
    rec_by_id = {r["sample_id"]: r for r in records}
    spline = ClampedBSpline()
    t_grid = spline.t_grid

    # Precompute GT arrays, sequence IDs, turn flags, and zero-vision rollouts
    n = len(records)
    sample_ids = [r["sample_id"] for r in records]
    seq_ids = [r["seq_id"] for r in records]
    is_turn = np.array(
        [compute_nav_command(r["gt_traj_xy"]) != NAV_CMD_STRAIGHT for r in records],
        dtype=bool,
    )
    gt_all = np.stack([np.asarray(r["gt_traj_xy"], dtype=np.float64) for r in records], axis=0)

    seq_speeds: dict[str, list[float]] = defaultdict(list)
    cv_l2 = np.zeros((n, 64), dtype=np.float64)
    ctrv_l2 = np.zeros((n, 64), dtype=np.float64)
    for i, r in enumerate(records):
        vx = float(r.get("vx_mps", r["v0_ego"][0]))
        vy = float(r.get("vy_mps", r["v0_ego"][1]))
        wz = float(r.get("yaw_rate_rps", 0.0))
        seq_speeds[r["seq_id"]].append(float(np.hypot(vx, vy)))
        cv_l2[i] = np.linalg.norm(_rollout_cv(vx, vy, t_grid) - gt_all[i], axis=-1)
        ctrv_l2[i] = np.linalg.norm(_rollout_ctrv(vx, vy, wz, t_grid) - gt_all[i], axis=-1)

    models: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "CV": (cv_l2, np.zeros(n), np.ones(n, dtype=bool)),
        "CTRV": (ctrv_l2, np.zeros(n), np.ones(n, dtype=bool)),
    }

    if args.run_names:
        run_dirs = [args.runs_dir / name for name in args.run_names]
    else:
        run_dirs = sorted(
            p for p in args.runs_dir.iterdir()
            if p.is_dir() and (p / "val_predictions.jsonl").is_file()
        )

    id_to_idx = {sid: i for i, sid in enumerate(sample_ids)}
    for rdir in run_dirs:
        cfg = json.loads((rdir / "run_config.json").read_text(encoding="utf-8"))
        enc = cfg["encoding"]
        l2_mat = np.full((n, 64), np.nan, dtype=np.float64)
        max_k = np.full(n, np.nan, dtype=np.float64)
        valid = np.zeros(n, dtype=bool)
        with (rdir / "val_predictions.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                idx = id_to_idx.get(row["sample_id"])
                if idx is None or not row.get("valid_parse", False):
                    continue
                rec = rec_by_id[row["sample_id"]]
                v0 = np.array(
                    [float(rec.get("vx_mps", rec["v0_ego"][0])), float(rec.get("vy_mps", rec["v0_ego"][1]))],
                    dtype=np.float64,
                )
                pred_xy, kappa = decode_prediction_trajectory(
                    pred_text=row["pred_text"], v0_ego=v0, encoding=enc, spline=spline
                )
                l2_mat[idx] = np.linalg.norm(pred_xy - gt_all[idx], axis=-1)
                max_k[idx] = float(np.max(kappa)) if len(kappa) > 0 else 0.0
                valid[idx] = True
        models[rdir.name] = (l2_mat, max_k, valid)

    print("=== Multi-Horizon Overall (8,009 val clips) ===")
    header = f"{'Model':<44} {'ADE@1s':>7} {'ADE@2s':>7} {'ADE@4s':>7} {'ADE@6.4':>8} {'FDE@6.4':>8} {'K>0.25%':>8}"
    print(header)
    print("-" * len(header))
    for name, (l2, k, v) in models.items():
        s = _summarize_errors(l2, k, v)
        print(
            f"{name:<44} {s['ade_1s']:7.3f} {s['ade_2s']:7.3f} {s['ade_4s']:7.3f} "
            f"{s['ade_6_4s']:8.3f} {s['fde_6_4s']:8.3f} {s['curv_viol_pct']:7.2f}%"
        )

    print(f"\n=== Maneuver Slice: Straight (n={int(np.sum(~is_turn))}) vs Turn |theta|>15deg (n={int(np.sum(is_turn))}) ===")
    h2 = f"{'Model':<44} {'Str ADE':>8} {'Str FDE':>8} {'Turn ADE':>9} {'Turn FDE':>9}"
    print(h2)
    print("-" * len(h2))
    for name, (l2, k, v) in models.items():
        ss = _summarize_errors(l2, k, v & (~is_turn))
        st = _summarize_errors(l2, k, v & is_turn)
        print(
            f"{name:<44} {ss['ade_6_4s']:8.3f} {ss['fde_6_4s']:8.3f} "
            f"{st['ade_6_4s']:9.3f} {st['fde_6_4s']:9.3f}"
        )

    print("\n=== Per-Sequence ADE@6.4s (sorted by P90 speed) ===")
    unique_seqs = sorted(
        set(seq_ids),
        key=lambda sq: float(np.percentile(seq_speeds[sq], 90)),
    )
    seq_arr = np.array(seq_ids)
    model_names = list(models.keys())
    short_names = [m.replace("qwen3_vl_", "").replace("_lora_1000", "") for m in model_names]
    h3 = f"{'Sequence':<42} {'P90v':>5} {'N':>5} " + " ".join(f"{sn:>14}" for sn in short_names)
    print(h3)
    print("-" * len(h3))
    for sq in unique_seqs:
        mask = seq_arr == sq
        p90v = float(np.percentile(seq_speeds[sq], 90))
        vals = []
        for m in model_names:
            l2, k, v = models[m]
            s = _summarize_errors(l2, k, v & mask)
            vals.append(f"{s['ade_6_4s']:14.3f}")
        print(f"{sq:<42} {p90v:5.2f} {int(np.sum(mask)):5d} " + " ".join(vals))


if __name__ == "__main__":
    main()
