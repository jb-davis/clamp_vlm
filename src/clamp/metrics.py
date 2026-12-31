"""Trajectory evaluation metrics and greedy decoding configuration for clamp-vlm.

Computes:
    - Valid text parse rate
    - ADE@6.4s (mean / median / p95, meters)
    - FDE@6.4s (mean / median / p95, meters)
    - Max-curvature violation rate (kappa > max_curvature_inv_m, default 0.25 1/m = 4 m radius)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from clamp.bspline import (
    ClampedBSpline,
    DEFAULT_HORIZON_S,
    DEFAULT_NUM_STEPS,
    decode_bspline_text,
    decode_emma_dense,
)

DEFAULT_MAX_CURVATURE_INV_M: float = 0.25  # 4.0 m min turning radius (Yamaha Viking ATV)
DEFAULT_CURVATURE_SPEED_EPS: float = 0.25  # m/s guard below which curvature is defined as 0.0

GREEDY_DECODE_KWARGS: dict[str, Any] = {
    "do_sample": False,
}

# OpenAI/vLLM serving equivalent (do NOT pass directly to HF Transformers GenerationConfig)
SERVING_GREEDY_DECODE_KWARGS: dict[str, Any] = {
    "temperature": 0.0,
    "presence_penalty": 0.0,
}

VALID_ENCODINGS: tuple[str, ...] = ("bspline_6int", "emma_dense")


def max_tokens_for_encoding(encoding: str) -> int:
    """Return safe greedy generation token budget (Qwen tokenizers split each digit into 1 token)."""
    if encoding not in VALID_ENCODINGS:
        raise ValueError(f"Unknown encoding {encoding!r}; expected one of {VALID_ENCODINGS}")
    return 48 if encoding == "bspline_6int" else 320


@dataclass(frozen=True)
class SampleEvalResult:
    """Evaluation output for one predicted trajectory text."""

    sample_id: str
    pred_text: str
    valid_parse: bool
    ade_m: float | None
    fde_m: float | None
    max_curvature: float | None
    curvature_violated: bool | None
    error: str | None = None


def discrete_trajectory_curvature(
    traj_xy: np.ndarray,
    dt: float = 0.1,
    speed_eps: float = DEFAULT_CURVATURE_SPEED_EPS,
    p0: Sequence[float] | np.ndarray = (0.0, 0.0),
) -> np.ndarray:
    """Compute unsigned discrete curvature kappa(t) in 1/m for dense waypoints.

    Prepends ego anchor p0 at t=0 so first-step derivatives are well-defined.
    """
    pts = np.asarray(traj_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
        raise ValueError(f"traj_xy must have shape (T>=2, 2), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("traj_xy must contain only finite values")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    if not np.isfinite(speed_eps) or speed_eps <= 0.0:
        raise ValueError(f"speed_eps must be finite and > 0, got {speed_eps}")

    anchor = np.asarray(p0, dtype=np.float64).reshape(1, 2)
    if not np.all(np.isfinite(anchor)):
        raise ValueError("p0 must contain only finite values")
    full = np.concatenate([anchor, pts], axis=0)  # (T+1, 2)
    vel = np.gradient(full, dt, axis=0)[1:]       # (T, 2)
    acc = np.gradient(vel, dt, axis=0)            # (T, 2)

    speed = np.linalg.norm(vel, axis=-1)
    cross = np.abs(vel[:, 0] * acc[:, 1] - vel[:, 1] * acc[:, 0])
    kappa = np.zeros_like(speed)
    moving = speed >= speed_eps
    kappa[moving] = cross[moving] / (speed[moving] ** 3)
    return kappa


def decode_prediction_trajectory(
    pred_text: str,
    v0_ego: Sequence[float] | np.ndarray,
    encoding: str = "bspline_6int",
    spline: ClampedBSpline | None = None,
    emma_stride: int = 4,
    speed_eps: float = DEFAULT_CURVATURE_SPEED_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode model text output into `(traj_xy, curvature_1_per_m)`.

    Raises:
        ValueError: If `pred_text` fails strict parsing for `encoding`.
    """
    if encoding not in VALID_ENCODINGS:
        raise ValueError(f"Unknown encoding {encoding!r}; expected one of {VALID_ENCODINGS}")

    sp = spline if spline is not None else ClampedBSpline(
        num_steps=DEFAULT_NUM_STEPS, horizon_s=DEFAULT_HORIZON_S
    )

    if encoding == "bspline_6int":
        c_free = decode_bspline_text(pred_text)
        ctrl = sp.assemble_control_points(c_free=c_free, v0_ego=v0_ego)
        traj_xy = sp.evaluate(ctrl)
        kappa = sp.evaluate_curvature(ctrl, speed_eps=speed_eps)
        return traj_xy, kappa

    traj_xy = decode_emma_dense(pred_text, num_steps=sp.num_steps, stride=emma_stride)
    # Compute discrete curvature on the NATIVE un-interpolated waypoints (dt = sp.dt * stride)
    # rather than linearly-interpolated 64-step chords (whose piecewise-linear kinks inflate
    # discrete curvature by ~2x on smooth legal turns).
    if emma_stride > 1:
        pts_native = traj_xy[emma_stride - 1 :: emma_stride]
        kappa = discrete_trajectory_curvature(
            pts_native, dt=sp.dt * emma_stride, speed_eps=speed_eps
        )
    else:
        kappa = discrete_trajectory_curvature(traj_xy, dt=sp.dt, speed_eps=speed_eps)
    return traj_xy, kappa


def evaluate_single_prediction(
    pred_text: str,
    gt_traj_xy: np.ndarray,
    v0_ego: Sequence[float] | np.ndarray,
    encoding: str = "bspline_6int",
    sample_id: str = "",
    spline: ClampedBSpline | None = None,
    max_curvature_inv_m: float = DEFAULT_MAX_CURVATURE_INV_M,
    emma_stride: int = 4,
    speed_eps: float = DEFAULT_CURVATURE_SPEED_EPS,
) -> SampleEvalResult:
    """Evaluate one model text prediction against ground-truth future waypoints."""
    if encoding not in VALID_ENCODINGS:
        raise ValueError(f"Unknown encoding {encoding!r}; expected one of {VALID_ENCODINGS}")
    if not np.isfinite(speed_eps) or speed_eps <= 0.0:
        raise ValueError(f"speed_eps must be finite and > 0, got {speed_eps}")
    if not np.isfinite(max_curvature_inv_m) or max_curvature_inv_m <= 0.0:
        raise ValueError(
            f"max_curvature_inv_m must be finite and > 0, got {max_curvature_inv_m}"
        )
    if emma_stride <= 0:
        raise ValueError(f"emma_stride must be > 0, got {emma_stride}")

    gt = np.asarray(gt_traj_xy, dtype=np.float64)
    try:
        pred_xy, kappa = decode_prediction_trajectory(
            pred_text=pred_text,
            v0_ego=v0_ego,
            encoding=encoding,
            spline=spline,
            emma_stride=emma_stride,
            speed_eps=speed_eps,
        )
    except ValueError as exc:
        return SampleEvalResult(
            sample_id=sample_id,
            pred_text=pred_text,
            valid_parse=False,
            ade_m=None,
            fde_m=None,
            max_curvature=None,
            curvature_violated=None,
            error=str(exc),
        )

    if pred_xy.shape != gt.shape:
        raise ValueError(f"Decoded trajectory shape {pred_xy.shape} != gt shape {gt.shape}")

    l2 = np.linalg.norm(pred_xy - gt, axis=-1)
    ade = float(np.mean(l2))
    fde = float(l2[-1])
    max_k = float(np.max(kappa)) if len(kappa) > 0 else 0.0
    violated = bool(max_k > max_curvature_inv_m)

    return SampleEvalResult(
        sample_id=sample_id,
        pred_text=pred_text,
        valid_parse=True,
        ade_m=ade,
        fde_m=fde,
        max_curvature=max_k,
        curvature_violated=violated,
        error=None,
    )


def aggregate_trajectory_metrics(
    results: Sequence[SampleEvalResult],
    max_curvature_inv_m: float = DEFAULT_MAX_CURVATURE_INV_M,
) -> dict[str, Any]:
    """Aggregate per-sample results into headline VLM driving metrics."""
    n_total = len(results)
    if n_total == 0:
        return {
            "num_samples": 0,
            "num_valid": 0,
            "valid_parse_rate": 0.0,
            "ade_6_4s_mean": None,
            "ade_6_4s_median": None,
            "ade_6_4s_p95": None,
            "fde_6_4s_mean": None,
            "fde_6_4s_median": None,
            "fde_6_4s_p95": None,
            "max_curvature_threshold_inv_m": max_curvature_inv_m,
            "max_curvature_violation_rate": None,
            "max_curvature_mean": None,
            "max_curvature_p95": None,
        }

    valid = [r for r in results if r.valid_parse]
    n_valid = len(valid)
    parse_rate = float(n_valid / n_total)

    if n_valid == 0:
        return {
            "num_samples": n_total,
            "num_valid": 0,
            "valid_parse_rate": 0.0,
            "ade_6_4s_mean": None,
            "ade_6_4s_median": None,
            "ade_6_4s_p95": None,
            "fde_6_4s_mean": None,
            "fde_6_4s_median": None,
            "fde_6_4s_p95": None,
            "max_curvature_threshold_inv_m": max_curvature_inv_m,
            "max_curvature_violation_rate": None,
            "max_curvature_mean": None,
            "max_curvature_p95": None,
        }

    ades = np.array([r.ade_m for r in valid], dtype=np.float64)
    fdes = np.array([r.fde_m for r in valid], dtype=np.float64)
    kappas = np.array([r.max_curvature for r in valid], dtype=np.float64)
    viols = np.array([1.0 if r.curvature_violated else 0.0 for r in valid], dtype=np.float64)

    return {
        "num_samples": n_total,
        "num_valid": n_valid,
        "valid_parse_rate": parse_rate,
        "ade_6_4s_mean": float(np.mean(ades)),
        "ade_6_4s_median": float(np.median(ades)),
        "ade_6_4s_p95": float(np.percentile(ades, 95)),
        "fde_6_4s_mean": float(np.mean(fdes)),
        "fde_6_4s_median": float(np.median(fdes)),
        "fde_6_4s_p95": float(np.percentile(fdes, 95)),
        "max_curvature_threshold_inv_m": max_curvature_inv_m,
        "max_curvature_violation_rate": float(np.mean(viols)),
        "max_curvature_mean": float(np.mean(kappas)),
        "max_curvature_p95": float(np.percentile(kappas, 95)),
    }


def evaluate_predictions(
    pred_texts: Sequence[str],
    gt_trajs_xy: Sequence[np.ndarray],
    v0_egos: Sequence[Sequence[float] | np.ndarray],
    encoding: str = "bspline_6int",
    sample_ids: Sequence[str] | None = None,
    spline: ClampedBSpline | None = None,
    max_curvature_inv_m: float = DEFAULT_MAX_CURVATURE_INV_M,
    emma_stride: int = 4,
) -> tuple[dict[str, Any], list[SampleEvalResult]]:
    """Batch-evaluate model text predictions and return `(summary_metrics, per_sample_results)`."""
    if not (len(pred_texts) == len(gt_trajs_xy) == len(v0_egos)):
        raise ValueError("pred_texts, gt_trajs_xy, and v0_egos must have identical length")
    ids = list(sample_ids) if sample_ids is not None else [str(i) for i in range(len(pred_texts))]
    sp = spline if spline is not None else ClampedBSpline()

    results = [
        evaluate_single_prediction(
            pred_text=txt,
            gt_traj_xy=gt,
            v0_ego=v0,
            encoding=encoding,
            sample_id=sid,
            spline=sp,
            max_curvature_inv_m=max_curvature_inv_m,
            emma_stride=emma_stride,
        )
        for txt, gt, v0, sid in zip(pred_texts, gt_trajs_xy, v0_egos, ids)
    ]
    summary = aggregate_trajectory_metrics(results, max_curvature_inv_m=max_curvature_inv_m)
    return summary, results


def sanitize_greedy_generation_config(generation_config: Any) -> Any:
    """Configure a Transformers GenerationConfig for strict greedy decoding that passes validate(strict=True).

    Transformers v4/v5 rejects sampling-only parameters (`temperature != 1.0`, `top_p`, `top_k`,
    `min_p`, `typical_p`) when `do_sample=False` during `save_pretrained()` strict validation.
    """
    if generation_config is None:
        return None
    generation_config.do_sample = False
    for sampling_attr in ("temperature", "top_p", "top_k", "min_p", "typical_p"):
        if hasattr(generation_config, sampling_attr):
            setattr(generation_config, sampling_attr, None)
    if hasattr(generation_config, "presence_penalty"):
        generation_config.presence_penalty = 0.0
    if hasattr(generation_config, "repetition_penalty"):
        generation_config.repetition_penalty = 1.0
    return generation_config


def build_greedy_generation_kwargs(
    max_new_tokens: int,
    generation_config: Any = None,
) -> dict[str, Any]:
    """Return Transformers-safe greedy decoding kwargs (`do_sample=False`).

    Avoids passing `temperature=0.0` alongside `do_sample=False` (which triggers strict
    GenerationConfig validation errors) and only passes `presence_penalty=0.0` when
    explicitly supported by `generation_config`.
    """
    if max_new_tokens <= 0:
        raise ValueError(f"max_new_tokens must be > 0, got {max_new_tokens}")
    kwargs: dict[str, Any] = {
        "do_sample": False,
        "max_new_tokens": int(max_new_tokens),
    }
    if generation_config is not None and hasattr(generation_config, "presence_penalty"):
        kwargs["presence_penalty"] = 0.0
    return kwargs
