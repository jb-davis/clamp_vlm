"""Pack synced TartanDrive 2.0 frames + manifests or run Phase 1 B-spline verification.

Examples:
    # Phase 1 verification on 2 sequences (generates 25 overlay PNGs + oracle metrics):
    python scripts/01_pack_and_verify.py --max-seqs 2 --verify-only

    # Full pack of all 54 sequences at 5 Hz (--stride 2) into portable .tar for Linux GPUs:
    python scripts/01_pack_and_verify.py --stride 2 --tar-out artifacts/tartandrive2_packed.tar

    # Full pack into an extracted directory:
    python scripts/01_pack_and_verify.py --stride 2 --out-dir artifacts/packed
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import logging
import os
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import numpy as np
from PIL import Image

# Ensure local src/ is importable even without editable install
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from clamp.bspline import (
    ClampedBSpline,
    DEFAULT_HORIZON_S,
    DEFAULT_NUM_STEPS,
    dequantize_free_control_points,
    encode_emma_dense,
)
from clamp.tartandrive import (
    CameraModel,
    DEFAULT_MAX_STEP_SPEED_MPS,
    ImageTopicReader,
    SyncedClip,
    _resolve_topic_path,
    discover_tartandrive_sequences,
    load_synced_sequence,
)

logger = logging.getLogger(__name__)

DEFAULT_RAW_ROOT = Path(r"C:\Users\J\Desktop\offroad_spline_irl\data\tartandrive2")
SUBSET_SIZES: tuple[int, ...] = (50, 250, 1000)


def resize_frame_no_crop(img: Image.Image, width: int, height: int) -> Image.Image:
    """Resize wide-aspect frame directly to (width, height) without square center-crop."""
    if img.size == (width, height):
        return img
    return img.resize((width, height), resample=Image.Resampling.LANCZOS)


def deterministic_run_split(
    seq_ids: list[str],
    val_ratio: float = 0.14,
    seed: int = 42,
    seq_p90_speeds: dict[str, float] | None = None,
) -> tuple[list[str], list[str]]:
    """Deterministic sequence-level train/val split, stratified by P90 speed when provided."""
    if val_ratio < 0.0 or val_ratio >= 1.0:
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")
    n = len(seq_ids)
    if n <= 1 or val_ratio == 0.0:
        return list(seq_ids), []
    n_val = max(1, int(round(n * val_ratio)))
    if n_val >= n:
        n_val = n - 1

    rng = np.random.default_rng(seed)
    if seq_p90_speeds is not None:
        # Sort sequences by (P90 speed, seq_id) and pick 1 sequence per quantile stratum
        ordered = sorted(seq_ids, key=lambda s: (float(seq_p90_speeds.get(s, 0.0)), s))
        strata = np.array_split(np.arange(n), n_val)
        val_set: set[str] = set()
        for stratum in strata:
            if len(stratum) == 0:
                continue
            pick = int(rng.choice(stratum))
            val_set.add(ordered[pick])
    else:
        perm = rng.permutation(n)
        val_set = {seq_ids[i] for i in perm[:n_val]}

    train_seqs = [s for s in seq_ids if s not in val_set]
    val_seqs = [s for s in seq_ids if s in val_set]
    return train_seqs, val_seqs


def build_train_subsets(
    train_sample_ids: list[str],
    seed: int = 42,
) -> dict[str, list[str]]:
    """Create deterministic 50, 250, 1000, and full training subsets."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_sample_ids))
    ordered = [train_sample_ids[i] for i in perm]
    subsets: dict[str, list[str]] = {}
    for k in SUBSET_SIZES:
        subsets[str(k)] = sorted(ordered[: min(k, len(ordered))])
    subsets["full"] = list(train_sample_ids)
    return subsets


def _draw_valid_polylines(
    canvas: np.ndarray,
    uv: np.ndarray,
    valid: np.ndarray,
    color: tuple[int, int, int],
    thickness: int,
    dashed: bool = False,
) -> None:
    """Draw contiguous `valid=True` runs separately so frustum exits never draw bogus chords."""
    n = len(valid)
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        start = i
        while i < n and valid[i]:
            i += 1
        seg = [(int(round(uv[k, 0])), int(round(uv[k, 1]))) for k in range(start, i)]
        if len(seg) < 2:
            continue
        if not dashed:
            cv2.polylines(
                canvas,
                [np.array(seg, dtype=np.int32)],
                isClosed=False,
                color=color,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )
        else:
            for j in range(0, len(seg) - 1, 2):
                cv2.line(
                    canvas,
                    seg[j],
                    seg[j + 1],
                    color=color,
                    thickness=thickness,
                    lineType=cv2.LINE_AA,
                )


def interpolate_control_point_z(gt_3d: np.ndarray, spline: ClampedBSpline) -> np.ndarray:
    """Interpolate road-surface elevation z at free control knots using Greville abscissae.

    Avoids assuming monotonic longitudinal x (works accurately on U-turns and reverses).
    """
    u_anchor = np.concatenate([[spline.knots[0]], spline.u_grid])
    z_anchor = np.concatenate([[0.0], gt_3d[:, 2]])
    return np.interp(spline.greville_u[2:], u_anchor, z_anchor)


def render_verification_overlay(
    rgb_img: Image.Image,
    clip: SyncedClip,
    spline: ClampedBSpline,
    cam: CameraModel,
    c_free_quant: np.ndarray,
    bspline_text: str,
    traj_quant_xy: np.ndarray,
    ade_m: float,
    fde_m: float,
    clipped: bool,
) -> np.ndarray:
    """Render side-by-side (Camera Reprojection | Ego FLU BEV) overlay as BGR uint8 array."""
    img_bgr = cv2.cvtColor(np.asarray(rgb_img), cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]

    gt_3d = clip.traj_ego_3d
    q_3d = np.column_stack([traj_quant_xy, gt_3d[:, 2]])

    uv_gt, valid_gt = cam.project_ego_flu(gt_3d)
    uv_q, valid_q = cam.project_ego_flu(q_3d)

    c_z = interpolate_control_point_z(gt_3d, spline)
    c_q_3d = np.column_stack([c_free_quant, c_z])
    uv_ctrl, valid_ctrl = cam.project_ego_flu(c_q_3d)

    _draw_valid_polylines(img_bgr, uv_gt, valid_gt, color=(40, 230, 40), thickness=3, dashed=False)
    _draw_valid_polylines(img_bgr, uv_q, valid_q, color=(0, 120, 255), thickness=2, dashed=True)

    for idx_k, ((u, v), ok) in enumerate(zip(uv_ctrl, valid_ctrl), start=2):
        if ok and 0 <= u < w and 0 <= v < h:
            pt = (int(round(u)), int(round(v)))
            cv2.circle(img_bgr, pt, 5, (0, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(img_bgr, pt, 5, (0, 0, 0), 1, lineType=cv2.LINE_AA)
            cv2.putText(
                img_bgr,
                f"C{idx_k}",
                (pt[0] + 6, pt[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

    overlay = img_bgr.copy()
    cv2.rectangle(overlay, (6, 6), (w - 6, 68), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, img_bgr, 0.35, 0.0, img_bgr)

    clip_tag = " [CLIPPED]" if clipped else ""
    seq_short = clip.seq_id if len(clip.seq_id) <= 34 else clip.seq_id[:31] + "..."
    cv2.putText(
        img_bgr,
        f"{seq_short} | f={clip.frame_idx:06d} | v0=({clip.v0_ego[0]:.2f},{clip.v0_ego[1]:.2f}) m/s",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        img_bgr,
        f"6-int: {bspline_text}{clip_tag} | ADE={ade_m:.3f}m FDE={fde_m:.3f}m",
        (12, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (0, 220, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        img_bgr,
        "GREEN: Raw GT (6.4s)   ORANGE-DASH: Quantized 6-int B-Spline   YELLOW: C2-C4",
        (12, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (200, 255, 200),
        1,
        cv2.LINE_AA,
    )

    bev_w = h
    bev = np.full((h, bev_w, 3), 24, dtype=np.uint8)

    max_x = max(15.0, float(np.max(gt_3d[:, 0])) + 3.0, float(np.max(c_free_quant[:, 0])) + 3.0)
    max_y = max(
        8.0,
        float(np.max(np.abs(gt_3d[:, 1]))) + 2.0,
        float(np.max(np.abs(c_free_quant[:, 1]))) + 2.0,
    )
    scale = min((h - 50) / max_x, (bev_w / 2 - 20) / max_y)
    ox = bev_w // 2
    oy = h - 24

    def _flu_to_bev(xy: np.ndarray) -> tuple[int, int]:
        px = int(round(ox - xy[1] * scale))
        py = int(round(oy - xy[0] * scale))
        return (px, py)

    grid_step = 5
    for xm in range(0, int(max_x) + grid_step, grid_step):
        _, py = _flu_to_bev(np.array([xm, 0.0]))
        if 20 <= py < h:
            cv2.line(bev, (10, py), (bev_w - 10, py), (50, 50, 50), 1)
            cv2.putText(
                bev, f"{xm}m", (6, py - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (140, 140, 140), 1
            )
    for ym in range(-int(max_y), int(max_y) + 1, grid_step):
        px, _ = _flu_to_bev(np.array([0.0, ym]))
        if 10 <= px < bev_w - 10:
            cv2.line(bev, (px, 24), (px, h - 10), (50, 50, 50), 1)

    cv2.line(bev, (ox, 24), (ox, oy), (90, 90, 90), 1)
    cv2.line(bev, (10, oy), (bev_w - 10, oy), (90, 90, 90), 1)

    gt_bev = np.array([_flu_to_bev(p) for p in gt_3d[:, :2]], dtype=np.int32)
    q_bev = np.array([_flu_to_bev(p) for p in traj_quant_xy], dtype=np.int32)
    cv2.polylines(bev, [gt_bev], False, (40, 230, 40), 2, cv2.LINE_AA)
    cv2.polylines(bev, [q_bev], False, (0, 120, 255), 2, cv2.LINE_AA)

    ctrl_all = spline.assemble_control_points(c_free_quant, v0_ego=clip.v0_ego)
    ctrl_bev = [_flu_to_bev(p) for p in ctrl_all]
    for idx_c, pt in enumerate(ctrl_bev):
        col = (255, 180, 60) if idx_c < 2 else (0, 255, 255)
        cv2.circle(bev, pt, 4, col, -1, cv2.LINE_AA)
        cv2.putText(
            bev,
            f"C{idx_c}",
            (pt[0] + 5, pt[1] - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            col,
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        bev,
        "Ego FLU BEV (+x up, +y left)",
        (10, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    return np.concatenate([img_bgr, bev], axis=1)


def _select_overlay_indices(
    clips: list[SyncedClip],
    quota: int,
) -> list[int]:
    """Select `quota` evenly spaced clip indices within one sequence, preferring speed >= 1 m/s."""
    if quota <= 0 or not clips:
        return []
    moving = [i for i, c in enumerate(clips) if c.speed_mps >= 1.0]
    pool = moving if len(moving) >= quota else list(range(len(clips)))
    positions = np.linspace(0, len(pool) - 1, num=min(quota, len(pool)))
    # Preserve deterministic order and deduplicate
    seen: set[int] = set()
    chosen: list[int] = []
    for p in positions:
        idx = pool[int(round(p))]
        if idx not in seen:
            seen.add(idx)
            chosen.append(idx)
    return chosen


def run_pack_and_verify(args: argparse.Namespace) -> dict[str, Any]:
    """Execute single-pass streaming verification and/or packing across selected sequences."""
    if args.max_seqs is not None and args.max_seqs <= 0:
        raise ValueError(f"--max-seqs must be > 0, got {args.max_seqs}")

    seq_dirs = discover_tartandrive_sequences(args.raw_root)
    if args.max_seqs is not None:
        seq_dirs = seq_dirs[: args.max_seqs]
    if not seq_dirs:
        raise RuntimeError(f"No TartanDrive 2.0 sequences found in {args.raw_root}")

    do_pack = not args.verify_only
    do_overlays = args.num_overlays > 0
    need_images = do_pack or do_overlays

    print(
        f"Processing {len(seq_dirs)} sequence(s) from {args.raw_root} "
        f"(stride={args.stride}, max_gap={args.max_gap_s}s)"
    )

    spline = ClampedBSpline(num_steps=DEFAULT_NUM_STEPS, horizon_s=DEFAULT_HORIZON_S)
    cam = CameraModel().scaled(args.width, args.height)

    # Distribute overlay quota across sequences so every sequence can be rendered in its single pass
    n_seqs = len(seq_dirs)
    overlay_quotas = [0] * n_seqs
    if do_overlays:
        base_q, rem_q = divmod(args.num_overlays, n_seqs)
        for idx_s in range(n_seqs):
            overlay_quotas[idx_s] = base_q + (1 if idx_s < rem_q else 0)
        args.overlay_dir.mkdir(parents=True, exist_ok=True)
        for old in args.overlay_dir.glob("overlay_*.png"):
            old.unlink()

    # Streaming scalar metric accumulators (counted only on kept/packed clips so stats match output)
    cont_ades: list[float] = []
    cont_fdes: list[float] = []
    quant_ades: list[float] = []
    quant_fdes: list[float] = []
    clipped_clips = 0
    clipped_x_low = 0
    clipped_x_high = 0
    clipped_y_low = 0
    clipped_y_high = 0
    clipped_coords_total = 0
    total_clips = 0
    c_min = np.full((3, 2), np.inf, dtype=np.float64)
    c_max = np.full((3, 2), -np.inf, dtype=np.float64)

    saved_overlays: list[Path] = []
    overlay_rank = 0

    tar_handle: tarfile.TarFile | None = None
    tar_tmp_path: Path | None = None
    raw_manifest_file = None
    raw_manifest_tmp_path: Path | None = None
    final_manifest_tmp_path: Path | None = None
    active_seq_ids: list[str] = []
    seq_p90_speeds: dict[str, float] = {}
    total_packed_samples = 0
    total_reversing_clips = 0
    total_slam_jump_drops = 0

    try:
        if do_pack:
            staging_dir = args.tar_out.parent if args.tar_out is not None else args.out_dir
            staging_dir.mkdir(parents=True, exist_ok=True)
            if args.tar_out is not None:
                fd, tmp_name = tempfile.mkstemp(
                    prefix=args.tar_out.name + ".",
                    suffix=".tmp",
                    dir=str(staging_dir),
                )
                os.close(fd)
                tar_tmp_path = Path(tmp_name)
                tar_handle = tarfile.open(tar_tmp_path, "w")

            # Stream raw manifest rows to a temp JSONL file; split labels are assigned
            # deterministically over ONLY non-empty active_seq_ids once all sequences finish.
            m_fd, m_tmp_name = tempfile.mkstemp(
                prefix="manifest_raw.", suffix=".jsonl.tmp", dir=str(staging_dir)
            )
            os.close(m_fd)
            raw_manifest_tmp_path = Path(m_tmp_name)
            raw_manifest_file = raw_manifest_tmp_path.open("w", encoding="utf-8", newline="\n")

        for seq_idx, seq_dir in enumerate(seq_dirs):
            img_topic = _resolve_topic_path(seq_dir, "image_left_color")
            if img_topic is None:
                logger.warning("Skipping %s: image_left_color not found", seq_dir.name)
                continue

            if need_images:
                reader_ctx = ImageTopicReader(img_topic)
                reader_ctx.__enter__()
            else:
                reader_ctx = None

            try:
                sync = load_synced_sequence(
                    seq_dir,
                    num_steps=DEFAULT_NUM_STEPS,
                    horizon_s=DEFAULT_HORIZON_S,
                    stride=args.stride,
                    max_gap_s=args.max_gap_s,
                    image_reader=reader_ctx,
                    max_step_speed_mps=args.max_step_speed_mps,
                )
                total_slam_jump_drops += sync.dropped_slam_jump
                print(
                    f"  [{sync.seq_id}] odom={sync.odom_source} frames={sync.total_frames} "
                    f"clips={len(sync.clips)} dropped(hist={sync.dropped_history_missing}, "
                    f"img_gap={sync.dropped_img_gap}, missing_img={sync.dropped_missing_image}, "
                    f"odom_bounds={sync.dropped_odom_bounds}, odom_gap={sync.dropped_odom_gap}, "
                    f"slam_jump={sync.dropped_slam_jump})"
                )

                if not sync.clips:
                    continue

                seq_fits: list[dict[str, Any]] = []
                for clip in sync.clips:
                    gt_xy = clip.traj_ego_xy
                    c_free_cont, q, traj_q = spline.fit_and_quantize(gt_xy, v0_ego=clip.v0_ego)
                    c_free_q = dequantize_free_control_points(q.ints)
                    traj_cont = spline.evaluate_from_free(c_free_cont, v0_ego=clip.v0_ego)

                    err_cont = np.linalg.norm(traj_cont - gt_xy, axis=-1)
                    err_quant = np.linalg.norm(traj_q - gt_xy, axis=-1)

                    seq_fits.append(
                        {
                            "clip": clip,
                            "c_free_cont": c_free_cont,
                            "c_free_quant": c_free_q,
                            "quant": q,
                            "traj_quant_xy": traj_q,
                            "ade_c": float(np.mean(err_cont)),
                            "fde_c": float(err_cont[-1]),
                            "ade_q": float(np.mean(err_quant)),
                            "fde_q": float(err_quant[-1]),
                        }
                    )

                overlay_local_indices = _select_overlay_indices(
                    sync.clips, overlay_quotas[seq_idx]
                )
                overlay_by_frame: dict[int, list[tuple[int, int]]] = {}
                for local_i in overlay_local_indices:
                    f_idx = sync.clips[local_i].frame_idx
                    overlay_by_frame.setdefault(f_idx, []).append((overlay_rank, local_i))
                    overlay_rank += 1

                needed_frames: set[int] = set(overlay_by_frame.keys())
                if do_pack:
                    for clip in sync.clips:
                        needed_frames.add(clip.frame_idx)
                        needed_frames.add(clip.prev_frame_idx)

                written_frames: set[int] = set()
                if need_images and needed_frames:
                    assert reader_ctx is not None
                    if do_pack and tar_handle is None:
                        (args.out_dir / "frames" / sync.seq_id).mkdir(parents=True, exist_ok=True)

                    def _process_frame(
                        item_pair: tuple[int, Image.Image],
                    ) -> tuple[int, Image.Image | None, bytes | None]:
                        f_i, p_im = item_pair
                        res_im = resize_frame_no_crop(p_im, args.width, args.height)
                        jpg_bytes: bytes | None = None
                        if do_pack:
                            buf = io.BytesIO()
                            res_im.save(
                                buf, format="JPEG", quality=args.jpeg_quality, optimize=True
                            )
                            jpg_bytes = buf.getvalue()
                        keep_img = res_im if f_i in overlay_by_frame else None
                        return f_i, keep_img, jpg_bytes

                    # Bounded batching with ThreadPoolExecutor keeps RAM O(batch) while
                    # parallelizing C-level Pillow PNG decode + LANCZOS resize + JPEG encode.
                    batch_size = max(1, int(args.encode_batch_size))
                    workers = max(1, int(args.workers))
                    batch_buf: list[tuple[int, Image.Image]] = []

                    def _flush_batch(
                        batch: list[tuple[int, Image.Image]],
                        pool: ThreadPoolExecutor | None,
                    ) -> None:
                        if not batch:
                            return
                        results = (
                            list(pool.map(_process_frame, batch))
                            if pool is not None
                            else [_process_frame(x) for x in batch]
                        )
                        for f_idx, resized_ov, jpeg_bytes in results:
                            if do_pack and jpeg_bytes is not None:
                                rel_posix = PurePosixPath(
                                    "frames", sync.seq_id, f"{f_idx:06d}.jpg"
                                ).as_posix()
                                if tar_handle is not None:
                                    ti = tarfile.TarInfo(name=rel_posix)
                                    ti.size = len(jpeg_bytes)
                                    ti.mode = 0o644
                                    tar_handle.addfile(ti, io.BytesIO(jpeg_bytes))
                                else:
                                    (args.out_dir / rel_posix).write_bytes(jpeg_bytes)
                                written_frames.add(f_idx)

                            if resized_ov is not None and f_idx in overlay_by_frame:
                                for assigned_rank, local_i in overlay_by_frame[f_idx]:
                                    item = seq_fits[local_i]
                                    clip = item["clip"]
                                    canvas_bgr = render_verification_overlay(
                                        rgb_img=resized_ov,
                                        clip=clip,
                                        spline=spline,
                                        cam=cam,
                                        c_free_quant=item["c_free_quant"],
                                        bspline_text=item["quant"].text,
                                        traj_quant_xy=item["traj_quant_xy"],
                                        ade_m=item["ade_q"],
                                        fde_m=item["fde_q"],
                                        clipped=item["quant"].any_clipped,
                                    )
                                    out_name = (
                                        f"overlay_{assigned_rank:02d}_{clip.seq_id}_{clip.frame_idx:06d}.png"
                                    )
                                    out_path = args.overlay_dir / out_name
                                    cv2.imwrite(str(out_path), canvas_bgr)
                                    saved_overlays.append(out_path)

                    pool_ctx = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
                    try:
                        for pair in reader_ctx.iter_frames_in_storage_order(
                            needed_frames, skip_corrupt=True
                        ):
                            batch_buf.append(pair)
                            if len(batch_buf) >= batch_size:
                                _flush_batch(batch_buf, pool_ctx)
                                batch_buf.clear()
                        _flush_batch(batch_buf, pool_ctx)
                        batch_buf.clear()
                    finally:
                        if pool_ctx is not None:
                            pool_ctx.shutdown(wait=True)

                # Accumulate metrics and (in pack mode) emit rows ONLY for valid kept clips
                seq_emitted = 0
                seq_fwd_speeds: list[float] = []
                seq_all_speeds: list[float] = []
                for item in seq_fits:
                    clip = item["clip"]
                    if do_pack and (
                        clip.prev_frame_idx not in written_frames
                        or clip.frame_idx not in written_frames
                    ):
                        logger.warning(
                            "Dropping clip %s_%06d: missing/corrupt frame JPEG",
                            clip.seq_id,
                            clip.frame_idx,
                        )
                        continue

                    q = item["quant"]
                    is_rev = clip.is_reversing
                    if is_rev:
                        total_reversing_clips += 1
                    else:
                        seq_fwd_speeds.append(clip.speed_mps)
                    seq_all_speeds.append(clip.speed_mps)

                    cont_ades.append(item["ade_c"])
                    cont_fdes.append(item["fde_c"])
                    quant_ades.append(item["ade_q"])
                    quant_fdes.append(item["fde_q"])
                    total_clips += 1
                    c_min = np.minimum(c_min, item["c_free_cont"])
                    c_max = np.maximum(c_max, item["c_free_cont"])
                    if q.any_clipped:
                        clipped_clips += 1
                        clipped_coords_total += int(np.sum(q.clipped_mask))
                        clipped_x_low += int(np.sum(q.clipped_low_mask[:, 0]))
                        clipped_x_high += int(np.sum(q.clipped_high_mask[:, 0]))
                        clipped_y_low += int(np.sum(q.clipped_low_mask[:, 1]))
                        clipped_y_high += int(np.sum(q.clipped_high_mask[:, 1]))

                    if do_pack:
                        assert raw_manifest_file is not None
                        sample_id = f"{clip.seq_id}_{clip.frame_idx:06d}"
                        img_prev_rel = PurePosixPath(
                            "frames", clip.seq_id, f"{clip.prev_frame_idx:06d}.jpg"
                        ).as_posix()
                        img_curr_rel = PurePosixPath(
                            "frames", clip.seq_id, f"{clip.frame_idx:06d}.jpg"
                        ).as_posix()

                        row = {
                            "sample_id": sample_id,
                            "seq_id": clip.seq_id,
                            "split": "",
                            "frame_idx": clip.frame_idx,
                            "prev_frame_idx": clip.prev_frame_idx,
                            "timestamp": round(clip.timestamp, 6),
                            "dt_prev": round(clip.dt_prev, 4),
                            "odom_source": clip.odom_source,
                            "img_prev": img_prev_rel,
                            "img_curr": img_curr_rel,
                            "vx_mps": round(clip.vx_mps, 4),
                            "vy_mps": round(clip.vy_mps, 4),
                            "yaw_rate_rps": round(clip.yaw_rate_rps, 4),
                            "v0_ego": [
                                round(clip.vx_mps, 4),
                                round(clip.vy_mps, 4),
                            ],
                            "speed_mps": round(clip.speed_mps, 4),
                            "is_reversing": is_rev,
                            "c_free_m": np.round(item["c_free_cont"], 4).tolist(),
                            "bspline_text": q.text,
                            "emma_dense_text": encode_emma_dense(clip.traj_ego_xy, stride=4),
                            "gt_traj_xy": np.round(clip.traj_ego_xy, 4).tolist(),
                            "clipped": q.any_clipped,
                        }
                        raw_manifest_file.write(json.dumps(row) + "\n")
                        seq_emitted += 1
                        total_packed_samples += 1

                if do_pack:
                    if seq_emitted > 0:
                        active_seq_ids.append(sync.seq_id)
                        speed_pool = seq_fwd_speeds if seq_fwd_speeds else seq_all_speeds
                        seq_p90_speeds[sync.seq_id] = round(
                            float(np.percentile(speed_pool, 90)), 4
                        )
                    if tar_handle is not None:
                        tar_handle.members.clear()
            finally:
                if reader_ctx is not None:
                    reader_ctx.__exit__(None, None, None)

        if total_clips == 0 or (do_pack and total_packed_samples == 0):
            raise RuntimeError("Zero valid clips extracted/packed across selected sequences!")

        cont_ades_arr = np.array(cont_ades)
        cont_fdes_arr = np.array(cont_fdes)
        quant_ades_arr = np.array(quant_ades)
        quant_fdes_arr = np.array(quant_fdes)
        clip_rate_pct = 100.0 * clipped_clips / total_clips
        coord_clip_rate_pct = 100.0 * clipped_coords_total / (total_clips * 6)

        print("\n=== Clamped Cubic B-Spline Oracle Verification ===")
        print(f"  Sequences evaluated         : {len(seq_dirs)}")
        print(
            f"  Total valid clips           : {total_clips} "
            f"(reversing={total_reversing_clips}, slam_jump_dropped={total_slam_jump_drops})"
        )
        print(
            f"  Continuous oracle ADE@6.4s  : mean={cont_ades_arr.mean():.4f} m, "
            f"median={np.median(cont_ades_arr):.4f} m, p95={np.percentile(cont_ades_arr, 95):.4f} m"
        )
        print(
            f"  Continuous oracle FDE@6.4s  : mean={cont_fdes_arr.mean():.4f} m, "
            f"median={np.median(cont_fdes_arr):.4f} m, p95={np.percentile(cont_fdes_arr, 95):.4f} m"
        )
        print(
            f"  Quantized 6-int ADE@6.4s    : mean={quant_ades_arr.mean():.4f} m, "
            f"median={np.median(quant_ades_arr):.4f} m, p95={np.percentile(quant_ades_arr, 95):.4f} m"
        )
        print(
            f"  Quantized 6-int FDE@6.4s    : mean={quant_fdes_arr.mean():.4f} m, "
            f"median={np.median(quant_fdes_arr):.4f} m, p95={np.percentile(quant_fdes_arr, 95):.4f} m"
        )
        print(
            f"  Integer clipping rate       : {clipped_clips}/{total_clips} clips ({clip_rate_pct:.4f}%), "
            f"{clipped_coords_total}/{total_clips * 6} coords ({coord_clip_rate_pct:.4f}%)"
        )
        print(
            f"    Clip breakdown            : x<-40m: {clipped_x_low}, x>159.8m: {clipped_x_high}, "
            f"y<-50m: {clipped_y_low}, y>49.9m: {clipped_y_high}"
        )
        print("  Fitted [C2, C3, C4] range (meters):")
        for idx_k, name in enumerate(("C2", "C3", "C4")):
            print(
                f"    {name}: x in [{c_min[idx_k, 0]:+7.2f}, {c_max[idx_k, 0]:+7.2f}] m, "
                f"y in [{c_min[idx_k, 1]:+7.2f}, {c_max[idx_k, 1]:+7.2f}] m"
            )

        if saved_overlays:
            saved_overlays.sort()
            print(
                f"\nSaved {len(saved_overlays)} verification overlays to {args.overlay_dir.resolve()}:"
            )
            for p in saved_overlays:
                print(f"  {p.as_posix()}")

        if do_pack:
            assert raw_manifest_file is not None and raw_manifest_tmp_path is not None
            raw_manifest_file.close()
            raw_manifest_file = None

            # Speed-stratified sequence-level split over ONLY non-empty active sequences
            active_train_seqs, active_val_seqs = deterministic_run_split(
                active_seq_ids,
                val_ratio=args.val_ratio,
                seed=args.seed,
                seq_p90_speeds=seq_p90_speeds,
            )
            val_seq_set = set(active_val_seqs)
            train_forward_ids: list[str] = []
            train_all_ids: list[str] = []
            val_forward_ids: list[str] = []
            val_all_ids: list[str] = []

            staging_dir = args.tar_out.parent if args.tar_out is not None else args.out_dir
            if tar_handle is not None:
                fm_fd, fm_name = tempfile.mkstemp(
                    prefix="manifest.", suffix=".jsonl.tmp", dir=str(staging_dir)
                )
                os.close(fm_fd)
                final_manifest_tmp_path = Path(fm_name)
                final_manifest_path = final_manifest_tmp_path
            else:
                final_manifest_path = args.out_dir / "manifest.jsonl"

            # Stream-rewrite manifest line-by-line (O(1) RAM) with finalized train/val splits
            with (
                raw_manifest_tmp_path.open("r", encoding="utf-8") as src_f,
                final_manifest_path.open("w", encoding="utf-8", newline="\n") as dst_f,
            ):
                for line in src_f:
                    row = json.loads(line)
                    split = "val" if row["seq_id"] in val_seq_set else "train"
                    row["split"] = split
                    dst_f.write(json.dumps(row) + "\n")
                    sid = row["sample_id"]
                    is_rev = bool(row.get("is_reversing", False))
                    if split == "train":
                        train_all_ids.append(sid)
                        if not is_rev:
                            train_forward_ids.append(sid)
                    else:
                        val_all_ids.append(sid)
                        if not is_rev:
                            val_forward_ids.append(sid)

            splits_payload = {
                "seed": args.seed,
                "val_ratio": args.val_ratio,
                "stratified_by": "seq_p90_speed_mps",
                "stride": args.stride,
                "max_step_speed_mps": args.max_step_speed_mps,
                "image_size_wh": [args.width, args.height],
                "jpeg_quality": args.jpeg_quality,
                "manifest": PurePosixPath("manifest.jsonl").as_posix(),
                "train_seqs": active_train_seqs,
                "val_seqs": active_val_seqs,
                "seq_p90_speed_mps": seq_p90_speeds,
                "num_train_samples": len(train_all_ids),
                "num_train_forward_samples": len(train_forward_ids),
                "num_train_reversing_samples": len(train_all_ids) - len(train_forward_ids),
                "num_val_samples": len(val_all_ids),
                "num_val_forward_samples": len(val_forward_ids),
                "num_val_reversing_samples": len(val_all_ids) - len(val_forward_ids),
                "train_subsets": build_train_subsets(train_forward_ids, seed=args.seed),
                "val_sample_ids": val_forward_ids,
                "val_all_sample_ids": val_all_ids,
            }
            splits_bytes = (json.dumps(splits_payload, indent=2) + "\n").encode("utf-8")

            if tar_handle is not None:
                assert tar_tmp_path is not None and final_manifest_tmp_path is not None
                ti_m = tarfile.TarInfo(name=PurePosixPath("manifest.jsonl").as_posix())
                ti_m.size = final_manifest_tmp_path.stat().st_size
                ti_m.mode = 0o644
                with final_manifest_tmp_path.open("rb") as mf:
                    tar_handle.addfile(ti_m, mf)
                ti_s = tarfile.TarInfo(name=PurePosixPath("splits.json").as_posix())
                ti_s.size = len(splits_bytes)
                ti_s.mode = 0o644
                tar_handle.addfile(ti_s, io.BytesIO(splits_bytes))
                tar_handle.close()
                tar_handle = None
                os.replace(tar_tmp_path, args.tar_out)
                tar_tmp_path = None
                print(f"\nWrote portable archive to {args.tar_out} ({total_packed_samples} samples)")
            else:
                (args.out_dir / "splits.json").write_bytes(splits_bytes)
                print(f"\nWrote packed dataset to {args.out_dir} ({total_packed_samples} samples)")

        return {
            "total_clips": total_clips,
            "total_packed_samples": total_packed_samples,
            "quant_ade_mean": float(quant_ades_arr.mean()),
            "quant_fde_mean": float(quant_fdes_arr.mean()),
            "clipped_clips": clipped_clips,
            "saved_overlays": saved_overlays,
        }
    except BaseException:
        if tar_handle is not None:
            tar_handle.close()
            tar_handle = None
        if tar_tmp_path is not None and tar_tmp_path.exists():
            tar_tmp_path.unlink(missing_ok=True)
        raise
    finally:
        if raw_manifest_file is not None:
            raw_manifest_file.close()
        if tar_handle is not None:
            tar_handle.close()
        if raw_manifest_tmp_path is not None and raw_manifest_tmp_path.exists():
            raw_manifest_tmp_path.unlink(missing_ok=True)
        if final_manifest_tmp_path is not None and final_manifest_tmp_path.exists():
            final_manifest_tmp_path.unlink(missing_ok=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pack synced TartanDrive 2.0 clips or run Phase 1 B-spline verification."
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--max-seqs", type=int, default=None)
    parser.add_argument("--stride", type=int, default=2, help="Frame stride (2 => 5 Hz, 1 => 10 Hz)")
    parser.add_argument("--max-gap-s", type=float, default=0.25)
    parser.add_argument(
        "--max-step-speed-mps",
        type=float,
        default=DEFAULT_MAX_STEP_SPEED_MPS,
        help="Drop clips with pose step speed or odom speed > threshold across [t-0.5s, t+6.4s]",
    )
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--height", type=int, default=364)
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--val-ratio", type=float, default=0.14)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Worker threads for parallel resize + JPEG encoding during packing",
    )
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--overlay-dir", type=Path, default=Path("artifacts/verify_overlays"))
    parser.add_argument("--num-overlays", type=int, default=25)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/packed"))
    parser.add_argument(
        "--tar-out",
        type=Path,
        default=None,
        help="Optional portable .tar path combining frames + manifest.jsonl + splits.json",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_pack_and_verify(args)


if __name__ == "__main__":
    main()
