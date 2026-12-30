"""TartanDrive 2.0 sequence loader, odometry sync, and ego-frame trajectory builder.

Supports both extracted topic folders and per-topic `.tar` archives (such as
`image_left_color.tar`). Uses only NumPy + Pillow so it has zero heavy ML or
SciPy dependencies in lightweight packing environments.

Coordinate conventions:
    - Odometry quaternions in TartanDrive 2.0 are ROS scalar-last [qx, qy, qz, qw]
      representing R_world_from_body (ego FLU -> world).
    - `super_odom/odometry.npy` shape (N, 13):
        [px, py, pz, qx, qy, qz, qw, vx_body, vy_body, vz_body, wx, wy, wz]
      (linear velocity is in ego body FLU frame).
    - `gps_odom/odometry.npy` shape (M, 13):
        [px, py, pz, qx, qy, qz, qw, vx_world, vy_world, vz_world, wx, wy, wz]
      (linear velocity is in world frame; rotated into body FLU frame by R^T).
    - Ego FLU frame at t=0: +x forward, +y left, +z up.
"""

from __future__ import annotations

import io
import logging
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from clamp.bspline import DEFAULT_HORIZON_S, DEFAULT_NUM_STEPS

logger = logging.getLogger(__name__)

DEFAULT_MAX_GAP_S: float = 0.25
DEFAULT_HISTORY_DT_S: float = 0.5
DEFAULT_HISTORY_TOL_S: float = 0.15
DEFAULT_MAX_STEP_SPEED_MPS: float = 22.0

# Standard CMU AirLab TartanDrive MultiSense S21 left rectified color intrinsics (1024x544)
MULTISENSE_RAW_WIDTH: int = 1024
MULTISENSE_RAW_HEIGHT: int = 544
MULTISENSE_FX: float = 477.605
MULTISENSE_FY: float = 477.605
MULTISENSE_CX: float = 499.5
MULTISENSE_CY: float = 252.0

_FRAME_NUM_RE = re.compile(r"(\d+)$")
_VALID_ODOM_SOURCES = ("super_odom", "gps_odom")


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera intrinsics + approximate vehicle-to-camera extrinsics for overlays.

    In ego FLU (+x forward, +y left, +z up):
        - Camera sits at (cam_x_m, cam_y_m, cam_z_m) relative to the ground contact
          origin below the ego sensor frame, pitched downward by `pitch_deg` (positive = nose down).
        - Optical frame is (+X right, +Y down, +Z forward).
    """

    width: int = MULTISENSE_RAW_WIDTH
    height: int = MULTISENSE_RAW_HEIGHT
    fx: float = MULTISENSE_FX
    fy: float = MULTISENSE_FY
    cx: float = MULTISENSE_CX
    cy: float = MULTISENSE_CY
    cam_x_m: float = 0.45       # meters forward of ego origin
    cam_y_m: float = 0.105      # meters left of centerline (half 0.21 m stereo baseline)
    cam_z_m: float = 1.65       # meters above ground plane
    pitch_deg: float = 6.0      # downward camera pitch in degrees

    def scaled(self, new_width: int, new_height: int) -> CameraModel:
        sx = new_width / self.width
        sy = new_height / self.height
        return CameraModel(
            width=new_width,
            height=new_height,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            cam_x_m=self.cam_x_m,
            cam_y_m=self.cam_y_m,
            cam_z_m=self.cam_z_m,
            pitch_deg=self.pitch_deg,
        )

    def project_ego_flu(
        self,
        pts_ego: np.ndarray,
        z_ground_offset: float | None = None,
        min_depth_m: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project 2D or 3D points in ego FLU frame onto image pixel coordinates (u, v)."""
        pts = np.asarray(pts_ego, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] not in (2, 3):
            raise ValueError(f"pts_ego must have shape (N, 2) or (N, 3), got {pts.shape}")

        x_flu = pts[:, 0] - self.cam_x_m
        y_flu = pts[:, 1] - self.cam_y_m
        z_off = -self.cam_z_m if z_ground_offset is None else float(z_ground_offset)
        z_flu = (pts[:, 2] if pts.shape[1] == 3 else np.zeros_like(x_flu)) + z_off

        theta = np.deg2rad(self.pitch_deg)
        c, s = np.cos(theta), np.sin(theta)
        x_rot = c * x_flu - s * z_flu
        z_rot = s * x_flu + c * z_flu
        y_rot = y_flu

        X_cam = -y_rot
        Y_cam = -z_rot
        Z_cam = x_rot

        valid = Z_cam >= min_depth_m
        uv = np.full((len(pts), 2), np.nan, dtype=np.float64)
        if np.any(valid):
            u = self.fx * (X_cam[valid] / Z_cam[valid]) + self.cx
            v = self.fy * (Y_cam[valid] / Z_cam[valid]) + self.cy
            uv[valid, 0] = u
            uv[valid, 1] = v
            in_bounds = (
                (u >= -self.width * 0.5)
                & (u <= self.width * 1.5)
                & (v >= -self.height * 0.5)
                & (v <= self.height * 1.5)
            )
            valid[valid] = in_bounds
        return uv, valid


# ---------------------------------------------------------------------------
# Pure-NumPy SO(3) quaternion utilities (scalar-last [qx, qy, qz, qw])
# ---------------------------------------------------------------------------

def normalize_quats(q: np.ndarray) -> np.ndarray:
    q_arr = np.asarray(q, dtype=np.float64)
    norms = np.linalg.norm(q_arr, axis=-1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return q_arr / norms


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert scalar-last quaternion(s) [qx, qy, qz, qw] to 3x3 rotation matrix(es)."""
    qn = normalize_quats(q)
    qx, qy, qz, qw = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]

    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz

    R = np.empty(qn.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    R[..., 0, 1] = 2.0 * (xy - wz)
    R[..., 0, 2] = 2.0 * (xz + wy)
    R[..., 1, 0] = 2.0 * (xy + wz)
    R[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    R[..., 1, 2] = 2.0 * (yz - wx)
    R[..., 2, 0] = 2.0 * (xz - wy)
    R[..., 2, 1] = 2.0 * (yz + wx)
    R[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return R


def slerp_quats(t_src: np.ndarray, q_src: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """Vectorized spherical linear interpolation (SLERP) for scalar-last quaternions."""
    t_s = np.asarray(t_src, dtype=np.float64)
    q_s = normalize_quats(q_src)
    t_q = np.clip(np.asarray(t_query, dtype=np.float64), t_s[0], t_s[-1])

    idx_hi = np.searchsorted(t_s, t_q, side="right")
    idx_hi = np.clip(idx_hi, 1, len(t_s) - 1)
    idx_lo = idx_hi - 1

    dt = t_s[idx_hi] - t_s[idx_lo]
    alpha = np.where(dt > 0.0, (t_q - t_s[idx_lo]) / np.where(dt > 0.0, dt, 1.0), 0.0)
    alpha = np.clip(alpha, 0.0, 1.0)

    q0 = q_s[idx_lo]
    q1 = q_s[idx_hi].copy()

    dot = np.sum(q0 * q1, axis=-1)
    neg = dot < 0.0
    q1[neg] = -q1[neg]
    dot = np.clip(np.abs(dot), 0.0, 1.0)

    linear_mask = dot > 0.9995
    out = np.empty_like(q0)
    if np.any(linear_mask):
        a = alpha[linear_mask, None]
        out[linear_mask] = normalize_quats((1.0 - a) * q0[linear_mask] + a * q1[linear_mask])

    slerp_mask = ~linear_mask
    if np.any(slerp_mask):
        theta = np.arccos(dot[slerp_mask])
        sin_theta = np.sin(theta)
        a = alpha[slerp_mask]
        w0 = (np.sin((1.0 - a) * theta) / sin_theta)[:, None]
        w1 = (np.sin(a * theta) / sin_theta)[:, None]
        out[slerp_mask] = normalize_quats(w0 * q0[slerp_mask] + w1 * q1[slerp_mask])

    return out


# ---------------------------------------------------------------------------
# Topic readers (folder or .tar archive)
# ---------------------------------------------------------------------------

def _resolve_topic_path(seq_dir: Path, topic_name: str) -> Path | None:
    """Find topic as extracted directory or .tar/.tar.gz/.tgz archive."""
    for candidate in (
        seq_dir / topic_name,
        seq_dir / f"{topic_name}.tar",
        seq_dir / f"{topic_name}.tar.gz",
        seq_dir / f"{topic_name}.tgz",
    ):
        if candidate.exists():
            return candidate
    return None


def _parse_frame_index(filename: str) -> int | None:
    stem = Path(filename).stem
    m = _FRAME_NUM_RE.search(stem)
    if m is None:
        return None
    return int(m.group(1))


def _load_odom_topic(topic_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load (timestamps, odometry) from an extracted folder or .tar archive."""
    if topic_path.is_dir():
        ts = np.loadtxt(topic_path / "timestamps.txt", dtype=np.float64)
        odom = np.load(topic_path / "odometry.npy", allow_pickle=False).astype(np.float64)
    else:
        ts_arr = None
        odom_arr = None
        with tarfile.open(topic_path, "r:*") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                base = Path(m.name).name
                if base == "timestamps.txt":
                    f = tf.extractfile(m)
                    assert f is not None
                    with f:
                        ts_arr = np.loadtxt(io.BytesIO(f.read()), dtype=np.float64)
                elif base == "odometry.npy":
                    f = tf.extractfile(m)
                    assert f is not None
                    with f:
                        odom_arr = np.load(io.BytesIO(f.read()), allow_pickle=False).astype(
                            np.float64
                        )
                if ts_arr is not None and odom_arr is not None:
                    break
        if ts_arr is None or odom_arr is None:
            raise FileNotFoundError(f"Missing timestamps.txt or odometry.npy in {topic_path}")
        ts, odom = ts_arr, odom_arr

    ts = np.atleast_1d(ts).reshape(-1)
    if odom.ndim != 2 or odom.shape[1] < 10:
        raise ValueError(f"Unexpected odometry shape {odom.shape} in {topic_path}")
    if len(ts) != len(odom):
        n = min(len(ts), len(odom))
        ts = ts[:n]
        odom = odom[:n]

    # Filter non-finite rows (pose, velocity, and angular velocity when present) and zero-norm quats
    q_norms = np.linalg.norm(odom[:, 3:7], axis=1)
    check_cols = 13 if odom.shape[1] >= 13 else 10
    valid_rows = (
        np.isfinite(ts)
        & np.all(np.isfinite(odom[:, :check_cols]), axis=1)
        & (q_norms > 1e-6)
    )
    ts = ts[valid_rows]
    odom = odom[valid_rows]
    order = np.argsort(ts, kind="mergesort")
    ts = ts[order]
    odom = odom[order]

    if len(ts) > 1:
        keep = np.concatenate([[True], np.diff(ts) > 1e-9])
        ts = ts[keep]
        odom = odom[keep]
    return ts, odom


def load_image_timestamps(seq_dir: Path, topic_name: str = "image_left_color") -> tuple[Path, np.ndarray]:
    """Load 10 Hz timestamps from `image_left_color` folder or `.tar` archive.

    Streams tar headers and stops immediately upon finding `timestamps.txt` to avoid
    unnecessarily scanning all members when only timestamps are needed.
    """
    topic_path = _resolve_topic_path(seq_dir, topic_name)
    if topic_path is None:
        raise FileNotFoundError(f"Topic {topic_name!r} not found in {seq_dir}")

    if topic_path.is_dir():
        ts = np.loadtxt(topic_path / "timestamps.txt", dtype=np.float64)
    else:
        ts_arr = None
        with tarfile.open(topic_path, "r:*") as tf:
            for m in tf:
                if m.isfile() and Path(m.name).name == "timestamps.txt":
                    f = tf.extractfile(m)
                    assert f is not None
                    with f:
                        ts_arr = np.loadtxt(io.BytesIO(f.read()), dtype=np.float64)
                    break
        if ts_arr is None:
            raise FileNotFoundError(f"timestamps.txt not found inside {topic_path}")
        ts = ts_arr

    return topic_path, np.atleast_1d(ts).reshape(-1)


class ImageTopicReader:
    """Single-pass reader for `image_left_color` from either a directory or `.tar` archive.

    Indexes both `timestamps.txt` and all available image frame indices during `__enter__`
    so callers never need to scan the same `.tar` archive multiple times.
    """

    def __init__(self, topic_path: Path) -> None:
        self.topic_path = topic_path
        self._is_dir = topic_path.is_dir()
        self._tf: tarfile.TarFile | None = None
        self._dir_map: dict[int, Path] = {}
        self._tar_map: dict[int, tarfile.TarInfo] = {}
        self._ts_member: tarfile.TarInfo | None = None
        self._timestamps: np.ndarray | None = None

    def __enter__(self) -> ImageTopicReader:
        if self._is_dir:
            for p in self.topic_path.rglob("*"):
                if not p.is_file() or p.name.startswith("."):
                    continue
                if p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    idx = _parse_frame_index(p.name)
                    if idx is not None:
                        self._dir_map[idx] = p
        else:
            self._tf = tarfile.open(self.topic_path, "r:*")
            try:
                for m in self._tf.getmembers():
                    if not m.isfile():
                        continue
                    p_name = Path(m.name)
                    if p_name.name.startswith("."):
                        continue
                    if p_name.name == "timestamps.txt" and self._ts_member is None:
                        self._ts_member = m
                    elif p_name.suffix.lower() in (".png", ".jpg", ".jpeg"):
                        idx = _parse_frame_index(p_name.name)
                        if idx is not None:
                            self._tar_map[idx] = m
            except BaseException:
                self._tf.close()
                self._tf = None
                raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._tf is not None:
            self._tf.close()
            self._tf = None

    def available_indices(self) -> set[int]:
        return set(self._dir_map.keys()) if self._is_dir else set(self._tar_map.keys())

    def read_timestamps(self) -> np.ndarray:
        """Read `timestamps.txt` from the already-opened directory or `.tar` handle."""
        if self._timestamps is not None:
            return self._timestamps
        if self._is_dir:
            ts = np.loadtxt(self.topic_path / "timestamps.txt", dtype=np.float64)
        else:
            if self._tf is None or self._ts_member is None:
                raise FileNotFoundError(f"timestamps.txt not found inside {self.topic_path}")
            f = self._tf.extractfile(self._ts_member)
            assert f is not None
            with f:
                ts = np.loadtxt(io.BytesIO(f.read()), dtype=np.float64)
        self._timestamps = np.atleast_1d(ts).reshape(-1)
        return self._timestamps

    def read_rgb(self, frame_idx: int) -> Image.Image:
        """Read a single frame by index as an RGB PIL Image."""
        if self._is_dir:
            path = self._dir_map[frame_idx]
            with Image.open(path) as im:
                return im.convert("RGB")
        assert self._tf is not None
        member = self._tar_map[frame_idx]
        f = self._tf.extractfile(member)
        assert f is not None
        with f:
            with Image.open(io.BytesIO(f.read())) as im:
                return im.convert("RGB")

    def iter_frames_in_storage_order(
        self,
        frame_indices: set[int],
        skip_corrupt: bool = False,
    ) -> Iterator[tuple[int, Image.Image]]:
        """Yield (frame_idx, PIL.Image) in optimal sequential disk/tar order."""
        if self._is_dir:
            for idx in sorted(frame_indices):
                if idx not in self._dir_map:
                    continue
                try:
                    yield idx, self.read_rgb(idx)
                except Exception as exc:
                    if not skip_corrupt:
                        raise
                    logger.warning("Skipping corrupt image %s frame %d: %s", self.topic_path, idx, exc)
            return

        assert self._tf is not None
        members = [
            (self._tar_map[idx].offset_data, idx, self._tar_map[idx])
            for idx in frame_indices
            if idx in self._tar_map
        ]
        members.sort(key=lambda item: item[0])
        for _, idx, member in members:
            f = self._tf.extractfile(member)
            if f is None:
                continue
            try:
                with f:
                    raw_bytes = f.read()
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    yield idx, im.convert("RGB")
            except Exception as exc:
                if not skip_corrupt:
                    raise
                logger.warning("Skipping corrupt tar image %s frame %d: %s", self.topic_path, idx, exc)


# ---------------------------------------------------------------------------
# Sequence synchronization and clip extraction
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SyncedClip:
    """Single synced driving clip ready for B-spline fitting, verification, or packing."""

    seq_id: str
    frame_idx: int
    prev_frame_idx: int
    timestamp: float
    dt_prev: float
    odom_source: str
    v0_ego: np.ndarray        # (2,) [vx_body, vy_body] in m/s at t=0
    v0_ego_3d: np.ndarray     # (3,) [vx_body, vy_body, vz_body] in m/s at t=0
    traj_ego_3d: np.ndarray   # (T, 3) future poses at t=0.1..6.4 s in t=0 ego FLU frame
    yaw_rate_rps: float = 0.0 # signed ego yaw rate wz in rad/s (+ = turning left / CCW)

    @property
    def traj_ego_xy(self) -> np.ndarray:
        return self.traj_ego_3d[:, :2]

    @property
    def vx_mps(self) -> float:
        return float(self.v0_ego[0])

    @property
    def vy_mps(self) -> float:
        return float(self.v0_ego[1])

    @property
    def speed_mps(self) -> float:
        return float(np.hypot(self.v0_ego[0], self.v0_ego[1]))

    @property
    def is_reversing(self) -> bool:
        """True if trajectory reverses meaningfully behind ego origin."""
        x = self.traj_ego_3d[:, 0]
        return bool(x[-1] < -0.5 or float(np.min(x)) < -1.0)


@dataclass(frozen=True)
class SequenceSyncResult:
    """All valid clips and gap-drop diagnostics for one TartanDrive 2.0 sequence."""

    seq_id: str
    seq_dir: Path
    image_topic_path: Path
    odom_source: str
    total_frames: int
    clips: list[SyncedClip]
    dropped_img_gap: int
    dropped_odom_bounds: int
    dropped_odom_gap: int
    dropped_history_missing: int
    dropped_missing_image: int = 0
    dropped_slam_jump: int = 0


def discover_tartandrive_sequences(raw_root: Path) -> list[Path]:
    """Return sorted list of TartanDrive 2.0 sequence directories under raw_root."""
    seqs: list[Path] = []
    for entry in sorted(raw_root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        if _resolve_topic_path(entry, "image_left_color") is not None:
            seqs.append(entry)
    return seqs


def _odom_has_gap_in_intervals(
    odom_ts: np.ndarray,
    t_starts: np.ndarray,
    t_ends: np.ndarray,
    max_gap_s: float,
) -> np.ndarray:
    """Return boolean mask of intervals [t_start, t_end] overlapping any gap > max_gap_s.

    Runs in O(N log G) using sorted disjoint gap intervals (gap_starts[g], gap_ends[g]).
    An interval [t_start, t_end] overlaps at least one open gap (gs, ge) iff
    there exists g such that gs < t_end and ge > t_start.
    Because gs and ge are strictly increasing, this holds iff:
        searchsorted(gap_ends, t_starts, side="right") < searchsorted(gap_starts, t_ends, side="left")
    """
    n = len(t_starts)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if len(odom_ts) < 2:
        return np.ones(n, dtype=bool)

    dt = np.diff(odom_ts)
    gap_idx = np.flatnonzero(dt > max_gap_s)
    if len(gap_idx) == 0:
        return np.zeros(n, dtype=bool)

    gap_starts = odom_ts[gap_idx]
    gap_ends = odom_ts[gap_idx + 1]
    first_ge_after_start = np.searchsorted(gap_ends, t_starts, side="right")
    first_gs_not_before_end = np.searchsorted(gap_starts, t_ends, side="left")
    return first_ge_after_start < first_gs_not_before_end


def _extract_valid_image_candidates(
    img_ts: np.ndarray,
    stride: int,
    horizon_s: float,
    max_gap_s: float,
    history_dt_s: float,
    history_tol_s: float,
    available_frame_indices: set[int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Find candidate (frame_idx, prev_frame_idx, t0, dt_prev) from monotonic gap-free segments.

    Segments `img_ts` into maximal contiguous runs where timestamps are finite, strictly
    increasing, and consecutive steps satisfy `0 < dt <= max_gap_s`. Because lookups stay
    strictly inside each monotonic run, NaN timestamps, backward/forward spikes, duplicates,
    and camera blackouts straddling `t0 + horizon_s` can never leak across a segment boundary.
    """
    n = len(img_ts)
    candidate_indices = np.arange(0, n, stride, dtype=np.int64)
    if len(candidate_indices) == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, empty_f, empty_f, 0, 0, 0

    finite_mask = np.isfinite(img_ts)
    segments: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not finite_mask[i]:
            i += 1
            continue
        start = i
        i += 1
        while i < n and finite_mask[i]:
            dt = img_ts[i] - img_ts[i - 1]
            if dt <= 0.0 or dt > max_gap_s:
                break
            i += 1
        segments.append((start, i))

    seg_id_of = np.full(n, -1, dtype=np.int64)
    for s_id, (s_start, s_end) in enumerate(segments):
        seg_id_of[s_start:s_end] = s_id

    # Reserve tail slack ONLY for the final segment of the sequence; interior segments
    # end at an actual camera blackout/gap so zero overlap (1e-6 float eps) is enforced.
    final_tail_tol = min(0.15, max_gap_s)

    kept_frames_list: list[int] = []
    kept_prev_list: list[int] = []
    kept_t0_list: list[float] = []
    kept_dt_prev_list: list[float] = []

    dropped_hist = 0
    dropped_img_gap = 0
    dropped_missing_img = 0

    for c_idx in candidate_indices:
        s_id = int(seg_id_of[c_idx])
        if s_id < 0:
            dropped_img_gap += 1
            continue
        seg_start, seg_end = segments[s_id]
        seg_ts = img_ts[seg_start:seg_end]
        local_idx = int(c_idx) - seg_start
        t0 = float(seg_ts[local_idx])

        t_hist_target = t0 - history_dt_s
        if local_idx == 0 or t_hist_target < seg_ts[0] - history_tol_s:
            dropped_hist += 1
            continue
        pos = int(np.searchsorted(seg_ts[:local_idx], t_hist_target, side="left"))
        if pos >= local_idx:
            best_local = local_idx - 1
        elif pos == 0:
            best_local = 0
        else:
            best_local = (
                pos - 1
                if abs(seg_ts[pos - 1] - t_hist_target) < abs(seg_ts[pos] - t_hist_target)
                else pos
            )

        dt_prev = t0 - float(seg_ts[best_local])
        if abs(dt_prev - history_dt_s) > history_tol_s:
            dropped_hist += 1
            continue

        seg_tail_tol = final_tail_tol if seg_end == n else 1e-6
        if float(seg_ts[-1]) < t0 + horizon_s - seg_tail_tol:
            dropped_img_gap += 1
            continue

        prev_idx = seg_start + best_local
        if available_frame_indices is not None:
            if int(c_idx) not in available_frame_indices or prev_idx not in available_frame_indices:
                dropped_missing_img += 1
                continue

        kept_frames_list.append(int(c_idx))
        kept_prev_list.append(prev_idx)
        kept_t0_list.append(t0)
        kept_dt_prev_list.append(dt_prev)

    return (
        np.array(kept_frames_list, dtype=np.int64),
        np.array(kept_prev_list, dtype=np.int64),
        np.array(kept_t0_list, dtype=np.float64),
        np.array(kept_dt_prev_list, dtype=np.float64),
        dropped_hist,
        dropped_img_gap,
        dropped_missing_img,
    )


def _odom_has_speed_spike_in_intervals(
    odom_ts: np.ndarray,
    vel_src: np.ndarray,
    t_starts: np.ndarray,
    t_ends: np.ndarray,
    max_speed_mps: float,
) -> np.ndarray:
    """Return boolean mask of intervals whose bracketing odom samples contain ||v|| > max_speed_mps.

    Includes the immediate lower/upper bracketing odom timestamps consumed by `np.interp`
    at `t_start` and `t_end` so endpoint-bracketing velocity spikes cannot slip through.
    """
    if len(t_starts) == 0:
        return np.zeros(0, dtype=bool)
    v_norm = np.linalg.norm(vel_src, axis=1)
    bad_ts = odom_ts[v_norm > max_speed_mps]
    if len(bad_ts) == 0:
        return np.zeros(len(t_starts), dtype=bool)
    # Expand each [t_start, t_end] to its exact bracketing odom timestamps [odom_ts[lo_i], odom_ts[hi_i]]
    lo_idx = np.clip(np.searchsorted(odom_ts, t_starts, side="right") - 1, 0, len(odom_ts) - 1)
    hi_idx = np.clip(np.searchsorted(odom_ts, t_ends, side="left"), 0, len(odom_ts) - 1)
    lo = np.searchsorted(bad_ts, odom_ts[lo_idx], side="left")
    hi = np.searchsorted(bad_ts, odom_ts[hi_idx], side="right")
    return lo < hi


def _sync_clips_with_odom(
    seq_id: str,
    odom_source: str,
    odom_ts: np.ndarray,
    odom_arr: np.ndarray,
    cand_frames: np.ndarray,
    cand_prev: np.ndarray,
    cand_t0: np.ndarray,
    cand_dt_prev: np.ndarray,
    img_ts: np.ndarray,
    num_steps: int,
    horizon_s: float,
    max_gap_s: float,
    max_step_speed_mps: float | None = DEFAULT_MAX_STEP_SPEED_MPS,
) -> tuple[list[SyncedClip], int, int, int]:
    """Filter image-valid candidates against one odometry stream and interpolate clips."""
    if len(cand_frames) == 0 or len(odom_ts) < 2:
        return [], len(cand_frames), 0, 0

    t_prev_all = img_ts[cand_prev]
    t_end_all = cand_t0 + horizon_s
    in_odom_bounds = (t_prev_all >= odom_ts[0]) & (t_end_all <= odom_ts[-1])
    odom_gap_mask = _odom_has_gap_in_intervals(
        odom_ts, t_prev_all, t_end_all, max_gap_s=max_gap_s
    )

    dropped_odom_bounds = int(np.sum(~in_odom_bounds))
    dropped_odom_gap = int(np.sum(in_odom_bounds & odom_gap_mask))

    kept = np.flatnonzero(in_odom_bounds & (~odom_gap_mask))
    if len(kept) == 0:
        return [], dropped_odom_bounds, dropped_odom_gap, 0

    kept_frames = cand_frames[kept]
    kept_prev = cand_prev[kept]
    kept_t0 = cand_t0[kept]
    kept_t_prev = t_prev_all[kept]
    kept_dt_prev = cand_dt_prev[kept]
    kept_t_end = t_end_all[kept]
    n_clips = len(kept)

    dt_step = horizon_s / num_steps
    future_offsets = dt_step * np.arange(1, num_steps + 1, dtype=np.float64)

    pos_src = odom_arr[:, 0:3]
    quat_src = odom_arr[:, 3:7]
    vel_src = odom_arr[:, 7:10]
    wz_src = odom_arr[:, 12] if odom_arr.shape[1] >= 13 else None

    p0_w = np.stack([np.interp(kept_t0, odom_ts, pos_src[:, c]) for c in range(3)], axis=-1)
    q0 = slerp_quats(odom_ts, quat_src, kept_t0)
    R0 = quat_to_rotmat(q0)  # (N, 3, 3): body -> world

    v0_raw = np.stack([np.interp(kept_t0, odom_ts, vel_src[:, c]) for c in range(3)], axis=-1)
    if odom_source == "super_odom":
        v0_body_3d = v0_raw
    else:
        v0_body_3d = np.einsum("nji,nj->ni", R0, v0_raw)

    if wz_src is not None:
        yaw_rates = np.interp(kept_t0, odom_ts, wz_src)
    else:
        yaw_rates = np.zeros(n_clips, dtype=np.float64)

    t_future_flat = (kept_t0[:, None] + future_offsets[None, :]).reshape(-1)
    p_fut_w = np.stack(
        [np.interp(t_future_flat, odom_ts, pos_src[:, c]) for c in range(3)], axis=-1
    ).reshape(n_clips, num_steps, 3)

    # SLAM-jump filter across the full [t_prev, t0 + horizon_s] window:
    # 1) Reported odometry speed ||v|| > max_step_speed_mps anywhere in [t_prev, t0 + horizon_s]
    # 2) Finite-difference pose step speed ||p[k+1] - p[k]|| / dt > max_step_speed_mps across
    #    both lookback [t_prev..t0] (5 uniform steps) and future [t0..t0 + horizon_s] (num_steps)
    dropped_slam_jump = 0
    if max_step_speed_mps is not None:
        bad_vel = _odom_has_speed_spike_in_intervals(
            odom_ts, vel_src, kept_t_prev, kept_t_end, max_speed_mps=max_step_speed_mps
        )
        # Sample 5 uniform lookback intervals across [t_prev, t0]
        n_lb = 5
        lb_fracs = np.linspace(0.0, 1.0, n_lb + 1, dtype=np.float64)[:-1]  # 0, 0.2, 0.4, 0.6, 0.8
        t_lb = kept_t_prev[:, None] + (kept_t0 - kept_t_prev)[:, None] * lb_fracs[None, :]
        p_lb_w = np.stack(
            [np.interp(t_lb.reshape(-1), odom_ts, pos_src[:, c]) for c in range(3)], axis=-1
        ).reshape(n_clips, n_lb, 3)
        p_lb_chain = np.concatenate([p_lb_w, p0_w[:, None, :]], axis=1)  # (N, n_lb + 1, 3)
        dt_lb = np.maximum((kept_t0 - kept_t_prev) / n_lb, 1e-6)
        lb_speeds = np.linalg.norm(np.diff(p_lb_chain, axis=1), axis=-1) / dt_lb[:, None]

        p_fut_chain = np.concatenate([p0_w[:, None, :], p_fut_w], axis=1)  # (N, num_steps + 1, 3)
        fut_speeds = np.linalg.norm(np.diff(p_fut_chain, axis=1), axis=-1) / dt_step

        bad_step = (np.max(lb_speeds, axis=1) > max_step_speed_mps) | (
            np.max(fut_speeds, axis=1) > max_step_speed_mps
        )
        slam_bad = bad_vel | bad_step
        dropped_slam_jump = int(np.sum(slam_bad))
        if dropped_slam_jump > 0:
            good_mask = ~slam_bad
            kept_frames = kept_frames[good_mask]
            kept_prev = kept_prev[good_mask]
            kept_t0 = kept_t0[good_mask]
            kept_dt_prev = kept_dt_prev[good_mask]
            p0_w = p0_w[good_mask]
            R0 = R0[good_mask]
            v0_body_3d = v0_body_3d[good_mask]
            yaw_rates = yaw_rates[good_mask]
            p_fut_w = p_fut_w[good_mask]
            n_clips = len(kept_frames)

    if n_clips == 0:
        return [], dropped_odom_bounds, dropped_odom_gap, dropped_slam_jump

    dp_w = p_fut_w - p0_w[:, None, :]
    traj_ego_3d = np.einsum("ntj,njk->ntk", dp_w, R0)

    clips: list[SyncedClip] = []
    for i in range(n_clips):
        clips.append(
            SyncedClip(
                seq_id=seq_id,
                frame_idx=int(kept_frames[i]),
                prev_frame_idx=int(kept_prev[i]),
                timestamp=float(kept_t0[i]),
                dt_prev=float(kept_dt_prev[i]),
                odom_source=odom_source,
                v0_ego=v0_body_3d[i, :2].copy(),
                v0_ego_3d=v0_body_3d[i].copy(),
                traj_ego_3d=traj_ego_3d[i].copy(),
                yaw_rate_rps=float(yaw_rates[i]),
            )
        )
    return clips, dropped_odom_bounds, dropped_odom_gap, dropped_slam_jump


def load_synced_sequence(
    seq_dir: Path,
    num_steps: int = DEFAULT_NUM_STEPS,
    horizon_s: float = DEFAULT_HORIZON_S,
    stride: int = 1,
    max_gap_s: float = DEFAULT_MAX_GAP_S,
    history_dt_s: float = DEFAULT_HISTORY_DT_S,
    history_tol_s: float = DEFAULT_HISTORY_TOL_S,
    prefer_odom: str = "super_odom",
    image_reader: ImageTopicReader | None = None,
    available_frame_indices: set[int] | None = None,
    max_step_speed_mps: float | None = DEFAULT_MAX_STEP_SPEED_MPS,
) -> SequenceSyncResult:
    """Synchronize odometry onto 10 Hz `image_left_color` frames and extract ego FLU clips.

    - Uses `super_odom` by default with automatic fallback to `gps_odom` if `super_odom`
      is missing, unreadable, or yields zero synced clips while `gps_odom` yields clips.
    - Samples future 64 poses at exact `t0 + [0.1, 0.2, ..., 6.4]` s from high-rate odometry
      and transforms them into the `t=0` ego FLU frame (+x forward, +y left, +z up).
    - Drops any clip whose `[t_prev, t0 + horizon_s]` window crosses an image or odometry
      timestamp gap > `max_gap_s` (0.25 s), non-finite/non-monotonic image timestamps,
      or missing image files (when `image_reader` or `available_frame_indices` is provided).
    """
    if prefer_odom not in _VALID_ODOM_SOURCES:
        raise ValueError(
            f"prefer_odom must be one of {_VALID_ODOM_SOURCES}, got {prefer_odom!r}"
        )
    if stride <= 0:
        raise ValueError(f"stride must be > 0, got {stride}")
    if max_step_speed_mps is not None and (
        not np.isfinite(max_step_speed_mps) or max_step_speed_mps <= 0.0
    ):
        raise ValueError(f"max_step_speed_mps must be finite and > 0, got {max_step_speed_mps}")

    seq_id = seq_dir.name
    if image_reader is not None:
        image_topic_path = image_reader.topic_path
        img_ts = image_reader.read_timestamps()
        if available_frame_indices is None:
            available_frame_indices = image_reader.available_indices()
    else:
        image_topic_path, img_ts = load_image_timestamps(seq_dir, "image_left_color")
    total_frames = len(img_ts)

    (
        cand_frames,
        cand_prev,
        cand_t0,
        cand_dt_prev,
        dropped_hist,
        dropped_img_gap,
        dropped_missing_img,
    ) = _extract_valid_image_candidates(
        img_ts=img_ts,
        stride=stride,
        horizon_s=horizon_s,
        max_gap_s=max_gap_s,
        history_dt_s=history_dt_s,
        history_tol_s=history_tol_s,
        available_frame_indices=available_frame_indices,
    )

    odom_candidates = (
        ("super_odom", "gps_odom") if prefer_odom == "super_odom" else ("gps_odom", "super_odom")
    )

    # If zero image candidates survived, skip loading fallback odometry unnecessarily
    if len(cand_frames) == 0:
        avail_odom = next((c for c in odom_candidates if _resolve_topic_path(seq_dir, c) is not None), prefer_odom)
        return SequenceSyncResult(
            seq_id=seq_id,
            seq_dir=seq_dir,
            image_topic_path=image_topic_path,
            odom_source=avail_odom,
            total_frames=total_frames,
            clips=[],
            dropped_img_gap=dropped_img_gap,
            dropped_odom_bounds=0,
            dropped_odom_gap=0,
            dropped_history_missing=dropped_hist,
            dropped_missing_image=dropped_missing_img,
        )

    first_valid_result: SequenceSyncResult | None = None
    last_error: Exception | None = None

    for cand in odom_candidates:
        tp = _resolve_topic_path(seq_dir, cand)
        if tp is None:
            continue
        try:
            odom_ts, odom_arr = _load_odom_topic(tp)
        except Exception as exc:
            logger.warning("Failed loading %s for %s: %s", cand, seq_id, exc)
            last_error = exc
            continue
        if len(odom_ts) < 2:
            logger.warning("Odometry %s for %s has <2 valid rows; trying fallback", cand, seq_id)
            continue

        clips, dropped_odom_bounds, dropped_odom_gap, dropped_slam_jump = _sync_clips_with_odom(
            seq_id=seq_id,
            odom_source=cand,
            odom_ts=odom_ts,
            odom_arr=odom_arr,
            cand_frames=cand_frames,
            cand_prev=cand_prev,
            cand_t0=cand_t0,
            cand_dt_prev=cand_dt_prev,
            img_ts=img_ts,
            num_steps=num_steps,
            horizon_s=horizon_s,
            max_gap_s=max_gap_s,
            max_step_speed_mps=max_step_speed_mps,
        )
        res = SequenceSyncResult(
            seq_id=seq_id,
            seq_dir=seq_dir,
            image_topic_path=image_topic_path,
            odom_source=cand,
            total_frames=total_frames,
            clips=clips,
            dropped_img_gap=dropped_img_gap,
            dropped_odom_bounds=dropped_odom_bounds,
            dropped_odom_gap=dropped_odom_gap,
            dropped_history_missing=dropped_hist,
            dropped_missing_image=dropped_missing_img,
            dropped_slam_jump=dropped_slam_jump,
        )
        if clips:
            return res
        # Preferred odom yielded 0 clips (e.g., partial/shifted coverage): remember it and try fallback
        if first_valid_result is None:
            first_valid_result = res

    if first_valid_result is not None:
        return first_valid_result
    raise RuntimeError(f"No valid odometry topic found for sequence {seq_id}") from last_error
