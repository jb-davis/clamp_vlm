"""Odometry-clamped open uniform cubic B-spline math and text codecs.

Coordinate frame:
    Ego FLU (Forward-Left-Up) at t=0:
    +x forward (meters), +y left (meters).

Spline parameterization:
    - Degree p = 3 (cubic)
    - 5 control points C0..C4
    - Open uniform knot vector U = [0, 0, 0, 0, 0.5, 1, 1, 1, 1]
    - Horizon H = 6.4 s, T = 64 steps at 10 Hz:
        t_k = (k + 1) * (H / T) = [0.1, 0.2, ..., 6.4] s
        u_k = t_k / H           = [1/64, 2/64, ..., 1.0]
    - At t = 0 (u = 0):
        C(0)      = C0 = p0 = (0.0, 0.0)
        dC/dt(0)  = (p / (H * (u_{p+1} - u_1))) * (C1 - C0) = v0_ego
      For default knots, u_4 - u_1 = 0.5, p = 3 => C1 = p0 + (H / 6.0) * v0_ego.
    - Free control points C_free = [C2, C3, C4] are fit by closed-form
      ridge-regularized least squares against (traj_gt - B_pin @ C_pin).

6-integer codec:
    x_int = clip(200 + round(5 * x_m), 0, 999)    # 0.2 m step, [-40.0, +159.8] m
    y_int = clip(500 + round(10 * y_m), 0, 999)   # 0.1 m step, [-50.0, +49.9] m
    text  = "XXX YYY | XXX YYY | XXX YYY"
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

DEFAULT_KNOTS: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0)
DEFAULT_DEGREE: int = 3
DEFAULT_NUM_CTRL: int = 5
DEFAULT_NUM_STEPS: int = 64
DEFAULT_HORIZON_S: float = 6.4

X_INT_MIN: int = 0
X_INT_MAX: int = 999
X_INT_OFFSET: int = 200
X_SCALE: float = 5.0
Y_INT_MIN: int = 0
Y_INT_MAX: int = 999
Y_INT_OFFSET: int = 500
Y_SCALE: float = 10.0

# ASCII-only digits and \Z anchor (rejects Unicode digits and trailing newlines)
_BSPLINE_TEXT_RE = re.compile(
    r"\A[ \t]*(\d{3})[ \t]+(\d{3})[ \t]*\|[ \t]*(\d{3})[ \t]+(\d{3})[ \t]*\|[ \t]*(\d{3})[ \t]+(\d{3})[ \t]*\Z",
    re.ASCII,
)
_FLOAT_PAIR_RE = re.compile(
    r"\A([+-]?\d+(?:\.\d+)?)[ \t]+([+-]?\d+(?:\.\d+)?)\Z",
    re.ASCII,
)


def bspline_basis_matrix(
    u: np.ndarray,
    knots: Sequence[float] = DEFAULT_KNOTS,
    degree: int = DEFAULT_DEGREE,
) -> np.ndarray:
    """Evaluate B-spline basis functions N_{i,p}(u) via Cox-de Boor recursion.

    Args:
        u: 1D array of parameter values in [knots[0], knots[-1]].
        knots: Non-decreasing knot vector of length n_ctrl + degree + 1.
        degree: Polynomial degree p (3 for cubic).

    Returns:
        Basis matrix B of shape (len(u), n_ctrl) with float64 dtype.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    if u_arr.ndim != 1:
        raise ValueError(f"u must be 1D, got shape {u_arr.shape}")

    t = np.asarray(knots, dtype=np.float64)
    n_ctrl = len(t) - degree - 1
    if degree < 0 or n_ctrl <= 0:
        raise ValueError("Invalid knot vector length or degree")
    if not np.all(np.isfinite(t)):
        raise ValueError("knots must contain only finite values")
    if np.any(np.diff(t) < 0.0):
        raise ValueError("knots must be non-decreasing")

    m = len(t) - 1
    n_u = len(u_arr)
    N = np.zeros((n_u, m), dtype=np.float64)
    t_end = t[-1]

    for i in range(m):
        in_span = (u_arr >= t[i]) & (u_arr < t[i + 1])
        if t[i] < t_end and t[i + 1] == t_end:
            in_span = in_span | (u_arr == t_end)
        N[:, i] = in_span.astype(np.float64)

    for p in range(1, degree + 1):
        n_next = m - p
        N_next = np.zeros((n_u, n_next), dtype=np.float64)
        for i in range(n_next):
            denom1 = t[i + p] - t[i]
            if denom1 > 0.0:
                N_next[:, i] += ((u_arr - t[i]) / denom1) * N[:, i]
            denom2 = t[i + p + 1] - t[i + 1]
            if denom2 > 0.0:
                N_next[:, i] += ((t[i + p + 1] - u_arr) / denom2) * N[:, i + 1]
        N = N_next

    assert N.shape == (n_u, n_ctrl)
    return N


def bspline_derivative_matrix(
    u: np.ndarray,
    order: int = 1,
    knots: Sequence[float] = DEFAULT_KNOTS,
    degree: int = DEFAULT_DEGREE,
) -> np.ndarray:
    """Evaluate d^order / du^order of B-spline basis functions N_{i,p}(u)."""
    if order < 0:
        raise ValueError("order must be >= 0")
    if order == 0:
        return bspline_basis_matrix(u, knots=knots, degree=degree)
    if order > degree:
        u_arr = np.asarray(u, dtype=np.float64)
        if u_arr.ndim != 1:
            raise ValueError(f"u must be 1D, got shape {u_arr.shape}")
        n_ctrl = len(knots) - degree - 1
        return np.zeros((len(u_arr), n_ctrl), dtype=np.float64)

    t = np.asarray(knots, dtype=np.float64)
    n_ctrl = len(t) - degree - 1
    lower = bspline_derivative_matrix(u, order=order - 1, knots=knots, degree=degree - 1)
    out = np.zeros((lower.shape[0], n_ctrl), dtype=np.float64)
    for i in range(n_ctrl):
        denom1 = t[i + degree] - t[i]
        if denom1 > 0.0:
            out[:, i] += (degree / denom1) * lower[:, i]
        denom2 = t[i + degree + 1] - t[i + 1]
        if denom2 > 0.0:
            out[:, i] -= (degree / denom2) * lower[:, i + 1]
    return out


@dataclass(frozen=True)
class QuantizedControlPoints:
    """Quantized 6-integer representation of [C2, C3, C4]."""

    ints: np.ndarray              # shape (3, 2), dtype int64: [[x2, y2], [x3, y3], [x4, y4]]
    clipped_low_mask: np.ndarray  # shape (3, 2), dtype bool
    clipped_high_mask: np.ndarray # shape (3, 2), dtype bool
    text: str

    @property
    def clipped_mask(self) -> np.ndarray:
        return self.clipped_low_mask | self.clipped_high_mask

    @property
    def any_clipped(self) -> bool:
        return bool(np.any(self.clipped_mask))


def quantize_free_control_points(c_free: np.ndarray) -> QuantizedControlPoints:
    """Quantize [C2, C3, C4] in meters into 6 fixed-width unsigned 3-digit ints.

    Mapping:
        x_int = clip(200 + round(5 * x_m), 0, 999)    # 0.2 m step, [-40.0, +159.8] m
        y_int = clip(500 + round(10 * y_m), 0, 999)   # 0.1 m step, [-50.0, +49.9] m
    """
    pts = np.asarray(c_free, dtype=np.float64)
    if pts.shape != (3, 2):
        raise ValueError(f"c_free must have shape (3, 2), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"c_free must contain only finite values, got {pts!r}")

    # Clip in float64 BEFORE casting to int64 so large finite values never overflow INT64
    x_raw_f = X_INT_OFFSET + np.rint(X_SCALE * pts[:, 0])
    y_raw_f = Y_INT_OFFSET + np.rint(Y_SCALE * pts[:, 1])

    x_low = x_raw_f < X_INT_MIN
    x_high = x_raw_f > X_INT_MAX
    y_low = y_raw_f < Y_INT_MIN
    y_high = y_raw_f > Y_INT_MAX

    x_clipped = np.clip(x_raw_f, X_INT_MIN, X_INT_MAX).astype(np.int64)
    y_clipped = np.clip(y_raw_f, Y_INT_MIN, Y_INT_MAX).astype(np.int64)

    clipped_low_mask = np.stack([x_low, y_low], axis=-1)
    clipped_high_mask = np.stack([x_high, y_high], axis=-1)
    ints = np.stack([x_clipped, y_clipped], axis=-1)
    text = format_bspline_ints(ints)
    return QuantizedControlPoints(
        ints=ints,
        clipped_low_mask=clipped_low_mask,
        clipped_high_mask=clipped_high_mask,
        text=text,
    )


def format_bspline_ints(ints: np.ndarray) -> str:
    """Format (3, 2) int array into 'XXX YYY | XXX YYY | XXX YYY'."""
    arr = np.asarray(ints, dtype=np.int64)
    if arr.shape != (3, 2):
        raise ValueError(f"ints must have shape (3, 2), got {arr.shape}")
    return (
        f"{arr[0, 0]:03d} {arr[0, 1]:03d} | "
        f"{arr[1, 0]:03d} {arr[1, 1]:03d} | "
        f"{arr[2, 0]:03d} {arr[2, 1]:03d}"
    )


def dequantize_free_control_points(ints: np.ndarray) -> np.ndarray:
    """Convert (3, 2) quantized ints back to meters (float64)."""
    arr = np.asarray(ints, dtype=np.float64)
    if arr.shape != (3, 2):
        raise ValueError(f"ints must have shape (3, 2), got {arr.shape}")
    x_m = (arr[:, 0] - X_INT_OFFSET) / X_SCALE
    y_m = (arr[:, 1] - Y_INT_OFFSET) / Y_SCALE
    return np.stack([x_m, y_m], axis=-1)


def encode_bspline_text(c_free: np.ndarray) -> str:
    """Quantize [C2, C3, C4] in meters and serialize as 6 fixed-width 3-digit ints."""
    return quantize_free_control_points(c_free).text


def decode_bspline_text(text: str) -> np.ndarray:
    """Parse 'XXX YYY | XXX YYY | XXX YYY' into [C2, C3, C4] in meters.

    Raises:
        ValueError: If text does not match the strict ASCII 6-int format.
    """
    match = _BSPLINE_TEXT_RE.match(text)
    if match is None:
        raise ValueError(f"Invalid 6-int B-spline text: {text!r}")

    vals = [int(g) for g in match.groups()]
    ints = np.array(vals, dtype=np.int64).reshape(3, 2)
    return dequantize_free_control_points(ints)


class ClampedBSpline:
    """Odometry-clamped open B-spline fitter and evaluator.

    Pins C0 = p0 and C1 = p0 + c1_vel_scale * v0_ego so that:
        C(t=0)     = p0
        dC/dt(t=0) = v0_ego
    and solves C_free = [C2, ..., C_{n-1}] via precomputed ridge pseudoinverse.
    For default knots [0,0,0,0,0.5,1,1,1,1] and degree 3, c1_vel_scale == horizon_s / 6.0.
    """

    def __init__(
        self,
        num_steps: int = DEFAULT_NUM_STEPS,
        horizon_s: float = DEFAULT_HORIZON_S,
        knots: Sequence[float] = DEFAULT_KNOTS,
        degree: int = DEFAULT_DEGREE,
        ridge_lambda: float = 1e-4,
    ) -> None:
        if num_steps <= 0:
            raise ValueError(f"num_steps must be > 0, got {num_steps}")
        if not np.isfinite(horizon_s) or horizon_s <= 0.0:
            raise ValueError(f"horizon_s must be finite and > 0, got {horizon_s}")
        if degree < 1:
            raise ValueError(f"degree must be >= 1, got {degree}")
        if not np.isfinite(ridge_lambda) or ridge_lambda < 0.0:
            raise ValueError(f"ridge_lambda must be finite and >= 0, got {ridge_lambda}")

        self.num_steps = int(num_steps)
        self.horizon_s = float(horizon_s)
        self.dt = self.horizon_s / self.num_steps
        self.knots = tuple(float(k) for k in knots)
        self.degree = int(degree)
        self.ridge_lambda = float(ridge_lambda)

        knots_arr = np.asarray(self.knots, dtype=np.float64)
        if not np.all(np.isfinite(knots_arr)):
            raise ValueError("knots must contain only finite values")
        if np.any(np.diff(knots_arr) < 0.0):
            raise ValueError("knots must be non-decreasing")

        self.n_ctrl = len(self.knots) - self.degree - 1
        self.n_free = self.n_ctrl - 2
        if self.n_free <= 0:
            raise ValueError(
                f"Need at least 3 control points for clamped spline, got {self.n_ctrl}"
            )
        # Verify open clamping at both u=u_start and u=u_end
        u0 = self.knots[0]
        u_end = self.knots[-1]
        if any(k != u0 for k in self.knots[: self.degree + 1]):
            raise ValueError("knots must be open-clamped at the start (multiplicity degree + 1)")
        if any(k != u_end for k in self.knots[-(self.degree + 1) :]):
            raise ValueError("knots must be open-clamped at the end (multiplicity degree + 1)")
        span_1 = self.knots[self.degree + 1] - self.knots[1]
        if span_1 <= 0.0:
            raise ValueError("First interior knot span must be positive for C1 velocity clamping")
        u_total = u_end - u0
        if u_total <= 0.0:
            raise ValueError("Knot domain length must be positive")
        # dC/dt(0) = (u_total / horizon_s) * (degree / span_1) * (C1 - C0)
        self.c1_vel_scale = self.horizon_s * span_1 / (self.degree * u_total)

        # Greville abscissae in knot domain u
        self.greville_u = np.array(
            [
                sum(self.knots[i + 1 : i + 1 + self.degree]) / self.degree
                for i in range(self.n_ctrl)
            ],
            dtype=np.float64,
        )

        # Future 10 Hz timestamps: t = [0.1, 0.2, ..., 6.4] s -> u in (u0, u_end]
        self.t_grid = self.dt * np.arange(1, self.num_steps + 1, dtype=np.float64)
        self.u_grid = self.knots[0] + (self.t_grid / self.horizon_s) * u_total
        self._u_total = u_total

        self.B = bspline_basis_matrix(self.u_grid, knots=self.knots, degree=self.degree)
        self.B_d1 = bspline_derivative_matrix(
            self.u_grid, order=1, knots=self.knots, degree=self.degree
        )
        self.B_d2 = bspline_derivative_matrix(
            self.u_grid, order=2, knots=self.knots, degree=self.degree
        )

        self.B_pin = self.B[:, :2]
        self.B_free = self.B[:, 2:]

        gram = self.B_free.T @ self.B_free + self.ridge_lambda * np.eye(
            self.n_free, dtype=np.float64
        )
        self.pinv_free = np.linalg.solve(gram, self.B_free.T)

    def _validate_ctrl_pts(self, ctrl_pts: np.ndarray) -> np.ndarray:
        ctrl = np.asarray(ctrl_pts, dtype=np.float64)
        if ctrl.shape != (self.n_ctrl, 2):
            raise ValueError(f"ctrl_pts must have shape ({self.n_ctrl}, 2), got {ctrl.shape}")
        return ctrl

    def pinned_control_points(
        self,
        v0_ego: Sequence[float] | np.ndarray,
        p0: Sequence[float] | np.ndarray = (0.0, 0.0),
    ) -> np.ndarray:
        """Compute [C0, C1] pinned to live ego pose p0 and velocity v0_ego."""
        p0_arr = np.asarray(p0, dtype=np.float64).reshape(2)
        v0_arr = np.asarray(v0_ego, dtype=np.float64).reshape(2)
        c0 = p0_arr
        c1 = p0_arr + self.c1_vel_scale * v0_arr
        return np.stack([c0, c1], axis=0)

    def fit_free_control_points(
        self,
        traj_gt: np.ndarray,
        v0_ego: Sequence[float] | np.ndarray,
        p0: Sequence[float] | np.ndarray = (0.0, 0.0),
    ) -> np.ndarray:
        """Fit free control points [C2..C_{n-1}] via closed-form ridge least squares."""
        gt = np.asarray(traj_gt, dtype=np.float64)
        if gt.shape != (self.num_steps, 2):
            raise ValueError(f"traj_gt must have shape ({self.num_steps}, 2), got {gt.shape}")
        c_pin = self.pinned_control_points(v0_ego=v0_ego, p0=p0)
        residual = gt - self.B_pin @ c_pin
        return self.pinv_free @ residual

    def assemble_control_points(
        self,
        c_free: np.ndarray,
        v0_ego: Sequence[float] | np.ndarray,
        p0: Sequence[float] | np.ndarray = (0.0, 0.0),
    ) -> np.ndarray:
        """Combine pinned [C0, C1] and free control points into (n_ctrl, 2) array."""
        c_pin = self.pinned_control_points(v0_ego=v0_ego, p0=p0)
        free = np.asarray(c_free, dtype=np.float64)
        if free.shape != (self.n_free, 2):
            raise ValueError(f"c_free must have shape ({self.n_free}, 2), got {free.shape}")
        return np.concatenate([c_pin, free], axis=0)

    def evaluate(
        self,
        ctrl_pts: np.ndarray,
        u: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate spline positions at u (defaults to the T=64 10 Hz grid)."""
        ctrl = self._validate_ctrl_pts(ctrl_pts)
        if u is None:
            return self.B @ ctrl
        B_u = bspline_basis_matrix(np.asarray(u, dtype=np.float64), self.knots, self.degree)
        return B_u @ ctrl

    def evaluate_from_free(
        self,
        c_free: np.ndarray,
        v0_ego: Sequence[float] | np.ndarray,
        p0: Sequence[float] | np.ndarray = (0.0, 0.0),
        u: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate spline directly from free control points and live ego state."""
        ctrl = self.assemble_control_points(c_free=c_free, v0_ego=v0_ego, p0=p0)
        return self.evaluate(ctrl, u=u)

    def evaluate_velocity(
        self,
        ctrl_pts: np.ndarray,
        u: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate analytical dC/dt (m/s) at u (defaults to the T=64 grid)."""
        ctrl = self._validate_ctrl_pts(ctrl_pts)
        if u is None:
            B_d1 = self.B_d1
        else:
            B_d1 = bspline_derivative_matrix(
                np.asarray(u, dtype=np.float64), order=1, knots=self.knots, degree=self.degree
            )
        du_dt = self._u_total / self.horizon_s
        return (B_d1 @ ctrl) * du_dt

    def evaluate_acceleration(
        self,
        ctrl_pts: np.ndarray,
        u: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate analytical d^2C/dt^2 (m/s^2) at u (defaults to the T=64 grid)."""
        ctrl = self._validate_ctrl_pts(ctrl_pts)
        if u is None:
            B_d2 = self.B_d2
        else:
            B_d2 = bspline_derivative_matrix(
                np.asarray(u, dtype=np.float64), order=2, knots=self.knots, degree=self.degree
            )
        du_dt = self._u_total / self.horizon_s
        return (B_d2 @ ctrl) * (du_dt ** 2)

    def evaluate_curvature(
        self,
        ctrl_pts: np.ndarray,
        u: np.ndarray | None = None,
        speed_eps: float = 0.25,
    ) -> np.ndarray:
        """Evaluate unsigned path curvature kappa(t) in 1/m.

        Steps where speed < speed_eps (m/s) return 0.0 to avoid near-zero division blowup.
        """
        vel = self.evaluate_velocity(ctrl_pts, u=u)
        acc = self.evaluate_acceleration(ctrl_pts, u=u)
        speed = np.linalg.norm(vel, axis=-1)
        cross = np.abs(vel[:, 0] * acc[:, 1] - vel[:, 1] * acc[:, 0])
        kappa = np.zeros_like(speed)
        moving = speed >= speed_eps
        kappa[moving] = cross[moving] / (speed[moving] ** 3)
        return kappa

    def fit_and_quantize(
        self,
        traj_gt: np.ndarray,
        v0_ego: Sequence[float] | np.ndarray,
        p0: Sequence[float] | np.ndarray = (0.0, 0.0),
    ) -> tuple[np.ndarray, QuantizedControlPoints, np.ndarray]:
        """Fit [C2, C3, C4], quantize to 6 ints, and reconstruct trajectory from quantized ints.

        Returns:
            (c_free_continuous, quantized, traj_reconstructed)
        """
        c_free = self.fit_free_control_points(traj_gt=traj_gt, v0_ego=v0_ego, p0=p0)
        q = quantize_free_control_points(c_free)
        c_free_q = dequantize_free_control_points(q.ints)
        traj_q = self.evaluate_from_free(c_free=c_free_q, v0_ego=v0_ego, p0=p0)
        return c_free, q, traj_q

    def decode_text_to_trajectory(
        self,
        text: str,
        v0_ego: Sequence[float] | np.ndarray,
        p0: Sequence[float] | np.ndarray = (0.0, 0.0),
    ) -> np.ndarray:
        """Parse 6-int text and reconstruct the (T, 2) trajectory in ego FLU frame."""
        c_free = decode_bspline_text(text)
        return self.evaluate_from_free(c_free=c_free, v0_ego=v0_ego, p0=p0)


# ---------------------------------------------------------------------------
# EMMA-style dense 2-decimal float waypoint baseline codec (--encoding emma_dense)
# ---------------------------------------------------------------------------

def _fmt_2dec(val: float) -> str:
    # Avoid emitting '-0.00' which wastes a '-' token on near-zero negative floats
    rounded = round(float(val), 2)
    if rounded == 0.0:
        rounded = 0.0
    return f"{rounded:.2f}"


def encode_emma_dense(
    traj: np.ndarray,
    stride: int = 4,
) -> str:
    """Serialize dense waypoints as 2-decimal floats ('x.xx y.yy | ...').

    With T=64 and stride=4, serializes 16 waypoints at 2.5 Hz (t = 0.4, 0.8, ..., 6.4 s).
    Use stride=1 to serialize all T waypoints.
    """
    arr = np.asarray(traj, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] <= 0:
        raise ValueError(f"traj must have shape (T, 2) with T > 0, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("traj must contain only finite values")
    if stride <= 0 or arr.shape[0] % stride != 0:
        raise ValueError(f"stride ({stride}) must evenly divide T ({arr.shape[0]})")

    sampled = arr[stride - 1 :: stride]
    return " | ".join(f"{_fmt_2dec(pt[0])} {_fmt_2dec(pt[1])}" for pt in sampled)


def decode_emma_dense(
    text: str,
    num_steps: int = DEFAULT_NUM_STEPS,
    stride: int = 4,
) -> np.ndarray:
    """Parse 2-decimal dense waypoint text and interpolate back to (num_steps, 2)."""
    if num_steps <= 0:
        raise ValueError(f"num_steps must be > 0, got {num_steps}")
    if stride <= 0 or num_steps % stride != 0:
        raise ValueError(f"stride ({stride}) must evenly divide num_steps ({num_steps})")
    expected_n = num_steps // stride

    parts = [p.strip() for p in text.strip().split("|")]
    if len(parts) != expected_n:
        raise ValueError(
            f"Expected {expected_n} dense waypoints in emma_dense text, got {len(parts)}"
        )

    pts = np.zeros((expected_n, 2), dtype=np.float64)
    for idx, part in enumerate(parts):
        m = _FLOAT_PAIR_RE.match(part)
        if m is None:
            raise ValueError(f"Invalid waypoint token {part!r} at index {idx}")
        pts[idx, 0] = float(m.group(1))
        pts[idx, 1] = float(m.group(2))
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"Non-finite float value in emma_dense text: {text!r}")

    if stride == 1:
        return pts

    k_knots = np.concatenate([[0], np.arange(stride, num_steps + 1, stride)])
    x_knots = np.concatenate([[0.0], pts[:, 0]])
    y_knots = np.concatenate([[0.0], pts[:, 1]])
    k_target = np.arange(1, num_steps + 1, dtype=np.float64)

    x_interp = np.interp(k_target, k_knots, x_knots)
    y_interp = np.interp(k_target, k_knots, y_knots)
    return np.stack([x_interp, y_interp], axis=-1)
