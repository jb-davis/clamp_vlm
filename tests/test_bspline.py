"""Unit and regression tests for odometry-clamped cubic B-spline math and text codecs."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from clamp.bspline import (
    ClampedBSpline,
    bspline_basis_matrix,
    bspline_derivative_matrix,
    decode_bspline_text,
    decode_emma_dense,
    encode_bspline_text,
    encode_emma_dense,
    quantize_free_control_points,
)


def test_basis_partition_of_unity_and_endpoints() -> None:
    u = np.linspace(0.0, 1.0, 201)
    B = bspline_basis_matrix(u)
    assert B.shape == (201, 5)
    assert np.all(B >= -1e-15)
    np.testing.assert_allclose(B.sum(axis=1), 1.0, atol=1e-13)
    np.testing.assert_allclose(B[0], [1.0, 0.0, 0.0, 0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(B[-1], [0.0, 0.0, 0.0, 0.0, 1.0], atol=1e-15)


def test_derivative_matrix_orders_and_errors() -> None:
    u = np.linspace(0.0, 1.0, 51)
    np.testing.assert_allclose(bspline_derivative_matrix(u, order=0), bspline_basis_matrix(u))
    # Derivative order > degree must be identically zero
    np.testing.assert_allclose(bspline_derivative_matrix(u, order=4), np.zeros((51, 5)))
    with pytest.raises(ValueError):
        bspline_derivative_matrix(u, order=-1)


def test_exact_t0_position_and_velocity_clamping() -> None:
    spline = ClampedBSpline()
    v0_ego = np.array([5.4, -0.85])

    # Test both zero and non-zero p0
    for p0 in [np.array([0.0, 0.0]), np.array([1.25, -0.75])]:
        for c_free in [
            np.array([[10.0, 1.0], [20.0, -3.0], [32.0, 5.0]]),
            np.array([[0.0, 0.0], [5.0, 12.0], [45.0, -18.0]]),
        ]:
            ctrl = spline.assemble_control_points(c_free=c_free, v0_ego=v0_ego, p0=p0)

            pos_0 = spline.evaluate(ctrl, u=np.array([0.0]))[0]
            vel_0 = spline.evaluate_velocity(ctrl, u=np.array([0.0]))[0]
            np.testing.assert_allclose(pos_0, p0, atol=1e-14)
            np.testing.assert_allclose(vel_0, v0_ego, atol=1e-13)

            eps_t = 1e-6
            pos_eps = spline.evaluate(ctrl, u=np.array([eps_t / spline.horizon_s]))[0]
            vel_fd = (pos_eps - pos_0) / eps_t
            np.testing.assert_allclose(vel_fd, v0_ego, atol=1e-4)


def test_custom_knots_preserve_velocity_clamping_and_6ctrl_fit() -> None:
    # Non-default interior knot 0.25 -> true c1 scale is H * 0.25 / 3 = H / 12
    v0 = np.array([5.0, -1.2])
    sp_asym = ClampedBSpline(knots=(0.0, 0.0, 0.0, 0.0, 0.25, 1.0, 1.0, 1.0, 1.0), degree=3)
    ctrl = sp_asym.assemble_control_points(np.array([[10.0, 0.0], [20.0, 1.0], [30.0, -2.0]]), v0)
    np.testing.assert_allclose(sp_asym.evaluate_velocity(ctrl, u=np.array([0.0]))[0], v0, atol=1e-13)

    # 6-control-point open uniform cubic B-spline (4 free knots)
    sp_6 = ClampedBSpline(
        knots=(0.0, 0.0, 0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0, 1.0, 1.0),
        degree=3,
        ridge_lambda=1e-8,
    )
    traj_cv = np.outer(sp_6.t_grid, v0)
    c_free = sp_6.fit_free_control_points(traj_cv, v0_ego=v0)
    assert c_free.shape == (4, 2)
    recon = sp_6.evaluate_from_free(c_free, v0_ego=v0)
    np.testing.assert_allclose(recon, traj_cv, atol=1e-5)

    # Unclamped end knots, NaN knots, NaN horizon_s, and negative/NaN ridge_lambda must raise
    with pytest.raises(ValueError):
        ClampedBSpline(knots=(0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 0.9, 1.0), degree=3)
    with pytest.raises(ValueError):
        ClampedBSpline(knots=(0.0, 0.0, 0.0, 0.0, float("nan"), 1.0, 1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        bspline_basis_matrix(np.array([0.0, 0.5]), knots=(0.0, 0.0, 0.0, 0.0, float("nan"), 1.0, 1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        ClampedBSpline(horizon_s=float("nan"))
    with pytest.raises(ValueError):
        ClampedBSpline(ridge_lambda=-1.0)
    with pytest.raises(ValueError):
        ClampedBSpline(ridge_lambda=float("nan"))


def test_constant_velocity_and_smooth_turn_exact_fit() -> None:
    spline = ClampedBSpline(ridge_lambda=1e-8)
    t = spline.t_grid

    v0 = np.array([4.5, 0.6])
    traj_cv = np.outer(t, v0)
    c_free = spline.fit_free_control_points(traj_cv, v0_ego=v0)
    recon = spline.evaluate_from_free(c_free, v0_ego=v0)
    np.testing.assert_allclose(recon, traj_cv, atol=1e-6)

    traj_cubic = np.stack(
        [
            v0[0] * t + 0.15 * t**2 - 0.01 * t**3,
            v0[1] * t + 0.08 * t**2 + 0.005 * t**3,
        ],
        axis=-1,
    )
    c_free_c = spline.fit_free_control_points(traj_cubic, v0_ego=v0)
    recon_c = spline.evaluate_from_free(c_free_c, v0_ego=v0)
    np.testing.assert_allclose(recon_c, traj_cubic, atol=1e-5)


def test_acceleration_and_curvature_exact_and_zero_speed_guard() -> None:
    spline = ClampedBSpline(ridge_lambda=1e-10)
    t = spline.t_grid

    # Constant acceleration: x(t) = 2t + 0.5*a_x*t^2, y(t) = 0.5*a_y*t^2
    v0 = np.array([2.0, 0.0])
    a_const = np.array([0.4, 0.6])
    traj = np.stack(
        [v0[0] * t + 0.5 * a_const[0] * t**2, v0[1] * t + 0.5 * a_const[1] * t**2],
        axis=-1,
    )
    ctrl = spline.assemble_control_points(spline.fit_free_control_points(traj, v0_ego=v0), v0_ego=v0)
    acc = spline.evaluate_acceleration(ctrl)
    np.testing.assert_allclose(acc, np.tile(a_const, (len(t), 1)), atol=1e-4)

    # Circular arc of radius R=20 m at constant speed v=4 m/s => curvature = 1/20 = 0.05 1/m
    R = 20.0
    v_arc = 4.0
    omega = v_arc / R
    traj_arc = np.stack([R * np.sin(omega * t), R * (1.0 - np.cos(omega * t))], axis=-1)
    ctrl_arc = spline.assemble_control_points(
        spline.fit_free_control_points(traj_arc, v0_ego=[v_arc, 0.0]), v0_ego=[v_arc, 0.0]
    )
    kappa = spline.evaluate_curvature(ctrl_arc)
    np.testing.assert_allclose(kappa[5:-5], 1.0 / R, atol=2e-3)

    # Stationary spline must return exact 0 curvature (speed_eps guard)
    ctrl_zero = np.zeros((5, 2))
    np.testing.assert_allclose(spline.evaluate_curvature(ctrl_zero), 0.0, atol=1e-15)

    # Shape validation on velocity & acceleration
    with pytest.raises(ValueError):
        spline.evaluate_velocity(np.zeros((4, 2)))
    with pytest.raises(ValueError):
        spline.evaluate_acceleration(np.zeros((4, 2)))


def test_6int_codec_format_and_roundtrip_error() -> None:
    spline = ClampedBSpline()
    example = "180 516 | 294 548 | 662 425"
    c_free = decode_bspline_text(example)
    np.testing.assert_allclose(
        c_free,
        [[-4.0, 1.6], [18.8, 4.8], [92.4, -7.5]],
        atol=1e-12,
    )
    assert encode_bspline_text(c_free) == example
    assert encode_bspline_text(np.zeros((3, 2))) == "200 500 | 200 500 | 200 500"

    max_l2_bound = np.hypot(0.10, 0.05)
    rng = np.random.default_rng(42)
    for _ in range(100):
        v0 = rng.uniform([-2.0, -1.0], [15.0, 1.0])
        c_true = np.column_stack(
            [rng.uniform(-35.0, 150.0, size=3), rng.uniform(-45.0, 45.0, size=3)]
        )
        traj_true = spline.evaluate_from_free(c_true, v0_ego=v0)

        text = encode_bspline_text(c_true)
        assert len(text) == len("180 516 | 294 548 | 662 425")
        c_dec = decode_bspline_text(text)
        assert np.max(np.abs(c_dec[:, 0] - c_true[:, 0])) <= 0.10 + 1e-12
        assert np.max(np.abs(c_dec[:, 1] - c_true[:, 1])) <= 0.05 + 1e-12

        traj_dec = spline.decode_text_to_trajectory(text, v0_ego=v0)
        l2_err = np.linalg.norm(traj_dec - traj_true, axis=-1)
        assert np.max(l2_err) <= max_l2_bound + 1e-12

        ctrl_dec = spline.assemble_control_points(c_dec, v0_ego=v0)
        np.testing.assert_allclose(
            spline.evaluate(ctrl_dec, u=np.array([0.0]))[0], [0.0, 0.0], atol=1e-14
        )
        np.testing.assert_allclose(
            spline.evaluate_velocity(ctrl_dec, u=np.array([0.0]))[0], v0, atol=1e-13
        )

    # Direct fit_and_quantize consistency check
    traj_cv = np.outer(spline.t_grid, np.array([6.0, -0.4]))
    c_cont, q, traj_q = spline.fit_and_quantize(traj_cv, v0_ego=[6.0, -0.4])
    assert not q.any_clipped
    assert np.mean(np.linalg.norm(traj_q - traj_cv, axis=-1)) <= max_l2_bound


def test_quantization_clipping_overflow_nonfinite_and_invalid_parse() -> None:
    c_oob = np.array([[-45.0, -55.0], [165.0, 52.0], [10.0, 0.0]])
    q = quantize_free_control_points(c_oob)
    assert q.any_clipped
    assert q.clipped_low_mask.tolist() == [[True, True], [False, False], [False, False]]
    assert q.clipped_high_mask.tolist() == [[False, False], [True, True], [False, False]]
    assert q.clipped_mask.tolist() == [[True, True], [True, True], [False, False]]
    assert q.text == "000 000 | 999 999 | 250 500"

    # Huge finite floats must clamp cleanly to 999/000 without INT64 overflow or warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        q_huge = quantize_free_control_points(
            np.array([[1e20, 1e20], [-1e20, -1e20], [0.0, 0.0]])
        )
        assert not caught
    assert q_huge.text == "999 999 | 000 000 | 200 500"

    # Non-finite values must be rejected with ValueError
    for bad_arr in [
        np.array([[np.nan, 0.0], [10.0, 0.0], [20.0, 0.0]]),
        np.array([[np.inf, 0.0], [10.0, 0.0], [20.0, 0.0]]),
        np.array([[0.0, -np.inf], [10.0, 0.0], [20.0, 0.0]]),
    ]:
        with pytest.raises(ValueError):
            quantize_free_control_points(bad_arr)

    for bad in [
        "84 516 | 189 548 | 298 575",           # missing leading zero
        "1000 500 | 250 548 | 300 575",         # 4 digits
        "200 516 | 250 548",                    # only 2 knots
        "200 516 | 250 548 | 300 575 | 350 500",
        "200 500 | 200 500 | 200 500\n",        # trailing newline
        "\u0662\u0660\u0660 500 | 200 500 | 200 500",  # Unicode Arabic-Indic digits
        "not valid text",
    ]:
        with pytest.raises(ValueError):
            decode_bspline_text(bad)


def test_emma_dense_codec_roundtrip_negatives_and_errors() -> None:
    t = np.arange(1, 65) * 0.1
    # Include both negative x (reversing/braking) and negative y values
    traj = np.stack([-1.5 * t + 0.4 * t**2, 1.2 * np.sin(0.8 * t)], axis=-1)
    assert np.any(traj[:, 0] < 0) and np.any(traj[:, 1] < 0)

    text_16 = encode_emma_dense(traj, stride=4)
    recon_16 = decode_emma_dense(text_16, num_steps=64, stride=4)
    assert recon_16.shape == (64, 2)
    np.testing.assert_allclose(recon_16[3::4], traj[3::4], atol=0.006)

    text_64 = encode_emma_dense(traj, stride=1)
    recon_64 = decode_emma_dense(text_64, num_steps=64, stride=1)
    np.testing.assert_allclose(recon_64, traj, atol=0.006)

    # Near-zero negative floats normalize to "0.00", never "-0.00"
    tiny_neg = np.full((64, 2), -0.001)
    assert "-0.00" not in encode_emma_dense(tiny_neg, stride=4)

    # Error paths: empty, non-finite, bad stride, malformed text
    with pytest.raises(ValueError):
        encode_emma_dense(np.empty((0, 2)), stride=4)
    with pytest.raises(ValueError):
        encode_emma_dense(np.full((64, 2), np.nan), stride=4)
    with pytest.raises(ValueError):
        decode_emma_dense("", num_steps=0, stride=4)
    with pytest.raises(ValueError):
        decode_emma_dense("1.00 2.00 | bad pair", num_steps=8, stride=4)
    # Digit-overflow float string ("9"*400 -> inf) must raise ValueError, never return inf/nan
    with pytest.raises(ValueError):
        decode_emma_dense(("9" * 400) + " 0.00 | 1.00 2.00", num_steps=8, stride=4)
