"""Unit and regression tests for TartanDrive 2.0 sync, ego FLU transforms, and gap filtering."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from clamp.tartandrive import (
    CameraModel,
    ImageTopicReader,
    _odom_has_gap_in_intervals,
    discover_tartandrive_sequences,
    load_synced_sequence,
    quat_to_rotmat,
    slerp_quats,
)


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([0.0, 0.0, np.sin(yaw / 2.0), np.cos(yaw / 2.0)], dtype=np.float64)


def _write_synthetic_odom(
    topic_dir: Path,
    t_odom: np.ndarray,
    yaw: float = np.pi / 2.0,
    speed: float = 4.0,
    world_velocity: bool = False,
    zero_quat_indices: list[int] | None = None,
) -> None:
    topic_dir.mkdir(parents=True, exist_ok=True)
    q = np.tile(_yaw_quat(yaw), (len(t_odom), 1))
    if zero_quat_indices:
        for idx in zero_quat_indices:
            q[idx] = 0.0
    vx_w = speed * np.cos(yaw)
    vy_w = speed * np.sin(yaw)
    pos = np.column_stack([vx_w * t_odom, vy_w * t_odom, np.zeros_like(t_odom)])
    if world_velocity:
        vel = np.tile(np.array([vx_w, vy_w, 0.0]), (len(t_odom), 1))
    else:
        vel = np.tile(np.array([speed, 0.0, 0.0]), (len(t_odom), 1))
    ang_vel = np.zeros_like(vel)
    odom = np.hstack([pos, q, vel, ang_vel])
    np.savetxt(topic_dir / "timestamps.txt", t_odom)
    np.save(topic_dir / "odometry.npy", odom)


def _write_dummy_png_bytes(color: tuple[int, int, int] = (80, 120, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_quat_rotmat_and_slerp() -> None:
    q0 = _yaw_quat(0.0)
    q1 = _yaw_quat(np.pi / 2.0)
    R90 = quat_to_rotmat(q1)
    np.testing.assert_allclose(R90 @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(R90 @ np.array([0.0, 1.0, 0.0]), [-1.0, 0.0, 0.0], atol=1e-12)

    q_mid = slerp_quats(np.array([0.0, 1.0]), np.stack([q0, -q1]), np.array([0.5]))[0]
    R45 = quat_to_rotmat(q_mid)
    expected = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0])
    np.testing.assert_allclose(R45 @ np.array([1.0, 0.0, 0.0]), expected, atol=1e-12)


def test_camera_projection_exact_pinhole_pitch_3d_and_behind_camera() -> None:
    cam = CameraModel(
        width=1000, height=500, fx=500.0, fy=500.0, cx=500.0, cy=250.0,
        cam_x_m=0.0, cam_y_m=0.0, cam_z_m=1.5, pitch_deg=0.0,
    )
    # Point at (10, +2, 0) -> X_cam=-2, Y_cam=+1.5, Z_cam=10 => u=500 - 100 = 400, v=250 + 75 = 325
    uv, valid = cam.project_ego_flu(np.array([[10.0, 2.0], [10.0, -2.0], [-1.0, 0.0]]))
    assert valid.tolist() == [True, True, False]
    np.testing.assert_allclose(uv[0], [400.0, 325.0], atol=1e-12)
    np.testing.assert_allclose(uv[1], [600.0, 325.0], atol=1e-12)

    # Downward pitch moves ground point UP in image (smaller v)
    cam_pitched = CameraModel(
        width=1000, height=500, fx=500.0, fy=500.0, cx=500.0, cy=250.0,
        cam_x_m=0.0, cam_y_m=0.0, cam_z_m=1.5, pitch_deg=10.0,
    )
    uv_p, valid_p = cam_pitched.project_ego_flu(np.array([[10.0, 0.0, 0.0]]))
    assert valid_p[0]
    assert uv_p[0, 1] < 325.0

    # Scaling scales pixel coordinates proportionally
    cam_half = cam.scaled(500, 250)
    uv_h, valid_h = cam_half.project_ego_flu(np.array([[10.0, 2.0]]))
    assert valid_h[0]
    np.testing.assert_allclose(uv_h[0], [200.0, 162.5], atol=1e-12)


def test_odom_gap_interval_overlap_vectorized_matches_bruteforce() -> None:
    rng = np.random.default_rng(7)
    # Build timestamps with 100 gaps > 0.25s
    dts = rng.choice([0.05, 0.1, 0.4, 1.2], size=400, p=[0.4, 0.35, 0.15, 0.10])
    odom_ts = np.concatenate([[0.0], np.cumsum(dts)])
    t_starts = rng.uniform(-1.0, odom_ts[-1], size=300)
    t_ends = t_starts + rng.uniform(0.0, 6.4, size=300)
    gap_idx = np.flatnonzero(np.diff(odom_ts) > 0.25)

    fast = _odom_has_gap_in_intervals(odom_ts, t_starts, t_ends, max_gap_s=0.25)
    brute = np.zeros(len(t_starts), dtype=bool)
    for g in gap_idx:
        brute |= (t_starts < odom_ts[g + 1]) & (t_ends > odom_ts[g])
    np.testing.assert_array_equal(fast, brute)

    # Exact boundary-touching check on an isolated gap (0.1, 1.0)
    iso_ts = np.array([0.0, 0.1, 1.0, 1.1, 1.2])
    iso_res = _odom_has_gap_in_intervals(
        iso_ts,
        np.array([0.0, 1.0, 0.05, 0.5]),
        np.array([0.1, 1.2, 0.15, 1.1]),
        max_gap_s=0.25,
    )
    assert iso_res.tolist() == [False, False, True, True]


def test_image_gap_straddling_horizon_never_leaks(tmp_path: Path) -> None:
    # 1. 120-frame sequence split at frame 59/60 by a 1.1s gap: neither half reaches 6.4s => 0 clips!
    seq_short = tmp_path / "seq_short_gap"
    (seq_short / "image_left_color").mkdir(parents=True)
    t_short = np.arange(120, dtype=np.float64) * 0.1
    t_short[60:] += 1.0  # gap (5.9, 7.0)
    np.savetxt(seq_short / "image_left_color" / "timestamps.txt", t_short)
    _write_synthetic_odom(seq_short / "super_odom", np.linspace(0.0, 15.0, 1501))
    res_short = load_synced_sequence(seq_short, stride=1, max_gap_s=0.25)
    assert len(res_short.clips) == 0

    # 2. 220-frame sequence with a 5.0s blackout between frame 99 (t=9.9) and frame 100 (t=15.0)
    seq_long = tmp_path / "seq_long_gap"
    (seq_long / "image_left_color").mkdir(parents=True)
    t_long = np.arange(220, dtype=np.float64) * 0.1
    t_long[100:] += 5.0  # gap (9.9, 15.0)
    np.savetxt(seq_long / "image_left_color" / "timestamps.txt", t_long)
    _write_synthetic_odom(seq_long / "super_odom", np.linspace(0.0, 30.0, 3001))
    res_long = load_synced_sequence(seq_long, stride=1, max_gap_s=0.25)
    assert len(res_long.clips) > 0

    kept_frames = {c.frame_idx for c in res_long.clips}
    # Frame 35 has t0=3.5, t0+6.4=9.9 (exact end of pre-gap segment) => valid
    assert 35 in kept_frames
    # Frame 36 (t0+6.4=10.0) enters the interior blackout (9.9, 15.0) => MUST be dropped!
    # Frames 36..103 either enter (9.9, 15.0) or have dt_prev <= 0.3s (< 0.5-0.15) => MUST be dropped
    for f in range(36, 104):
        assert f not in kept_frames
    # Frame 105 (t0=15.5, prev=100 at 15.0, t0+6.4=21.9 <= 26.9) => valid
    assert 105 in kept_frames
    for c in res_long.clips:
        t_prev = t_long[c.prev_frame_idx]
        t_end = c.timestamp + 6.4
        # Strict zero overlap with interior blackout (9.9, 15.0)
        assert not (t_prev < 15.0 and t_end > 9.9 + 1e-6)


def test_corrupt_image_timestamps_nan_spikes_and_duplicates(tmp_path: Path) -> None:
    seq_dir = tmp_path / "seq_corrupt_ts"
    (seq_dir / "image_left_color").mkdir(parents=True)
    t_img = 100.0 + np.arange(260, dtype=np.float64) * 0.1
    t_img[30] = np.nan           # NaN timestamp
    t_img[120] = 0.0             # backward spike
    t_img[150] = 999.0           # forward spike
    t_img[200] = t_img[199]      # duplicate timestamp
    np.savetxt(seq_dir / "image_left_color" / "timestamps.txt", t_img)
    _write_synthetic_odom(seq_dir / "super_odom", np.linspace(99.0, 130.0, 3101))

    res = load_synced_sequence(seq_dir, stride=1, max_gap_s=0.25)
    assert len(res.clips) > 0
    bad_indices = {30, 120, 150, 200}
    for c in res.clips:
        assert c.frame_idx not in bad_indices
        assert c.prev_frame_idx not in bad_indices
        assert abs((t_img[c.frame_idx] - t_img[c.prev_frame_idx]) - 0.5) <= 0.15
        # Segment [prev_frame_idx .. frame_idx] must be strictly finite and monotonic
        seg = t_img[c.prev_frame_idx : c.frame_idx + 1]
        assert np.all(np.isfinite(seg))
        assert np.all(np.diff(seg) > 0.0)


def test_super_odom_vs_gps_odom_parity_and_partial_fallback(tmp_path: Path) -> None:
    # 1. Both super_odom (body velocity) and gps_odom (world velocity) present => prefer super_odom
    #    and verify identical ego FLU velocities and trajectories!
    seq_both = tmp_path / "seq_both"
    (seq_both / "image_left_color").mkdir(parents=True)
    t_img = np.arange(120, dtype=np.float64) * 0.1
    np.savetxt(seq_both / "image_left_color" / "timestamps.txt", t_img)
    t_odom = np.linspace(0.0, 13.0, 1301)
    _write_synthetic_odom(seq_both / "super_odom", t_odom, yaw=np.pi / 2.0, speed=4.0, world_velocity=False)
    _write_synthetic_odom(seq_both / "gps_odom", t_odom, yaw=np.pi / 2.0, speed=4.0, world_velocity=True)

    res_super = load_synced_sequence(seq_both, stride=2, prefer_odom="super_odom")
    res_gps = load_synced_sequence(seq_both, stride=2, prefer_odom="gps_odom")
    assert res_super.odom_source == "super_odom"
    assert res_gps.odom_source == "gps_odom"
    assert len(res_super.clips) == len(res_gps.clips) > 0
    for cs, cg in zip(res_super.clips, res_gps.clips):
        np.testing.assert_allclose(cs.v0_ego, [4.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(cg.v0_ego, [4.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(cs.traj_ego_3d, cg.traj_ego_3d, atol=1e-6)

    # Invalid prefer_odom must raise ValueError
    with pytest.raises(ValueError):
        load_synced_sequence(seq_both, prefer_odom="superodom")

    # 2. Partially broken super_odom (50 valid rows covering only [0, 0.49]s) must fall back to gps_odom
    seq_partial = tmp_path / "seq_partial_super"
    (seq_partial / "image_left_color").mkdir(parents=True)
    np.savetxt(seq_partial / "image_left_color" / "timestamps.txt", t_img)
    _write_synthetic_odom(seq_partial / "super_odom", np.linspace(0.0, 0.49, 50), world_velocity=False)
    _write_synthetic_odom(seq_partial / "gps_odom", t_odom, world_velocity=True)

    res_fb = load_synced_sequence(seq_partial, stride=2, prefer_odom="super_odom")
    assert res_fb.odom_source == "gps_odom"
    assert len(res_fb.clips) == len(res_gps.clips)

    # 3. High num_steps (50 Hz spline grid) must NOT shift candidate start frame on 10 Hz camera
    res_64 = load_synced_sequence(seq_both, num_steps=64, horizon_s=6.4, stride=1)
    res_320 = load_synced_sequence(seq_both, num_steps=320, horizon_s=6.4, stride=1)
    assert [c.frame_idx for c in res_320.clips] == [c.frame_idx for c in res_64.clips]
    assert 5 in {c.frame_idx for c in res_320.clips}


def test_zero_norm_quaternion_filtered_and_odom_gap_dropped(tmp_path: Path) -> None:
    seq_dir = tmp_path / "seq_zero_quat"
    (seq_dir / "image_left_color").mkdir(parents=True)
    t_img = np.arange(180, dtype=np.float64) * 0.1
    np.savetxt(seq_dir / "image_left_color" / "timestamps.txt", t_img)
    # 10 Hz odom where 5 consecutive rows (t=8.0..8.4) have zero-norm quaternions => 0.6s gap
    t_odom = np.arange(200, dtype=np.float64) * 0.1
    _write_synthetic_odom(
        seq_dir / "super_odom", t_odom, zero_quat_indices=[80, 81, 82, 83, 84]
    )

    res = load_synced_sequence(seq_dir, stride=1, max_gap_s=0.25)
    assert res.dropped_odom_gap > 0
    for c in res.clips:
        # No clip's [t_prev, t0+6.4] may cross the (7.9, 8.5) odom gap created by dropped zero-quats
        assert not (t_img[c.prev_frame_idx] < 8.5 and c.timestamp + 6.4 > 7.9)


def test_image_topic_reader_dir_and_tar_with_missing_and_corrupt_frames(tmp_path: Path) -> None:
    # Build identical dir and .tar topics with 100 timestamps, missing frame 10, corrupt frame 20
    t_img = np.arange(100, dtype=np.float64) * 0.1
    png_bytes = _write_dummy_png_bytes((20, 200, 40))

    seq_dir_mode = tmp_path / "seq_dir"
    img_dir = seq_dir_mode / "image_left_color"
    img_dir.mkdir(parents=True)
    np.savetxt(img_dir / "timestamps.txt", t_img)
    for i in range(100):
        if i == 10:
            continue
        (img_dir / f"{i:06d}.png").write_bytes(b"corrupt" if i == 20 else png_bytes)
    _write_synthetic_odom(seq_dir_mode / "super_odom", np.linspace(0.0, 12.0, 1201))

    seq_tar_mode = tmp_path / "seq_tar"
    seq_tar_mode.mkdir(parents=True)
    tar_path = seq_tar_mode / "image_left_color.tar"
    with tarfile.open(tar_path, "w") as tf:
        ts_buf = io.BytesIO()
        np.savetxt(ts_buf, t_img)
        ts_bytes = ts_buf.getvalue()
        ti = tarfile.TarInfo("./timestamps.txt")
        ti.size = len(ts_bytes)
        tf.addfile(ti, io.BytesIO(ts_bytes))
        for i in range(100):
            if i == 10:
                continue
            data = b"corrupt" if i == 20 else png_bytes
            ti_im = tarfile.TarInfo(f"./{i:06d}.png")
            ti_im.size = len(data)
            tf.addfile(ti_im, io.BytesIO(data))
    _write_synthetic_odom(seq_tar_mode / "super_odom", np.linspace(0.0, 12.0, 1201))

    discovered = discover_tartandrive_sequences(tmp_path)
    assert [p.name for p in discovered] == ["seq_dir", "seq_tar"]

    for seq_p, topic_p in [(seq_dir_mode, img_dir), (seq_tar_mode, tar_path)]:
        with ImageTopicReader(topic_p) as reader:
            assert 10 not in reader.available_indices()
            assert 20 in reader.available_indices()
            res = load_synced_sequence(seq_p, stride=1, image_reader=reader)
            # Missing frame 10 must drop BOTH frame_idx=10 and frame_idx=15 (prev=10)
            assert res.dropped_missing_image == 2
            for c in res.clips:
                assert c.frame_idx != 10 and c.prev_frame_idx != 10
            # Reading with skip_corrupt=True must skip frame 20 cleanly without crashing
            decoded = {
                idx for idx, _ in reader.iter_frames_in_storage_order({5, 10, 20, 25}, skip_corrupt=True)
            }
            assert decoded == {5, 25}

    # Truncated/corrupt .tar archive must close file handle in __enter__ on error (unlockable on Windows)
    bad_tar = tmp_path / "truncated.tar"
    bad_tar.write_bytes(b"not a valid tar header" * 30)
    bad_reader = ImageTopicReader(bad_tar)
    with pytest.raises((tarfile.ReadError, EOFError)):
        bad_reader.__enter__()
    assert bad_reader._tf is None
    bad_tar.unlink()


def test_slam_jump_filter_lookback_future_velocity_and_reversing_flag(tmp_path: Path) -> None:
    # 1. Pose teleport jump (+5.0 m in 0.1 s = 50 m/s) at t=8.0s must drop clips whose
    #    [t-0.5s, t+6.4s] window crosses t=8.0s (including lookback window t in [8.0, 8.5]!)
    seq_jump = tmp_path / "seq_jump"
    (seq_jump / "image_left_color").mkdir(parents=True)
    t_img = np.arange(180, dtype=np.float64) * 0.1
    np.savetxt(seq_jump / "image_left_color" / "timestamps.txt", t_img)

    t_odom = np.linspace(0.0, 19.0, 1901)
    q = np.tile(_yaw_quat(0.0), (len(t_odom), 1))
    pos = np.column_stack([4.0 * t_odom, np.zeros_like(t_odom), np.zeros_like(t_odom)])
    pos[t_odom >= 8.0, 0] += 5.0  # instantaneous +5 m teleport at t=8.0s
    vel = np.tile(np.array([4.0, 0.0, 0.0]), (len(t_odom), 1))
    ang = np.tile(np.array([0.0, 0.0, -0.15]), (len(t_odom), 1))
    (seq_jump / "super_odom").mkdir(parents=True)
    np.savetxt(seq_jump / "super_odom" / "timestamps.txt", t_odom)
    np.save(seq_jump / "super_odom" / "odometry.npy", np.hstack([pos, q, vel, ang]))

    res = load_synced_sequence(seq_jump, stride=1, max_step_speed_mps=22.0)
    assert res.dropped_slam_jump > 0
    kept_frames = {c.frame_idx for c in res.clips}
    # Frame 83 (t0=8.3, t_prev=7.8) has the jump inside its [t-0.5s, t] lookback => MUST be dropped
    assert 83 not in kept_frames
    # Frame 50 (t0=5.0, t_end=11.4) has the jump inside its future horizon => MUST be dropped
    assert 50 not in kept_frames
    # Frame 10 (t0=1.0, t_end=7.4) and Frame 90 (t0=9.0, t_prev=8.5) are clean => kept
    assert 10 in kept_frames and 90 in kept_frames
    assert abs(res.clips[0].yaw_rate_rps - (-0.15)) < 1e-6
    assert not res.clips[0].is_reversing

    # 2. Reported velocity spike > 22 m/s at t=8.0s (even with smooth pose) must also drop clips
    seq_vspike = tmp_path / "seq_vspike"
    (seq_vspike / "image_left_color").mkdir(parents=True)
    np.savetxt(seq_vspike / "image_left_color" / "timestamps.txt", t_img)
    pos_clean = np.column_stack([4.0 * t_odom, np.zeros_like(t_odom), np.zeros_like(t_odom)])
    vel_spike = vel.copy()
    vel_spike[np.argmin(np.abs(t_odom - 8.0)), 0] = 30.0
    (seq_vspike / "super_odom").mkdir(parents=True)
    np.savetxt(seq_vspike / "super_odom" / "timestamps.txt", t_odom)
    np.save(seq_vspike / "super_odom" / "odometry.npy", np.hstack([pos_clean, q, vel_spike, ang]))
    res_v = load_synced_sequence(seq_vspike, stride=1, max_step_speed_mps=22.0)
    assert res_v.dropped_slam_jump > 0
    assert 83 not in {c.frame_idx for c in res_v.clips}
    assert 50 not in {c.frame_idx for c in res_v.clips}

    # 3. Reversing sequence sets is_reversing=True and signed vx_mps < 0
    seq_rev = tmp_path / "seq_rev"
    (seq_rev / "image_left_color").mkdir(parents=True)
    np.savetxt(seq_rev / "image_left_color" / "timestamps.txt", t_img[:100])
    _write_synthetic_odom(seq_rev / "super_odom", np.linspace(0.0, 12.0, 1201), yaw=0.0, speed=-1.5)
    res_rev = load_synced_sequence(seq_rev, stride=2, max_step_speed_mps=22.0)
    assert len(res_rev.clips) > 0
    assert all(c.is_reversing and c.vx_mps < -1.0 for c in res_rev.clips)

