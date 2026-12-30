"""End-to-end tests for scripts/01_pack_and_verify.py and packaging invariants."""

from __future__ import annotations

import importlib.util
import io
import json
import tarfile
from pathlib import Path, PurePosixPath
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from clamp.bspline import ClampedBSpline

# Load scripts/01_pack_and_verify.py as a module for direct unit + e2e testing
_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "01_pack_and_verify.py"
_SPEC = importlib.util.spec_from_file_location("pack_and_verify", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
pv = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pv)


def _create_synthetic_sequence(
    raw_root: Path,
    seq_name: str,
    num_frames: int = 100,
    as_tar: bool = True,
    missing_frames: set[int] | None = None,
    corrupt_frames: set[int] | None = None,
) -> Path:
    missing = missing_frames or set()
    corrupt = corrupt_frames or set()
    seq_dir = raw_root / seq_name
    seq_dir.mkdir(parents=True, exist_ok=True)

    t_img = np.arange(num_frames, dtype=np.float64) * 0.1
    buf = io.BytesIO()
    Image.new("RGB", (128, 68), color=(60, 140, 200)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    if as_tar:
        with tarfile.open(seq_dir / "image_left_color.tar", "w") as tf:
            ts_buf = io.BytesIO()
            np.savetxt(ts_buf, t_img)
            ts_bytes = ts_buf.getvalue()
            ti = tarfile.TarInfo("./timestamps.txt")
            ti.size = len(ts_bytes)
            tf.addfile(ti, io.BytesIO(ts_bytes))
            for i in range(num_frames):
                if i in missing:
                    continue
                data = b"not-a-png" if i in corrupt else png_bytes
                ti_im = tarfile.TarInfo(f"./{i:06d}.png")
                ti_im.size = len(data)
                tf.addfile(ti_im, io.BytesIO(data))
    else:
        img_dir = seq_dir / "image_left_color"
        img_dir.mkdir(parents=True)
        np.savetxt(img_dir / "timestamps.txt", t_img)
        for i in range(num_frames):
            if i in missing:
                continue
            (img_dir / f"{i:06d}.png").write_bytes(b"not-a-png" if i in corrupt else png_bytes)

    t_odom = np.linspace(0.0, num_frames * 0.1 + 1.0, num_frames * 10 + 101)
    q = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (len(t_odom), 1))
    pos = np.column_stack([4.0 * t_odom, 0.1 * np.sin(0.3 * t_odom), np.zeros_like(t_odom)])
    vel = np.column_stack([np.full_like(t_odom, 4.0), 0.03 * np.cos(0.3 * t_odom), np.zeros_like(t_odom)])
    odom = np.hstack([pos, q, vel, np.zeros_like(vel)])
    odom_dir = seq_dir / "super_odom"
    odom_dir.mkdir(parents=True)
    np.savetxt(odom_dir / "timestamps.txt", t_odom)
    np.save(odom_dir / "odometry.npy", odom)
    return seq_dir


def test_readme_exists_for_pyproject() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'readme = "README.md"' in pyproject_text
    assert (repo_root / "README.md").is_file()


def test_deterministic_run_split_and_subsets() -> None:
    seqs = [f"seq_{i:02d}" for i in range(10)]
    tr0, va0 = pv.deterministic_run_split(seqs, val_ratio=0.0, seed=42)
    assert tr0 == seqs and va0 == []

    tr1, va1 = pv.deterministic_run_split(seqs, val_ratio=0.2, seed=42)
    tr2, va2 = pv.deterministic_run_split(seqs, val_ratio=0.2, seed=42)
    assert tr1 == tr2 and va1 == va2
    assert len(va1) == 2 and set(tr1).isdisjoint(va1)

    # Speed-stratified split: 10 sequences from 1 m/s to 10 m/s, 2 val seqs -> 1 slow half, 1 fast half
    p90_map = {f"seq_{i:02d}": float(i + 1) for i in range(10)}
    tr_s, va_s = pv.deterministic_run_split(seqs, val_ratio=0.2, seed=42, seq_p90_speeds=p90_map)
    assert len(va_s) == 2 and set(tr_s).isdisjoint(va_s)
    va_speeds = sorted(p90_map[s] for s in va_s)
    assert va_speeds[0] <= 5.0 and va_speeds[1] >= 6.0

    sample_ids = [f"s_{i:04d}" for i in range(120)]
    subs = pv.build_train_subsets(sample_ids, seed=42)
    assert len(subs["50"]) == 50
    assert len(subs["250"]) == 120
    assert len(subs["1000"]) == 120
    assert subs["full"] == sample_ids


def test_overlay_uturn_z_interpolation_and_frustum_gap_polylines() -> None:
    spline = ClampedBSpline()
    # Climbing U-turn: x rises 0..12 then drops back to 6 while z rises linearly 0..3.5
    t = spline.t_grid
    gt_3d = np.column_stack(
        [
            12.0 * np.sin(np.pi * t / 8.0),
            6.0 * (1.0 - np.cos(np.pi * t / 8.0)),
            3.5 * (t / 6.4),
        ]
    )
    c_z = pv.interpolate_control_point_z(gt_3d, spline)
    # Greville abscissae for default knots are [0.5, 5/6, 1.0] => z = [1.75, 2.917, 3.5]
    np.testing.assert_allclose(c_z, [1.75, 3.5 * 5.0 / 6.0, 3.5], atol=1e-3)

    # Frustum gap test: valid=[T, T, F, F, T, T] must NOT connect index 1 to index 4
    canvas = np.zeros((100, 200, 3), dtype=np.uint8)
    uv = np.array(
        [[10, 50], [30, 50], [80, 50], [120, 50], [170, 50], [190, 50]], dtype=np.float64
    )
    valid = np.array([True, True, False, False, True, True])
    pv._draw_valid_polylines(canvas, uv, valid, color=(0, 255, 0), thickness=2, dashed=False)
    # Midpoint at x=100 must remain black (no chord drawn across the gap!)
    assert int(canvas[50, 100].sum()) == 0
    # Both valid segments must be drawn
    assert int(canvas[50, 20].sum()) > 0
    assert int(canvas[50, 180].sum()) > 0


def test_pack_tar_single_pass_posix_missing_corrupt_and_atomic_cleanup(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    _create_synthetic_sequence(raw_root, "seq_a", num_frames=100, as_tar=True, missing_frames={10}, corrupt_frames={20})
    _create_synthetic_sequence(raw_root, "seq_b", num_frames=100, as_tar=False)
    _create_synthetic_sequence(raw_root, "seq_empty", num_frames=20, as_tar=True)  # < 6.4s => 0 clips

    tar_out = tmp_path / "nested" / "dir" / "packed.tar"
    unused_out_dir = tmp_path / "should_not_exist"
    overlay_dir = tmp_path / "overlays"

    args = pv.build_arg_parser().parse_args(
        [
            "--raw-root", str(raw_root),
            "--stride", "2",
            "--width", "168",
            "--height", "91",
            "--num-overlays", "4",
            "--overlay-dir", str(overlay_dir),
            "--out-dir", str(unused_out_dir),
            "--tar-out", str(tar_out),
            "--val-ratio", "0.35",
        ]
    )

    # Spy on tarfile.open in read mode to verify each .tar archive is opened at most ONCE!
    orig_open = tarfile.open
    read_opens: list[Path] = []

    def spy_open(name, mode="r", *a, **kw):
        if "r" in mode:
            read_opens.append(Path(name))
        return orig_open(name, mode, *a, **kw)

    with patch("tarfile.open", side_effect=spy_open):
        summary = pv.run_pack_and_verify(args)

    assert tar_out.is_file()
    assert not unused_out_dir.exists()
    assert summary["total_packed_samples"] > 0
    # Each raw .tar sequence (seq_a, seq_empty) was opened exactly ONCE!
    assert read_opens.count(raw_root / "seq_a" / "image_left_color.tar") == 1
    assert read_opens.count(raw_root / "seq_empty" / "image_left_color.tar") == 1

    # Inspect packed .tar invariants
    with tarfile.open(tar_out, "r") as tf:
        names = set(tf.getnames())
        assert "manifest.jsonl" in names
        assert "splits.json" in names
        # Every member name must be clean POSIX relative path (no backslashes or drive letters)
        for nm in names:
            assert "\\" not in nm and ":" not in nm

        manifest_lines = tf.extractfile("manifest.jsonl").read().decode("utf-8").splitlines()
        splits = json.loads(tf.extractfile("splits.json").read().decode("utf-8"))

        # seq_empty produced 0 clips so it must NOT appear in train_seqs or val_seqs
        assert "seq_empty" not in splits["train_seqs"]
        assert "seq_empty" not in splits["val_seqs"]

        seen_ids: set[str] = set()
        for line in manifest_lines:
            row = json.loads(line)
            seen_ids.add(row["sample_id"])
            assert "\\" not in row["img_prev"] and ":" not in row["img_prev"]
            assert "\\" not in row["img_curr"] and ":" not in row["img_curr"]
            # Invariant: EVERY referenced img_prev and img_curr MUST exist in the tar!
            assert row["img_prev"] in names
            assert row["img_curr"] in names
            # Missing frame 10 and corrupt frame 20 in seq_a must never appear in manifest
            if row["seq_id"] == "seq_a":
                assert row["frame_idx"] not in {10, 20}
                assert row["prev_frame_idx"] not in {10, 20}

        # Every ID in splits.json must exist in manifest.jsonl
        for subset_ids in splits["train_subsets"].values():
            assert set(subset_ids).issubset(seen_ids)
        assert set(splits["val_sample_ids"]).issubset(seen_ids)
        assert len(manifest_lines) == splits["num_train_samples"] + splits["num_val_samples"]

    # Atomic cleanup check: injected KeyboardInterrupt mid-pack must leave NO partial tar or .tmp behind
    fail_tar = tmp_path / "fail_dir" / "broken.tar"
    fail_args = pv.build_arg_parser().parse_args(
        [
            "--raw-root", str(raw_root),
            "--num-overlays", "0",
            "--tar-out", str(fail_tar),
        ]
    )
    with patch.object(pv, "resize_frame_no_crop", side_effect=KeyboardInterrupt("ctrl-c")):
        with pytest.raises(KeyboardInterrupt):
            pv.run_pack_and_verify(fail_args)
    assert not fail_tar.exists()
    assert list(fail_tar.parent.glob("*.tmp")) == []


def test_split_never_empty_with_zero_clip_sequences_and_all_corrupt_fails(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw_split"
    _create_synthetic_sequence(raw_root, "seq_a", num_frames=100, as_tar=True)
    _create_synthetic_sequence(raw_root, "seq_b", num_frames=100, as_tar=False)
    _create_synthetic_sequence(raw_root, "seq_empty", num_frames=20, as_tar=True)

    # Across seeds 0..3 with val_ratio=0.35, splitting ONLY active sequences guarantees
    # 1 train seq + 1 val seq with >0 samples in BOTH splits every single time!
    for seed in (0, 1, 2, 3):
        out_dir = tmp_path / f"packed_seed_{seed}"
        args = pv.build_arg_parser().parse_args(
            [
                "--raw-root", str(raw_root),
                "--stride", "2",
                "--width", "168",
                "--height", "91",
                "--num-overlays", "0",
                "--out-dir", str(out_dir),
                "--val-ratio", "0.35",
                "--seed", str(seed),
            ]
        )
        summary = pv.run_pack_and_verify(args)
        splits = json.loads((out_dir / "splits.json").read_text(encoding="utf-8"))
        assert len(splits["train_seqs"]) == 1
        assert len(splits["val_seqs"]) == 1
        assert splits["num_train_samples"] > 0
        assert splits["num_val_samples"] > 0
        assert summary["total_clips"] == summary["total_packed_samples"]

    # All-corrupt sequence in pack mode must raise RuntimeError and leave no .tar behind
    corrupt_root = tmp_path / "raw_all_corrupt"
    _create_synthetic_sequence(
        corrupt_root, "seq_bad", num_frames=100, as_tar=True, corrupt_frames=set(range(100))
    )
    bad_tar_out = tmp_path / "corrupt_out" / "empty.tar"
    bad_args = pv.build_arg_parser().parse_args(
        [
            "--raw-root", str(corrupt_root),
            "--num-overlays", "0",
            "--tar-out", str(bad_tar_out),
        ]
    )
    with pytest.raises(RuntimeError, match="Zero valid clips"):
        pv.run_pack_and_verify(bad_args)
    assert not bad_tar_out.exists()
    assert list(bad_tar_out.parent.glob("*.tmp")) == []

