"""Inspect raw TartanDrive 2.0 directory structure, topics, odometry, and calibration files.

Usage:
    python scripts/00_inspect_raw.py --raw-root C:\\Users\\J\\Desktop\\offroad_spline_irl\\data\\tartandrive2
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

DEFAULT_RAW_ROOT = Path(r"C:\Users\J\Desktop\offroad_spline_irl\data\tartandrive2")

CALIB_KEYWORDS = (
    "calib",
    "intrinsic",
    "extrinsic",
    "camera_info",
    "cam_info",
    "tf",
    "yaml",
    "yml",
    "urdf",
)


def is_archive(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".tar") or name.endswith(".tar.gz") or name.endswith(".tgz")


def topic_base_name(entry: Path) -> str:
    name = entry.name
    for suffix in (".tar.gz", ".tgz", ".tar"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return name


def discover_sequences(raw_root: Path) -> tuple[list[Path], list[Path]]:
    """Return (sequence_dirs, other_top_level_entries)."""
    seq_dirs: list[Path] = []
    others: list[Path] = []

    for entry in sorted(raw_root.iterdir(), key=lambda p: p.name):
        if entry.is_dir():
            # Check if this dir directly contains topic dirs/tars or is a container dir
            children = list(entry.iterdir())
            child_names = {topic_base_name(c) for c in children}
            looks_like_seq = any(
                k in child_names
                for k in (
                    "image_left_color",
                    "super_odom",
                    "gps_odom",
                    "odom",
                    "imu",
                    "lidar",
                    "cmd",
                )
            ) or any(
                "image" in n or "odom" in n for n in child_names
            )
            if looks_like_seq:
                seq_dirs.append(entry)
            else:
                # Could be a split/date container or calibration folder
                nested_seqs = []
                for sub in sorted(children, key=lambda p: p.name):
                    if sub.is_dir():
                        sub_names = {topic_base_name(c) for c in sub.iterdir()}
                        if any("image" in n or "odom" in n for n in sub_names):
                            nested_seqs.append(sub)
                if nested_seqs:
                    seq_dirs.extend(nested_seqs)
                else:
                    others.append(entry)
        else:
            others.append(entry)
    return seq_dirs, others


def peek_topic(entry: Path, max_files: int = 8) -> dict[str, Any]:
    """Inspect a single topic folder or .tar archive without full extraction."""
    info: dict[str, Any] = {
        "name": entry.name,
        "kind": "tar" if entry.is_file() and is_archive(entry) else ("dir" if entry.is_dir() else "file"),
    }
    if entry.is_dir():
        files = sorted(
            [p for p in entry.rglob("*") if p.is_file()],
            key=lambda p: str(p.relative_to(entry)),
        )
        info["file_count"] = len(files)
        info["sample_files"] = [str(p.relative_to(entry).as_posix()) for p in files[:max_files]]
        exts = Counter(p.suffix.lower() for p in files)
        info["extensions"] = dict(exts.most_common(10))

        # Inspect small metadata / numpy / text / sample image
        details: dict[str, Any] = {}
        for p in files:
            rel = p.relative_to(entry).as_posix()
            suf = p.suffix.lower()
            if suf == ".npy" and rel not in details and len(details) < 4:
                try:
                    arr = np.load(p, allow_pickle=False)
                    details[rel] = {
                        "shape": list(arr.shape),
                        "dtype": str(arr.dtype),
                        "first_row": arr[0].tolist() if arr.size > 0 else None,
                        "last_row": arr[-1].tolist() if arr.size > 0 else None,
                    }
                except Exception as exc:
                    details[rel] = f"npy load error: {exc}"
            elif suf in (".txt", ".csv", ".yaml", ".yml", ".json") and rel not in details and len(details) < 6:
                try:
                    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
                    details[rel] = {
                        "num_lines": len(lines),
                        "head": lines[:5],
                        "tail": lines[-2:] if len(lines) > 5 else [],
                    }
                except Exception as exc:
                    details[rel] = f"text read error: {exc}"
            elif suf in (".png", ".jpg", ".jpeg") and "_sample_image" not in details:
                try:
                    with Image.open(p) as im:
                        details["_sample_image"] = {
                            "file": rel,
                            "size_wh": list(im.size),
                            "mode": im.mode,
                        }
                except Exception as exc:
                    details["_sample_image"] = f"image read error: {exc}"
        if details:
            info["details"] = details

    elif entry.is_file() and is_archive(entry):
        info["size_mb"] = round(entry.stat().st_size / (1024 * 1024), 2)
        try:
            with tarfile.open(entry, "r:*") as tf:
                members = [m for m in tf.getmembers() if m.isfile()]
                info["file_count"] = len(members)
                info["sample_files"] = [m.name for m in members[:max_files]]
                exts = Counter(Path(m.name).suffix.lower() for m in members)
                info["extensions"] = dict(exts.most_common(10))

                details = {}
                for m in members:
                    suf = Path(m.name).suffix.lower()
                    if suf == ".npy" and m.name not in details and len(details) < 4:
                        try:
                            f = tf.extractfile(m)
                            assert f is not None
                            with f:
                                arr = np.load(io.BytesIO(f.read()), allow_pickle=False)
                            details[m.name] = {
                                "shape": list(arr.shape),
                                "dtype": str(arr.dtype),
                                "first_row": arr[0].tolist() if arr.size > 0 else None,
                                "last_row": arr[-1].tolist() if arr.size > 0 else None,
                            }
                        except Exception as exc:
                            details[m.name] = f"npy load error: {exc}"
                    elif suf in (".txt", ".csv", ".yaml", ".yml", ".json") and m.name not in details and len(details) < 6:
                        try:
                            f = tf.extractfile(m)
                            assert f is not None
                            lines = f.read().decode("utf-8", errors="replace").splitlines()
                            details[m.name] = {
                                "num_lines": len(lines),
                                "head": lines[:5],
                                "tail": lines[-2:] if len(lines) > 5 else [],
                            }
                        except Exception as exc:
                            details[m.name] = f"text read error: {exc}"
                    elif suf in (".png", ".jpg", ".jpeg") and "_sample_image" not in details:
                        try:
                            f = tf.extractfile(m)
                            assert f is not None
                            with Image.open(f) as im:
                                details["_sample_image"] = {
                                    "file": m.name,
                                    "size_wh": list(im.size),
                                    "mode": im.mode,
                                }
                        except Exception as exc:
                            details["_sample_image"] = f"image read error: {exc}"
                if details:
                    info["details"] = details
        except Exception as exc:
            info["tar_error"] = str(exc)

    return info


def find_calibration_files(raw_root: Path, seq_dirs: list[Path], others: list[Path]) -> list[Path]:
    """Find candidate calibration / intrinsics / extrinsics files."""
    found: list[Path] = []
    # Scan top-level other files/dirs thoroughly
    for item in others:
        if item.is_file():
            found.append(item)
        elif item.is_dir():
            for p in sorted(item.rglob("*")):
                if p.is_file():
                    found.append(p)

    # Scan inside sequences at depth <= 2 (avoid walking millions of image files)
    for seq in seq_dirs:
        for child in sorted(seq.iterdir(), key=lambda p: p.name):
            low = child.name.lower()
            if child.is_file():
                if any(k in low for k in CALIB_KEYWORDS) or child.suffix.lower() in (
                    ".yaml",
                    ".yml",
                    ".json",
                    ".txt",
                    ".xml",
                    ".ini",
                ):
                    found.append(child)
            elif child.is_dir() and any(k in low for k in CALIB_KEYWORDS):
                for p in sorted(child.rglob("*")):
                    if p.is_file():
                        found.append(p)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect raw TartanDrive 2.0 dataset.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=DEFAULT_RAW_ROOT,
        help="Path to raw TartanDrive 2.0 directory",
    )
    parser.add_argument(
        "--peek-seqs",
        type=int,
        default=2,
        help="Number of sequences to peek inside topics for schema details",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save full JSON inspection report",
    )
    args = parser.parse_args()

    raw_root: Path = args.raw_root
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw root does not exist: {raw_root}")

    seq_dirs, others = discover_sequences(raw_root)
    print(f"Raw root: {raw_root}")
    print(f"Sequences discovered: {len(seq_dirs)}")
    print(f"Other top-level entries ({len(others)}): {[p.name for p in others]}")
    print()

    topic_format_counts: dict[str, Counter[str]] = defaultdict(Counter)
    seq_topics: dict[str, dict[str, str]] = {}

    odom_stats = Counter()
    odom_details: list[dict[str, Any]] = []

    for seq in seq_dirs:
        rel_seq = seq.relative_to(raw_root).as_posix()
        topics: dict[str, str] = {}
        for child in sorted(seq.iterdir(), key=lambda p: p.name):
            base = topic_base_name(child)
            kind = (
                "tar"
                if child.is_file() and is_archive(child)
                else ("dir" if child.is_dir() else f"file({child.suffix.lower()})")
            )
            topic_format_counts[base][kind] += 1
            topics[base] = kind
        seq_topics[rel_seq] = topics

        has_super = any("super_odom" in k for k in topics)
        has_gps = any("gps_odom" in k for k in topics)
        has_img = any("image_left_color" in k for k in topics)
        if has_super and has_gps:
            odom_stats["both_super_and_gps"] += 1
        elif has_super:
            odom_stats["super_odom_only"] += 1
        elif has_gps:
            odom_stats["gps_odom_only"] += 1
        else:
            odom_stats["neither_odom"] += 1
        if has_img:
            odom_stats["has_image_left_color"] += 1

        odom_details.append(
            {
                "seq": rel_seq,
                "has_image_left_color": has_img,
                "has_super_odom": has_super,
                "has_gps_odom": has_gps,
                "odom_topics": [k for k in topics if "odom" in k or "gps" in k],
            }
        )

    print("=== Topic Inventory Across All Sequences ===")
    for topic in sorted(topic_format_counts):
        counts = dict(topic_format_counts[topic])
        total = sum(counts.values())
        print(f"  {topic:35s} total={total:3d}  formats={counts}")
    print()

    print("=== Odometry & Front-Left Image Availability ===")
    for k, v in sorted(odom_stats.items()):
        print(f"  {k:28s}: {v} / {len(seq_dirs)}")
    missing_super = [d["seq"] for d in odom_details if not d["has_super_odom"]]
    missing_img = [d["seq"] for d in odom_details if not d["has_image_left_color"]]
    if missing_super:
        print(f"  Sequences WITHOUT super_odom ({len(missing_super)}): {missing_super}")
    if missing_img:
        print(f"  Sequences WITHOUT image_left_color ({len(missing_img)}): {missing_img}")
    print()

    calib_files = find_calibration_files(raw_root, seq_dirs, others)
    print(f"=== Calibration / Metadata Files Found ({len(calib_files)}) ===")
    for cf in calib_files[:40]:
        print(f"  {cf.relative_to(raw_root).as_posix()}")
    if len(calib_files) > 40:
        print(f"  ... and {len(calib_files) - 40} more")
    print()

    # Print contents of unique calibration-like text/yaml files (up to 6)
    shown_names: set[str] = set()
    print("=== Sample Calibration File Contents ===")
    for cf in calib_files:
        if cf.suffix.lower() not in (".yaml", ".yml", ".json", ".txt", ".ini", ".xml"):
            continue
        if cf.name in shown_names and len(shown_names) >= 3:
            continue
        if len(shown_names) >= 8:
            break
        shown_names.add(cf.name)
        print(f"--- {cf.relative_to(raw_root).as_posix()} ---")
        text = cf.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        for line in lines[:40]:
            print(f"  {line}")
        if len(lines) > 40:
            print(f"  ... ({len(lines)} lines total)")
    print()

    # Deep peek into key topics of the first N sequences
    peeks: dict[str, Any] = {}
    key_topics_substr = ("image_left_color", "super_odom", "gps_odom", "odom", "calib", "camera")
    print(f"=== Deep Schema Peek (first {args.peek_seqs} sequences) ===")
    for seq in seq_dirs[: args.peek_seqs]:
        rel_seq = seq.relative_to(raw_root).as_posix()
        peeks[rel_seq] = {}
        print(f"\nSequence: {rel_seq}")
        for child in sorted(seq.iterdir(), key=lambda p: p.name):
            base = topic_base_name(child)
            if any(s in base.lower() for s in key_topics_substr):
                info = peek_topic(child)
                peeks[rel_seq][child.name] = info
                print(f"  Topic: {child.name} ({info['kind']})")
                print(f"    files={info.get('file_count')}, exts={info.get('extensions')}")
                print(f"    sample_files={info.get('sample_files')}")
                if "details" in info:
                    for dk, dv in info["details"].items():
                        print(f"    detail[{dk}]: {dv}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "raw_root": str(raw_root),
            "num_sequences": len(seq_dirs),
            "sequences": [s.relative_to(raw_root).as_posix() for s in seq_dirs],
            "other_top_level": [p.name for p in others],
            "topic_format_counts": {k: dict(v) for k, v in topic_format_counts.items()},
            "odom_stats": dict(odom_stats),
            "odom_details": odom_details,
            "calibration_files": [cf.relative_to(raw_root).as_posix() for cf in calib_files],
            "peeks": peeks,
        }
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
