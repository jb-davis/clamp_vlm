"""Multi-image VLM dataset, chat prompting, and prompt-masked SFT collator for clamp-vlm.

Inputs per sample:
    - 2 wide-aspect RGB frames: [I_{t-0.5s}, I_t] (672x364)
    - Signed ego kinematics prompt: vx (m/s), vy (m/s), yaw_rate (rad/s)
Target per sample:
    - `bspline_6int`: "XXX YYY | XXX YYY | XXX YYY"
    - `emma_dense`:   16 2-decimal (x, y) waypoints separated by " | "

Training invariants:
    - `enable_thinking=False` is passed to `apply_chat_template`.
    - All prompt tokens (system, images, user kinematics, assistant prefix) and padding
      tokens are masked to `-100` in `labels` so loss supervises ONLY target tokens + EOS.
    - `exclude_reversing=True` by default so rare blind backing-up recoveries do not
      pollute forward-camera SFT while remaining toggleable.
"""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

import numpy as np
from PIL import Image

from clamp.metrics import VALID_ENCODINGS

IGNORE_INDEX: int = -100
VALID_NAV_MODES: tuple[str, ...] = ("none", "cmd")
NAV_CMD_STRAIGHT: str = "nav: follow trail"
NAV_CMD_LEFT: str = "nav: bear left"
NAV_CMD_RIGHT: str = "nav: bear right"
NAV_MIN_FORWARD_X_M: float = 3.0
NAV_ANGLE_THRESH_DEG: float = 15.0

SYSTEM_PROMPT_BSPLINE = (
    "You are an off-road autonomous driving trajectory planner. "
    "Given two sequential front camera frames (t-0.5s and t) and current signed ego kinematics, "
    "output ONLY the 6 fixed-width 3-digit unsigned integers representing the 3 free cubic "
    "B-spline control knots in the exact format: XXX YYY | XXX YYY | XXX YYY"
)

SYSTEM_PROMPT_BSPLINE_NAV = (
    "You are an off-road autonomous driving trajectory planner. "
    "Given two sequential front camera frames (t-0.5s and t), current signed ego kinematics, "
    "and a coarse directional navigation command (follow trail / bear left / bear right), "
    "output ONLY the 6 fixed-width 3-digit unsigned integers representing the 3 free cubic "
    "B-spline control knots in the exact format: XXX YYY | XXX YYY | XXX YYY"
)

SYSTEM_PROMPT_EMMA_DENSE = (
    "You are an off-road autonomous driving trajectory planner. "
    "Given two sequential front camera frames (t-0.5s and t) and current signed ego kinematics, "
    "output ONLY the 16 future ego-frame waypoints (0.4s to 6.4s) as 2-decimal floats "
    "in the exact format: x.xx y.yy | x.xx y.yy | ..."
)

SYSTEM_PROMPT_EMMA_DENSE_NAV = (
    "You are an off-road autonomous driving trajectory planner. "
    "Given two sequential front camera frames (t-0.5s and t), current signed ego kinematics, "
    "and a coarse directional navigation command (follow trail / bear left / bear right), "
    "output ONLY the 16 future ego-frame waypoints (0.4s to 6.4s) as 2-decimal floats "
    "in the exact format: x.xx y.yy | x.xx y.yy | ..."
)


def compute_nav_command(
    gt_traj_xy: np.ndarray | Sequence[Sequence[float]],
    min_forward_x_m: float = NAV_MIN_FORWARD_X_M,
    angle_thresh_deg: float = NAV_ANGLE_THRESH_DEG,
) -> str:
    """Compute a coarse direction-only navigation command from net horizon heading.

    Uses `theta_end = atan2(y_end, x_end)` gated by `x_end > min_forward_x_m` (3.0 m) so
    near-stationary stops default to `"nav: follow trail"` without leaking speed or distance:
        theta_end > +15 deg  -> "nav: bear left"
        theta_end < -15 deg  -> "nav: bear right"
        otherwise            -> "nav: follow trail"
    """
    pts = np.asarray(gt_traj_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0:
        raise ValueError(f"gt_traj_xy must have shape (T>=1, 2), got {pts.shape}")
    x_end, y_end = float(pts[-1, 0]), float(pts[-1, 1])
    if not (np.isfinite(x_end) and np.isfinite(y_end)):
        raise ValueError(f"gt_traj_xy endpoint must be finite, got ({x_end}, {y_end})")
    if x_end <= min_forward_x_m:
        return NAV_CMD_STRAIGHT
    theta_deg = float(np.degrees(np.arctan2(y_end, x_end)))
    if theta_deg > angle_thresh_deg:
        return NAV_CMD_LEFT
    if theta_deg < -angle_thresh_deg:
        return NAV_CMD_RIGHT
    return NAV_CMD_STRAIGHT


def format_kinematics_prompt(
    vx_mps: float,
    vy_mps: float,
    yaw_rate_rps: float,
    encoding: str = "bspline_6int",
    nav_cmd: str | None = None,
) -> str:
    """Build signed ego kinematics user prompt text with optional coarse navigation intent."""
    if encoding not in VALID_ENCODINGS:
        raise ValueError(f"Unknown encoding {encoding!r}; expected one of {VALID_ENCODINGS}")
    task = (
        "Predict the 6-integer cubic B-spline knots for the next 6.4s."
        if encoding == "bspline_6int"
        else "Predict the 16 future waypoints (0.4s..6.4s) in ego FLU meters."
    )
    nav_segment = f" {nav_cmd}." if nav_cmd is not None else ""
    return (
        f"Camera frames: [t-0.5s, t]. "
        f"Ego kinematics: vx: {vx_mps:+.2f} m/s, vy: {vy_mps:+.2f} m/s, "
        f"yaw_rate: {yaw_rate_rps:+.2f} rad/s."
        f"{nav_segment} "
        f"{task}"
    )


def build_chat_messages(
    vx_mps: float,
    vy_mps: float,
    yaw_rate_rps: float,
    encoding: str = "bspline_6int",
    target_text: str | None = None,
    nav_cmd: str | None = None,
) -> list[dict[str, Any]]:
    """Construct HF multi-image chat messages for `[I_{t-0.5s}, I_t]` + signed kinematics."""
    if encoding == "bspline_6int":
        sys_prompt = SYSTEM_PROMPT_BSPLINE_NAV if nav_cmd is not None else SYSTEM_PROMPT_BSPLINE
    elif encoding == "emma_dense":
        sys_prompt = SYSTEM_PROMPT_EMMA_DENSE_NAV if nav_cmd is not None else SYSTEM_PROMPT_EMMA_DENSE
    else:
        raise ValueError(f"Unknown encoding {encoding!r}; expected one of {VALID_ENCODINGS}")
    user_text = format_kinematics_prompt(
        vx_mps=vx_mps,
        vy_mps=vy_mps,
        yaw_rate_rps=yaw_rate_rps,
        encoding=encoding,
        nav_cmd=nav_cmd,
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": user_text},
            ],
        },
    ]
    if target_text is not None:
        messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": target_text}]}
        )
    return messages


def apply_chat_template_no_thinking(
    processor: Any,
    messages: list[dict[str, Any]],
    add_generation_prompt: bool,
) -> str:
    """Apply processor chat template with `enable_thinking=False` when supported."""
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    template = getattr(processor, "chat_template", None)
    if template is None:
        tok = getattr(processor, "tokenizer", None)
        template = getattr(tok, "chat_template", None)
    # Only pass enable_thinking=False if the template uses it (or isn't inspectable as a string);
    # avoids transformers v5 processor_kwargs warning spam on non-thinking templates like Qwen3-VL.
    if not isinstance(template, str) or "enable_thinking" in template:
        kwargs["enable_thinking"] = False
    try:
        return processor.apply_chat_template(messages, **kwargs)
    except TypeError:
        # Fallback only if a processor/tokenizer wrapper does not accept enable_thinking
        kwargs.pop("enable_thinking", None)
        return processor.apply_chat_template(messages, **kwargs)


def resolve_data_root(data_root: Path | str | None = None) -> Path:
    """Resolve packed dataset root from explicit argument or `CLAMP_DATA_ROOT`."""
    if data_root is not None:
        return Path(data_root)
    env_val = os.environ.get("CLAMP_DATA_ROOT")
    if env_val:
        return Path(env_val)
    raise ValueError("data_root must be provided or CLAMP_DATA_ROOT environment variable set")


def resolve_posix_relpath(root: Path, rel_posix: str) -> Path:
    """Safely resolve a PurePosixPath stored in manifest.jsonl against `root`."""
    pure = PurePosixPath(rel_posix)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"Manifest path must be a safe relative POSIX path, got {rel_posix!r}")
    return root.joinpath(*pure.parts)


def load_manifest_records(
    data_root: Path | str,
    split: str = "train",
    subset: str | None = None,
    exclude_reversing: bool = True,
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Load and filter manifest records from `data_root/manifest.jsonl` + `splits.json`."""
    root = resolve_data_root(data_root)
    manifest_path = root / "manifest.jsonl"
    splits_path = root / "splits.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.jsonl not found in {root}")

    allowed_ids: set[str] | None = None
    if subset is not None:
        if split != "train":
            raise ValueError(f"subset={subset!r} is only valid for split='train', got {split!r}")
        if not exclude_reversing:
            if subset == "full":
                # Full train split with reversing clips included: load all split=='train' rows
                allowed_ids = None
            else:
                raise ValueError(
                    f"subset={subset!r} in splits.json is built from forward-only train clips; "
                    f"use subset='full' or subset=None when exclude_reversing=False."
                )
        else:
            if not splits_path.is_file():
                raise FileNotFoundError(f"splits.json required for subset={subset!r} in {root}")
            splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
            train_subsets = splits_data.get("train_subsets", {})
            if subset not in train_subsets:
                raise ValueError(
                    f"Unknown subset {subset!r}; available: {sorted(train_subsets.keys())}"
                )
            allowed_ids = set(train_subsets[subset])

    records: list[dict[str, Any]] = []
    if max_samples is not None and max_samples <= 0:
        return records
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("split") != split:
                continue
            if exclude_reversing and bool(row.get("is_reversing", False)):
                continue
            if allowed_ids is not None and row["sample_id"] not in allowed_ids:
                continue
            records.append(row)
            if max_samples is not None and len(records) >= max_samples:
                break

    return records


def _extract_signed_kinematics(row: dict[str, Any]) -> tuple[float, float, float]:
    if "vx_mps" in row and "vy_mps" in row:
        vx = float(row["vx_mps"])
        vy = float(row["vy_mps"])
    else:
        v0 = row["v0_ego"]
        vx, vy = float(v0[0]), float(v0[1])
    yaw_rate = float(row.get("yaw_rate_rps", 0.0))
    return vx, vy, yaw_rate


class ClampTrajectoryDataset:
    """Dataset yielding 2-frame RGB inputs + signed kinematics + trajectory target records.

    Compatible with `torch.utils.data.DataLoader` without importing torch at module import time.
    """

    def __init__(
        self,
        data_root: Path | str | None = None,
        split: str = "train",
        subset: str | None = None,
        encoding: str = "bspline_6int",
        nav_mode: str = "none",
        exclude_reversing: bool = True,
        max_samples: int | None = None,
    ) -> None:
        if encoding not in VALID_ENCODINGS:
            raise ValueError(f"Unknown encoding {encoding!r}; expected one of {VALID_ENCODINGS}")
        if nav_mode not in VALID_NAV_MODES:
            raise ValueError(f"Unknown nav_mode {nav_mode!r}; expected one of {VALID_NAV_MODES}")
        self.data_root = resolve_data_root(data_root)
        self.split = split
        self.subset = subset
        self.encoding = encoding
        self.nav_mode = nav_mode
        self.exclude_reversing = exclude_reversing
        self.records = load_manifest_records(
            data_root=self.data_root,
            split=split,
            subset=subset,
            exclude_reversing=exclude_reversing,
            max_samples=max_samples,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.records[idx]
        p_prev = resolve_posix_relpath(self.data_root, row["img_prev"])
        p_curr = resolve_posix_relpath(self.data_root, row["img_curr"])

        with Image.open(p_prev) as im0:
            img_prev = im0.convert("RGB")
        with Image.open(p_curr) as im1:
            img_curr = im1.convert("RGB")

        vx, vy, yaw_rate = _extract_signed_kinematics(row)
        gt_traj_xy = np.asarray(row["gt_traj_xy"], dtype=np.float64)
        nav_cmd = compute_nav_command(gt_traj_xy) if self.nav_mode == "cmd" else None
        target_text = (
            row["bspline_text"] if self.encoding == "bspline_6int" else row["emma_dense_text"]
        )

        return {
            "sample_id": row["sample_id"],
            "seq_id": row["seq_id"],
            "images": [img_prev, img_curr],
            "vx_mps": vx,
            "vy_mps": vy,
            "yaw_rate_rps": yaw_rate,
            "v0_ego": np.array([vx, vy], dtype=np.float64),
            "gt_traj_xy": gt_traj_xy,
            "target_text": target_text,
            "encoding": self.encoding,
            "nav_mode": self.nav_mode,
            "nav_cmd": nav_cmd,
            "is_reversing": bool(row.get("is_reversing", False)),
        }


def align_prompt_and_full_text(
    prompt_text: str,
    full_text: str,
    target_text: str,
) -> tuple[str, str]:
    """Ensure `full_text` starts with `prompt_text` so train and eval prefixes match identically.

    Handles Qwen3/Qwen3.5 templates where `add_generation_prompt=True, enable_thinking=False`
    inserts an empty `<think>\\n\\n</think>\\n\\n` block that single-turn assistant formatting
    may omit: in that case, preserves the exact trailing turn-end suffix after `target_text`
    and prefixes `prompt_text` so training matches greedy eval distribution 1:1.
    """
    if full_text.startswith(prompt_text):
        return prompt_text, full_text

    pos = full_text.rfind(target_text)
    if pos == -1:
        raise ValueError(
            "Target text not found inside rendered full chat text; cannot align prompt prefix."
        )
    trailing_suffix = full_text[pos + len(target_text) :]
    aligned_full = prompt_text + target_text + trailing_suffix
    return prompt_text, aligned_full


def compute_prompt_masked_labels(
    full_input_ids: Any,
    full_attention_mask: Any,
    prompt_input_ids: Any,
    prompt_attention_mask: Any,
    ignore_index: int = IGNORE_INDEX,
) -> Any:
    """Mask all prompt tokens and padding tokens to `-100` in `labels`.

    Works identically for both right-padded and left-padded batches by locating each
    sequence's non-padding span from `attention_mask` and verifying prompt prefix match.
    """
    import torch

    labels = full_input_ids.clone()
    batch_size = full_input_ids.shape[0]
    labels[full_attention_mask == 0] = ignore_index

    for i in range(batch_size):
        full_valid_pos = torch.nonzero(full_attention_mask[i] != 0, as_tuple=False).squeeze(-1)
        prompt_valid_pos = torch.nonzero(prompt_attention_mask[i] != 0, as_tuple=False).squeeze(-1)
        if full_valid_pos.numel() == 0:
            continue

        full_seq = full_input_ids[i, full_valid_pos]
        prompt_seq = prompt_input_ids[i, prompt_valid_pos]
        p_len = int(prompt_seq.numel())
        f_len = int(full_seq.numel())

        limit = min(p_len, f_len)
        matched = 0
        while matched < limit and int(full_seq[matched].item()) == int(prompt_seq[matched].item()):
            matched += 1

        if p_len > 0 and (matched == 0 or matched < p_len - 1):
            raise ValueError(
                f"Prompt/full token prefix mismatch for sample {i}: "
                f"matched={matched}, prompt_len={p_len}, full_len={f_len}"
            )

        if matched > 0:
            labels[i, full_valid_pos[:matched]] = ignore_index

        if not torch.any(labels[i] != ignore_index):
            raise ValueError(
                f"Sample {i} has zero unmasked target tokens after prompt masking "
                f"(prompt_len={p_len}, full_len={f_len}, matched={matched})"
            )

    return labels


class ClampSFTCollator:
    """Collate multi-image examples into processor tensors with prompt-masked `labels`.

    Uses a fast text-only suffix match to avoid running image preprocessing twice per batch
    whenever the processor exposes a `.tokenizer` and the target suffix matches the end of
    `full_input_ids` identically; otherwise falls back to exact full-prompt tokenization.
    """

    def __init__(
        self,
        processor: Any,
        encoding: str = "bspline_6int",
        max_length: int | None = None,
    ) -> None:
        if encoding not in VALID_ENCODINGS:
            raise ValueError(f"Unknown encoding {encoding!r}")
        self.processor = processor
        self.encoding = encoding
        self.max_length = max_length

    def _try_mask_via_target_suffix(
        self,
        full_input_ids: Any,
        full_attention_mask: Any,
        target_suffixes: list[str],
    ) -> Any | None:
        import torch

        tok = getattr(self.processor, "tokenizer", None)
        if tok is None or not hasattr(tok, "encode"):
            return None

        labels = full_input_ids.clone()
        labels[full_attention_mask == 0] = IGNORE_INDEX
        for i, suffix in enumerate(target_suffixes):
            suffix_ids = tok.encode(suffix, add_special_tokens=False)
            if not suffix_ids:
                return None
            valid_pos = torch.nonzero(full_attention_mask[i] != 0, as_tuple=False).squeeze(-1)
            full_seq = full_input_ids[i, valid_pos]
            f_len = int(full_seq.numel())
            s_len = len(suffix_ids)
            if s_len >= f_len:
                return None
            # Handle optional trailing EOS appended by processor after chat template text
            tail_exact = full_seq[f_len - s_len :].tolist()
            eos_id = getattr(tok, "eos_token_id", None)
            if tail_exact == suffix_ids:
                prompt_len = f_len - s_len
            elif (
                eos_id is not None
                and f_len > s_len + 1
                and int(full_seq[-1].item()) == int(eos_id)
                and full_seq[f_len - s_len - 1 : f_len - 1].tolist() == suffix_ids
            ):
                prompt_len = f_len - s_len - 1
            else:
                return None
            labels[i, valid_pos[:prompt_len]] = IGNORE_INDEX
        return labels

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        full_texts: list[str] = []
        prompt_texts: list[str] = []
        target_suffixes: list[str] = []
        batch_images: list[list[Image.Image]] = []

        for ex in batch:
            enc = ex.get("encoding", self.encoding)
            nav_cmd = ex.get("nav_cmd")
            prompt_msgs = build_chat_messages(
                vx_mps=ex["vx_mps"],
                vy_mps=ex["vy_mps"],
                yaw_rate_rps=ex["yaw_rate_rps"],
                encoding=enc,
                target_text=None,
                nav_cmd=nav_cmd,
            )
            full_msgs = build_chat_messages(
                vx_mps=ex["vx_mps"],
                vy_mps=ex["vy_mps"],
                yaw_rate_rps=ex["yaw_rate_rps"],
                encoding=enc,
                target_text=ex["target_text"],
                nav_cmd=nav_cmd,
            )
            raw_prompt = apply_chat_template_no_thinking(
                self.processor, prompt_msgs, add_generation_prompt=True
            )
            raw_full = apply_chat_template_no_thinking(
                self.processor, full_msgs, add_generation_prompt=False
            )
            aligned_prompt, aligned_full = align_prompt_and_full_text(
                raw_prompt, raw_full, ex["target_text"]
            )
            prompt_texts.append(aligned_prompt)
            full_texts.append(aligned_full)
            target_suffixes.append(aligned_full[len(aligned_prompt) :])
            batch_images.append(ex["images"])

        # Never silently truncate multimodal `<|image_pad|>` or target tokens
        full_inputs = self.processor(
            text=full_texts,
            images=batch_images,
            padding=True,
            return_tensors="pt",
        )
        if self.max_length is not None and int(full_inputs["input_ids"].shape[1]) > self.max_length:
            raise ValueError(
                f"Multimodal sequence length {int(full_inputs['input_ids'].shape[1])} "
                f"exceeds max_length={self.max_length}; refusing to truncate image/target tokens."
            )

        labels = self._try_mask_via_target_suffix(
            full_input_ids=full_inputs["input_ids"],
            full_attention_mask=full_inputs["attention_mask"],
            target_suffixes=target_suffixes,
        )
        if labels is None:
            prompt_inputs = self.processor(
                text=prompt_texts,
                images=batch_images,
                padding=True,
                return_tensors="pt",
            )
            labels = compute_prompt_masked_labels(
                full_input_ids=full_inputs["input_ids"],
                full_attention_mask=full_inputs["attention_mask"],
                prompt_input_ids=prompt_inputs["input_ids"],
                prompt_attention_mask=prompt_inputs["attention_mask"],
            )

        out = dict(full_inputs)
        out["labels"] = labels
        return out


class ClampEvalCollator:
    """Collate prompt-only multi-image batches with enforced left-padding for batched generation."""

    def __init__(
        self,
        processor: Any,
        encoding: str = "bspline_6int",
    ) -> None:
        if encoding not in VALID_ENCODINGS:
            raise ValueError(f"Unknown encoding {encoding!r}")
        self.processor = processor
        self.encoding = encoding

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        prompt_texts: list[str] = []
        batch_images: list[list[Image.Image]] = []
        for ex in batch:
            enc = ex.get("encoding", self.encoding)
            nav_cmd = ex.get("nav_cmd")
            prompt_msgs = build_chat_messages(
                vx_mps=ex["vx_mps"],
                vy_mps=ex["vy_mps"],
                yaw_rate_rps=ex["yaw_rate_rps"],
                encoding=enc,
                target_text=None,
                nav_cmd=nav_cmd,
            )
            prompt_texts.append(
                apply_chat_template_no_thinking(
                    self.processor, prompt_msgs, add_generation_prompt=True
                )
            )
            batch_images.append(ex["images"])

        tok = getattr(self.processor, "tokenizer", self.processor)
        prev_side = getattr(tok, "padding_side", None)
        if prev_side is not None and len(batch) > 1:
            tok.padding_side = "left"
        try:
            inputs = self.processor(
                text=prompt_texts,
                images=batch_images,
                padding=True,
                return_tensors="pt",
            )
        finally:
            if prev_side is not None and len(batch) > 1:
                tok.padding_side = prev_side

        return {
            "model_inputs": dict(inputs),
            "sample_ids": [ex["sample_id"] for ex in batch],
            "v0_egos": [ex["v0_ego"] for ex in batch],
            "gt_trajs_xy": [ex["gt_traj_xy"] for ex in batch],
            "target_texts": [ex["target_text"] for ex in batch],
        }
