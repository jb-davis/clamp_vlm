"""Unit tests for Phase 2 modules: metrics.py, dataset.py, models.py, SFT helpers, and Docker/bootstrap."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from clamp.bspline import ClampedBSpline, encode_bspline_text, encode_emma_dense
from clamp.dataset import (
    ClampEvalCollator,
    ClampSFTCollator,
    ClampTrajectoryDataset,
    IGNORE_INDEX,
    NAV_CMD_LEFT,
    NAV_CMD_RIGHT,
    NAV_CMD_STRAIGHT,
    align_prompt_and_full_text,
    apply_chat_template_no_thinking,
    build_chat_messages,
    compute_nav_command,
    compute_prompt_masked_labels,
    format_kinematics_prompt,
    resolve_posix_relpath,
)
from clamp.metrics import (
    GREEDY_DECODE_KWARGS,
    build_greedy_generation_kwargs,
    discrete_trajectory_curvature,
    evaluate_predictions,
    sanitize_greedy_generation_config,
)
from clamp.models import (
    MODEL_PRESETS,
    apply_training_mode,
    configure_processor,
    generate_trajectory_texts,
    resolve_model_spec,
    strip_alpamayo_expert_to_vlm_trunk,
)

_SFT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "03_train_sft.py"
_SFT_SPEC = importlib.util.spec_from_file_location("train_sft", _SFT_PATH)
assert _SFT_SPEC is not None and _SFT_SPEC.loader is not None
train_sft = importlib.util.module_from_spec(_SFT_SPEC)
_SFT_SPEC.loader.exec_module(train_sft)

_OVERFIT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "02_overfit_32.py"
_OVERFIT_SPEC = importlib.util.spec_from_file_location("overfit_32", _OVERFIT_PATH)
assert _OVERFIT_SPEC is not None and _OVERFIT_SPEC.loader is not None
overfit_32 = importlib.util.module_from_spec(_OVERFIT_SPEC)
_OVERFIT_SPEC.loader.exec_module(overfit_32)


# ---------------------------------------------------------------------------
# metrics.py tests
# ---------------------------------------------------------------------------

def test_metrics_bspline_and_emma_parse_ade_fde_curvature() -> None:
    spline = ClampedBSpline()
    t = spline.t_grid
    v0 = np.array([5.0, 0.0])
    # Smooth straight trajectory (zero curvature)
    gt_straight = np.column_stack([5.0 * t, np.zeros_like(t)])
    c_free_s, q_s, _ = spline.fit_and_quantize(gt_straight, v0_ego=v0)

    # Sharp tight circle R = 2.0 m => curvature = 0.50 1/m > 0.25 1/m violation!
    R = 2.0
    v_sharp = 2.0
    w = v_sharp / R
    gt_sharp = np.column_stack([R * np.sin(w * t), R * (1.0 - np.cos(w * t))])
    _, q_sharp, _ = spline.fit_and_quantize(gt_sharp, v0_ego=[v_sharp, 0.0])

    # Evaluate mix of 2 valid + 1 malformed prediction under bspline_6int
    summary, results = evaluate_predictions(
        pred_texts=[q_s.text, q_sharp.text, "not a valid spline"],
        gt_trajs_xy=[gt_straight, gt_sharp, gt_straight],
        v0_egos=[v0, [v_sharp, 0.0], v0],
        encoding="bspline_6int",
        max_curvature_inv_m=0.25,
    )
    assert summary["num_samples"] == 3
    assert summary["num_valid"] == 2
    assert summary["valid_parse_rate"] == pytest.approx(2.0 / 3.0)
    assert results[0].valid_parse and not results[0].curvature_violated
    assert results[1].valid_parse and results[1].curvature_violated
    assert not results[2].valid_parse
    assert summary["max_curvature_violation_rate"] == pytest.approx(0.5)
    assert results[0].ade_m is not None and results[0].ade_m < 0.05

    # EMMA dense curvature on smooth legal turn R=6.0 m (true kappa=0.1667 < 0.25)
    # MUST NOT inflate >2x from piecewise-linear interpolation kinks!
    R6 = 6.0
    v6 = 4.0
    gt_r6 = np.column_stack([R6 * np.sin((v6 / R6) * t), R6 * (1.0 - np.cos((v6 / R6) * t))])
    emma_r6 = encode_emma_dense(gt_r6, stride=4)
    summary_e, res_e = evaluate_predictions(
        pred_texts=[emma_r6],
        gt_trajs_xy=[gt_r6],
        v0_egos=[[v6, 0.0]],
        encoding="emma_dense",
        max_curvature_inv_m=0.25,
    )
    assert summary_e["valid_parse_rate"] == 1.0
    assert abs(res_e[0].max_curvature - (1.0 / R6)) < 0.02
    assert res_e[0].curvature_violated is False

    # discrete_trajectory_curvature finiteness & positivity guards
    with pytest.raises(ValueError):
        discrete_trajectory_curvature(gt_r6, dt=float("nan"))
    with pytest.raises(ValueError):
        discrete_trajectory_curvature(gt_r6, dt=0.1, speed_eps=0.0)
    gt_nan = gt_r6.copy()
    gt_nan[3, 0] = np.nan
    with pytest.raises(ValueError):
        discrete_trajectory_curvature(gt_nan, dt=0.1)


    # evaluate_single_prediction must raise config errors rather than returning valid_parse=False
    with pytest.raises(ValueError, match="Unknown encoding"):
        evaluate_predictions(["200 500 | 200 500 | 200 500"], [gt_r6], [[4.0, 0.0]], encoding="typo")
    with pytest.raises(ValueError, match="speed_eps"):
        evaluate_predictions(
            [emma_r6], [gt_r6], [[4.0, 0.0]], encoding="emma_dense"
        )
        from clamp.metrics import evaluate_single_prediction
        evaluate_single_prediction(emma_r6, gt_r6, [4.0, 0.0], encoding="emma_dense", speed_eps=0.0)


def test_greedy_decode_kwargs_and_generation_config_validation() -> None:
    assert GREEDY_DECODE_KWARGS == {"do_sample": False}

    # Never inject presence_penalty when generation_config is None or lacks presence_penalty;
    # never pass temperature=0.0 alongside do_sample=False
    kw_none = build_greedy_generation_kwargs(max_new_tokens=48, generation_config=None)
    assert kw_none == {"do_sample": False, "max_new_tokens": 48}

    cfg_with_pp = SimpleNamespace(presence_penalty=0.5)
    kw_pp = build_greedy_generation_kwargs(max_new_tokens=48, generation_config=cfg_with_pp)
    assert kw_pp == {"do_sample": False, "max_new_tokens": 48, "presence_penalty": 0.0}

    # Verify sanitize_greedy_generation_config neutralizes sampling params AND repetition_penalty
    cfg_dirty = SimpleNamespace(
        do_sample=True,
        temperature=0.7,
        top_p=0.95,
        top_k=20,
        min_p=0.05,
        presence_penalty=1.0,
        repetition_penalty=1.05,
    )
    sanitize_greedy_generation_config(cfg_dirty)
    assert cfg_dirty.do_sample is False
    assert cfg_dirty.temperature is None
    assert cfg_dirty.top_p is None
    assert cfg_dirty.top_k is None
    assert cfg_dirty.min_p is None
    assert cfg_dirty.presence_penalty == 0.0
    assert cfg_dirty.repetition_penalty == 1.0

    # Verify real transformers.GenerationConfig passes validate(strict=True) when installed
    try:
        from transformers import GenerationConfig

        real_cfg = GenerationConfig(
            do_sample=True, temperature=0.7, top_p=0.95, top_k=20, repetition_penalty=1.05
        )
        sanitize_greedy_generation_config(real_cfg)
        real_cfg.validate(strict=True)
        assert real_cfg.repetition_penalty == 1.0
        GenerationConfig(**GREEDY_DECODE_KWARGS).validate(strict=True)
    except ImportError:
        pass

    # Max token budget must comfortably exceed worst-case char-level 27-char + EOS Qwen tokenization
    assert train_sft.max_tokens_for_encoding("bspline_6int") == 48
    assert overfit_32.max_tokens_for_encoding("bspline_6int") == 48
    assert train_sft.max_tokens_for_encoding("emma_dense") == 256
    # Full SFT with fp16 loads fp32 master weights for GradScaler compatibility
    assert train_sft.resolve_load_dtype("fp16", "full") == "float32"
    assert overfit_32.resolve_load_dtype("float16", "full") == "float32"
    assert train_sft.resolve_load_dtype("fp16", "lora") == "fp16"


# ---------------------------------------------------------------------------
# dataset.py tests
# ---------------------------------------------------------------------------

def _make_mini_packed_dataset(tmp_path: Path) -> Path:
    data_root = tmp_path / "packed"
    (data_root / "frames" / "seq_1").mkdir(parents=True)
    for idx in (0, 5, 10, 15):
        Image.new("RGB", (672, 364), color=(idx * 10, 100, 150)).save(
            data_root / "frames" / "seq_1" / f"{idx:06d}.jpg", format="JPEG"
        )

    spline = ClampedBSpline()
    gt_fwd = np.column_stack([4.0 * spline.t_grid, np.zeros_like(spline.t_grid)])
    gt_rev = np.column_stack([-1.5 * spline.t_grid, np.zeros_like(spline.t_grid)])

    rows = [
        {
            "sample_id": "seq_1_000005",
            "seq_id": "seq_1",
            "split": "train",
            "frame_idx": 5,
            "prev_frame_idx": 0,
            "img_prev": "frames/seq_1/000000.jpg",
            "img_curr": "frames/seq_1/000005.jpg",
            "vx_mps": 12.5,
            "vy_mps": -0.15,
            "yaw_rate_rps": -0.12,
            "v0_ego": [12.5, -0.15],
            "speed_mps": 12.5009,
            "is_reversing": False,
            "bspline_text": encode_bspline_text(spline.fit_free_control_points(gt_fwd, [4.0, 0.0])),
            "emma_dense_text": encode_emma_dense(gt_fwd, stride=4),
            "gt_traj_xy": np.round(gt_fwd, 4).tolist(),
        },
        {
            "sample_id": "seq_1_000010",
            "seq_id": "seq_1",
            "split": "train",
            "frame_idx": 10,
            "prev_frame_idx": 5,
            "img_prev": "frames/seq_1/000005.jpg",
            "img_curr": "frames/seq_1/000010.jpg",
            "vx_mps": -1.5,
            "vy_mps": 0.02,
            "yaw_rate_rps": 0.05,
            "v0_ego": [-1.5, 0.02],
            "speed_mps": 1.5001,
            "is_reversing": True,
            "bspline_text": encode_bspline_text(spline.fit_free_control_points(gt_rev, [-1.5, 0.0])),
            "emma_dense_text": encode_emma_dense(gt_rev, stride=4),
            "gt_traj_xy": np.round(gt_rev, 4).tolist(),
        },
    ]
    (data_root / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    splits = {
        "train_seqs": ["seq_1"],
        "val_seqs": [],
        "train_subsets": {"50": ["seq_1_000005"], "full": ["seq_1_000005"]},
        "val_sample_ids": [],
    }
    (data_root / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return data_root


def test_dataset_signed_kinematics_reversing_filter_and_posix_safety(tmp_path: Path) -> None:
    prompt_fwd = format_kinematics_prompt(6.4, -0.1, -0.12)
    assert "vx: +6.40 m/s" in prompt_fwd
    assert "vy: -0.10 m/s" in prompt_fwd
    assert "yaw_rate: -0.12 rad/s" in prompt_fwd

    prompt_rev = format_kinematics_prompt(-1.5, 0.05, 0.2)
    assert "vx: -1.50 m/s" in prompt_rev

    # Unsafe POSIX paths rejected
    with pytest.raises(ValueError):
        resolve_posix_relpath(tmp_path, "../escape.jpg")
    with pytest.raises(ValueError):
        resolve_posix_relpath(tmp_path, "/etc/passwd")

    data_root = _make_mini_packed_dataset(tmp_path)

    # Default exclude_reversing=True skips seq_1_000010
    ds_fwd = ClampTrajectoryDataset(data_root=data_root, split="train", encoding="bspline_6int")
    assert len(ds_fwd) == 1
    ex = ds_fwd[0]
    assert ex["sample_id"] == "seq_1_000005"
    assert len(ex["images"]) == 2
    assert ex["images"][0].size == (672, 364)
    assert ex["vx_mps"] == 12.5 and ex["yaw_rate_rps"] == -0.12

    # exclude_reversing=False with subset="full" MUST include reversing clips too!
    ds_all_full = ClampTrajectoryDataset(
        data_root=data_root,
        split="train",
        subset="full",
        exclude_reversing=False,
        encoding="emma_dense",
    )
    assert len(ds_all_full) == 2
    assert ds_all_full[1]["is_reversing"] is True

    # Finite forward-only subset ("50") with exclude_reversing=False raises explicitly instead of silently dropping
    with pytest.raises(ValueError, match="forward-only"):
        ClampTrajectoryDataset(
            data_root=data_root, split="train", subset="50", exclude_reversing=False
        )


def test_nav_mode_command_computation_and_prompt_toggle(tmp_path: Path) -> None:
    # Endpoint heading atan2(y_end, x_end) gated by x_end > 3.0 m and ±15 deg
    assert compute_nav_command(np.array([[10.0, 2.0], [22.2, 11.2]])) == NAV_CMD_LEFT     # +26.8 deg
    assert compute_nav_command(np.array([[10.0, -2.0], [22.2, -11.2]])) == NAV_CMD_RIGHT  # -26.8 deg
    assert compute_nav_command(np.array([[10.0, 0.5], [25.0, 2.0]])) == NAV_CMD_STRAIGHT  # +4.6 deg
    # Tight threshold check right inside and right outside ±15 deg
    x_b = 10.0
    assert compute_nav_command(np.array([[x_b, x_b * np.tan(np.deg2rad(14.99))]])) == NAV_CMD_STRAIGHT
    assert compute_nav_command(np.array([[x_b, -x_b * np.tan(np.deg2rad(14.99))]])) == NAV_CMD_STRAIGHT
    assert compute_nav_command(np.array([[x_b, x_b * np.tan(np.deg2rad(15.01))]])) == NAV_CMD_LEFT
    assert compute_nav_command(np.array([[x_b, -x_b * np.tan(np.deg2rad(15.01))]])) == NAV_CMD_RIGHT
    # Near-stationary stop (x_end <= 3.0 m) and reversing default to follow trail regardless of angle
    assert compute_nav_command(np.array([[2.5, 4.0]])) == NAV_CMD_STRAIGHT
    assert compute_nav_command(np.array([[-5.0, 3.0]])) == NAV_CMD_STRAIGHT
    # Non-finite endpoint raises ValueError
    with pytest.raises(ValueError):
        compute_nav_command(np.array([[np.nan, 0.0]]))

    # Prompt formatting & dataset nav_mode toggle
    p_none = format_kinematics_prompt(4.8, 0.13, 0.18, nav_cmd=None)
    p_cmd = format_kinematics_prompt(4.8, 0.13, 0.18, nav_cmd=NAV_CMD_LEFT)
    assert "nav:" not in p_none
    assert "nav: bear left." in p_cmd

    data_root = _make_mini_packed_dataset(tmp_path)
    ds_none = ClampTrajectoryDataset(data_root=data_root, split="train", nav_mode="none")
    ds_cmd = ClampTrajectoryDataset(data_root=data_root, split="train", nav_mode="cmd")
    assert ds_none[0]["nav_cmd"] is None
    assert ds_cmd[0]["nav_cmd"] == NAV_CMD_STRAIGHT  # straight fixture
    with pytest.raises(ValueError):
        ClampTrajectoryDataset(data_root=data_root, split="train", nav_mode="invalid")

    # CLI flags accept --nav-mode none | cmd
    assert train_sft.build_arg_parser().parse_args(["--nav-mode", "cmd"]).nav_mode == "cmd"
    assert overfit_32.build_arg_parser().parse_args(["--nav-mode", "cmd"]).nav_mode == "cmd"


def test_chat_template_disables_thinking_and_prompt_masking_exact(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    seen_enable_thinking: list[bool | None] = []

    class FakeProcessor:
        def __init__(self, padding_side: str = "right") -> None:
            self.padding_side = padding_side
            self.pad_id = 0
            self.eos_id = 2

        def apply_chat_template(
            self,
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=None,
        ):
            seen_enable_thinking.append(enable_thinking)
            parts = []
            for m in messages:
                role = m["role"]
                txt = " ".join(c.get("text", "<IMG>") for c in m["content"])
                parts.append(f"<{role}>{txt}</{role}>")
            if add_generation_prompt:
                parts.append("<assistant>")
            return "".join(parts)

        def __call__(self, text, images, padding=True, return_tensors="pt", **kwargs):
            # Simple whitespace/char-chunk integer tokenizer with EOS on full sequences
            seqs = []
            for t_str, imgs in zip(text, images):
                assert len(imgs) == 2
                toks = [10 + (ord(ch) % 90) for ch in t_str]
                if t_str.endswith("</assistant>"):
                    toks.append(self.eos_id)
                seqs.append(toks)
            max_len = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), max_len), self.pad_id, dtype=torch.long)
            mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
            for i, s in enumerate(seqs):
                if self.padding_side == "right":
                    ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                    mask[i, : len(s)] = 1
                else:
                    ids[i, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
                    mask[i, max_len - len(s) :] = 1
            return {
                "input_ids": ids,
                "attention_mask": mask,
                "pixel_values": torch.zeros((len(seqs) * 2, 4)),
            }

    data_root = _make_mini_packed_dataset(tmp_path)
    ds = ClampTrajectoryDataset(data_root=data_root, split="train", exclude_reversing=False)
    batch_items = [ds[0], ds[1]]

    for pad_side in ("right", "left"):
        proc = FakeProcessor(padding_side=pad_side)
        collator = ClampSFTCollator(processor=proc, encoding="bspline_6int")
        out = collator(batch_items)

        # Verify enable_thinking=False was explicitly passed on every chat template call
        assert all(flag is False for flag in seen_enable_thinking)

        labels = out["labels"]
        ids = out["input_ids"]
        mask = out["attention_mask"]

        # Every padding position must be IGNORE_INDEX, AND real padding tokens must exist!
        assert int((mask == 0).sum().item()) > 0
        assert torch.all(labels[mask == 0] == IGNORE_INDEX)

        # Every sample must have BOTH masked prompt tokens AND unmasked target+EOS tokens
        for i, ex in enumerate(batch_items):
            unmasked = labels[i][labels[i] != IGNORE_INDEX]
            expected_suffix = ex["target_text"] + "</assistant>"
            assert len(unmasked) == len(expected_suffix) + 1
            assert int(unmasked[-1].item()) == proc.eos_id

        # Eval collator enforces left-padding (leading 0 on shorter sample, trailing 1 on all)
        eval_col = ClampEvalCollator(processor=proc, encoding="bspline_6int")
        eval_out = eval_col(batch_items)
        eval_mask = eval_out["model_inputs"]["attention_mask"]
        assert int((eval_mask == 0).sum().item()) > 0
        assert int(eval_mask[1, 0].item()) == 0
        assert torch.all(eval_mask[:, -1] == 1)
        assert eval_out["sample_ids"] == ["seq_1_000005", "seq_1_000010"]
        assert proc.padding_side == pad_side

    # Qwen3.5 <think> template alignment: prompt has <think>\n\n</think>\n\n while full omits it
    p_aligned, f_aligned = align_prompt_and_full_text(
        prompt_text="<|im_start|>assistant\n<think>\n\n</think>\n\n",
        full_text="<|im_start|>assistant\n250 500 | 300 500 | 350 500<|im_end|>\n",
        target_text="250 500 | 300 500 | 350 500",
    )
    assert f_aligned.startswith(p_aligned)
    assert f_aligned.endswith("250 500 | 300 500 | 350 500<|im_end|>\n")

    # Prefix divergence in compute_prompt_masked_labels must raise ValueError, never unmask prompt
    with pytest.raises(ValueError, match="prefix mismatch"):
        compute_prompt_masked_labels(
            full_input_ids=torch.tensor([[10, 20, 30, 40, 50]]),
            full_attention_mask=torch.tensor([[1, 1, 1, 1, 1]]),
            prompt_input_ids=torch.tensor([[99, 98, 97]]),
            prompt_attention_mask=torch.tensor([[1, 1, 1]]),
        )

    # Fast 1x-image preprocessing path when processor exposes `.tokenizer`
    img_calls = 0

    class FastFakeTokenizer:
        eos_token_id = 2

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (ord(ch) % 90) for ch in s]

    class FastFakeProcessor(FakeProcessor):
        def __init__(self) -> None:
            super().__init__(padding_side="right")
            self.tokenizer = FastFakeTokenizer()

        def __call__(self, text, images, **kwargs):
            nonlocal img_calls
            img_calls += 1
            return super().__call__(text=text, images=images, **kwargs)

    fast_proc = FastFakeProcessor()
    fast_col = ClampSFTCollator(processor=fast_proc, encoding="bspline_6int")
    fast_out = fast_col(batch_items)
    assert img_calls == 1, "ClampSFTCollator must preprocess images only ONCE per batch"
    fallback_col = ClampSFTCollator(processor=FakeProcessor(padding_side="right"), encoding="bspline_6int")
    fallback_out = fallback_col(batch_items)
    assert torch.equal(fast_out["labels"], fallback_out["labels"])

    # max_length overflow raises ValueError rather than truncating multimodal tokens
    short_col = ClampSFTCollator(processor=fast_proc, encoding="bspline_6int", max_length=10)
    with pytest.raises(ValueError, match="exceeds max_length"):
        short_col(batch_items)


# ---------------------------------------------------------------------------
# models.py + 03_train_sft.py + Docker/bootstrap hygiene tests
# ---------------------------------------------------------------------------

def test_model_presets_and_alpamayo_expert_stripping() -> None:
    assert set(MODEL_PRESETS.keys()) == {
        "qwen3.5-2b",
        "qwen3-vl-2b",
        "cosmos-reason2-2b",
        "alpamayo2-edge",
    }
    assert resolve_model_spec("Qwen/Qwen3.5-2B").family == "qwen3_5"
    assert resolve_model_spec("Qwen/Qwen3-VL-2B-Instruct").family == "qwen3_vl"
    assert resolve_model_spec("nvidia/Cosmos-Reason2-2B").family == "cosmos_reason2"
    alp = resolve_model_spec("nvidia/Alpamayo2-Edge")
    assert alp.family == "alpamayo2_edge"
    assert alp.strip_expert is True
    assert alp.trust_remote_code is True

    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class FakeAlpamayo2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vlm = nn.Sequential(nn.Linear(8, 8))
            self.expert = nn.Sequential(nn.Linear(8, 16))
            self.action_in_proj = nn.Linear(4, 8)
            self.action_out_proj = nn.Linear(8, 4)

    fake = FakeAlpamayo2()
    trunk = strip_alpamayo_expert_to_vlm_trunk(fake)
    assert trunk is fake.vlm
    assert not hasattr(fake, "expert")
    assert not hasattr(fake, "action_in_proj")
    assert not hasattr(fake, "action_out_proj")
    assert not any("expert" in name for name, _ in trunk.named_parameters())

    # Compound nested expert module inside vlm must trigger hard invariant error
    class LeakyAlpamayo2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vlm = nn.Module()
            self.vlm.traj_expert = nn.Linear(4, 4)

    with pytest.raises(RuntimeError, match="expert parameters still present"):
        strip_alpamayo_expert_to_vlm_trunk(LeakyAlpamayo2())

    # Composite Qwen3VLConfig use_cache + non-reentrant gradient_checkpointing + multi-EOS preservation
    gc_calls: list[dict] = []
    gen_seen_kwargs: list[dict] = []

    class FakeCompositeVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4)
            self.config = SimpleNamespace(text_config=SimpleNamespace(use_cache=True))
            self.generation_config = SimpleNamespace(eos_token_id=[151645, 151643])

        def gradient_checkpointing_enable(self, **kwargs):
            gc_calls.append(kwargs)

        def generate(self, **kwargs):
            gen_seen_kwargs.append(kwargs)
            return torch.cat([kwargs["input_ids"], torch.tensor([[50, 51]])], dim=1)

    comp = FakeCompositeVLM()
    apply_training_mode(comp, train_mode="full", gradient_checkpointing=True)
    assert comp.config.text_config.use_cache is False
    assert gc_calls == [{"gradient_checkpointing_kwargs": {"use_reentrant": False}}]

    fake_tok = SimpleNamespace(
        eos_token_id=151643,
        pad_token_id=0,
        batch_decode=lambda ids, skip_special_tokens=True: ["250 500 | 300 500 | 350 500"],
    )
    preds = generate_trajectory_texts(
        comp,
        SimpleNamespace(tokenizer=fake_tok),
        {"input_ids": torch.tensor([[1, 2, 3]])},
        max_new_tokens=48,
    )
    assert preds == ["250 500 | 300 500 | 350 500"]
    assert "eos_token_id" not in gen_seen_kwargs[0]  # preserved multi-EOS from generation_config
    assert comp.config.text_config.use_cache is False  # restored after eval

    # configure_processor updates image_processor.size["longest_edge"] even when min_pixels is None
    mock_proc = SimpleNamespace(
        tokenizer=SimpleNamespace(pad_token=None, eos_token="<eos>", padding_side="left"),
        image_processor=SimpleNamespace(
            min_pixels=100, max_pixels=1000, size={"shortest_edge": 100, "longest_edge": 1000}
        ),
    )
    configure_processor(mock_proc, min_pixels=None, max_pixels=500)
    assert mock_proc.image_processor.size["longest_edge"] == 500
    assert mock_proc.tokenizer.pad_token == "<eos>"


def test_find_latest_checkpoint_training_args_and_cloud_packaging_hygiene(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_x"
    run_dir.mkdir()
    assert train_sft.find_latest_checkpoint(run_dir) is None

    # Incomplete / empty-JSON checkpoints must be ignored
    (run_dir / "checkpoint-400").mkdir()
    (run_dir / "checkpoint-300").mkdir()
    (run_dir / "checkpoint-300" / "trainer_state.json").write_text("", encoding="utf-8")
    (run_dir / "checkpoint-100").mkdir()
    (run_dir / "checkpoint-100" / "trainer_state.json").write_text("{}", encoding="utf-8")
    (run_dir / "checkpoint-200").mkdir()
    (run_dir / "checkpoint-200" / "trainer_state.json").write_text("{}", encoding="utf-8")

    latest = train_sft.find_latest_checkpoint(run_dir)
    assert latest == run_dir / "checkpoint-200"

    # Transformers v5-style TrainingArguments (no warmup_ratio, float warmup_steps)
    @dataclasses.dataclass
    class FakeV5TrainingArgs:
        output_dir: str = ""
        num_train_epochs: float = 1.0
        per_device_train_batch_size: int = 1
        gradient_accumulation_steps: int = 1
        learning_rate: float = 1e-4
        weight_decay: float = 0.01
        warmup_steps: float = 0.0
        lr_scheduler_type: str = "cosine"
        logging_steps: int = 10
        save_strategy: str = "steps"
        save_steps: int = 200
        save_total_limit: int = 3
        bf16: bool = False
        fp16: bool = False
        gradient_checkpointing: bool = True
        gradient_checkpointing_kwargs: dict | None = None
        dataloader_num_workers: int = 4
        remove_unused_columns: bool = False
        report_to: str = "none"
        seed: int = 42

    cli_args = train_sft.build_arg_parser().parse_args([])
    v5_kwargs = train_sft.build_training_arguments_kwargs(
        FakeV5TrainingArgs, cli_args, run_dir, lr=1e-4, use_bf16=True, use_fp16=False
    )
    assert "warmup_ratio" not in v5_kwargs
    assert v5_kwargs["warmup_steps"] == cli_args.warmup_ratio
    assert v5_kwargs["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    FakeV5TrainingArgs(**v5_kwargs)

    # Dockerfile + pyproject.toml + cloud_bootstrap.sh checks
    repo_root = Path(__file__).resolve().parents[1]
    pyproject = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert "pytorch-cu128" in pyproject and "explicit = true" in pyproject

    dockerfile = (repo_root / "Dockerfile").read_text(encoding="utf-8")
    assert "cuda:12.8" in dockerfile
    assert "/opt/clamp-vlm" in dockerfile
    assert "CLAMP_DATA_ROOT=/workspace/data" in dockerfile
    assert "HF_HOME=/workspace/hf_cache" in dockerfile
    assert "CLAMP_RUNS_DIR=/workspace/runs" in dockerfile
    assert "TOKENIZERS_PARALLELISM=false" in dockerfile
    assert 'ENTRYPOINT ["/bin/bash"]' not in dockerfile
    assert 'CMD ["/bin/bash"]' in dockerfile
    assert "torch.version.cuda" in dockerfile

    bootstrap_bytes = (repo_root / "scripts" / "cloud_bootstrap.sh").read_bytes()
    assert b"\r\n" not in bootstrap_bytes, "cloud_bootstrap.sh must use LF line endings for Linux"
    bootstrap_text = bootstrap_bytes.decode("utf-8")
    assert "splits.json" in bootstrap_text and "manifest.jsonl" in bootstrap_text
