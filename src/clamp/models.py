"""Model and processor loaders for 2B-class VLMs in clamp-vlm.

Supported model families:
    - Qwen/Qwen3.5-2B                (qwen3_5)
    - Qwen/Qwen3-VL-2B-Instruct      (qwen3_vl)
    - nvidia/Cosmos-Reason2-2B       (cosmos_reason2; Qwen3-VL architecture)
    - nvidia/Alpamayo2-Edge          (alpamayo2_edge; text-only `vlm.` trunk with
                                      `expert.` diffusion head removed)

Supports both LoRA (`--train-mode lora`) and full SFT (`--train-mode full`),
with `enable_thinking=False` enforced at chat-template time and greedy decoding
(`do_sample=False, temperature=0.0, presence_penalty=0.0`) at evaluation time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

from clamp.metrics import build_greedy_generation_kwargs, sanitize_greedy_generation_config

logger = logging.getLogger(__name__)

DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# Submodule attribute names belonging to Alpamayo2's diffusion action expert
_ALPAMAYO_EXPERT_ATTRS: tuple[str, ...] = (
    "expert",
    "action_expert",
    "diffusion",
    "diffusion_head",
    "action_in_proj",
    "action_out_proj",
    "action_space",
    "expert_non_causal_attention",
)


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    family: str
    trust_remote_code: bool
    strip_expert: bool = False


MODEL_PRESETS: dict[str, ModelSpec] = {
    "qwen3.5-2b": ModelSpec(
        repo_id="Qwen/Qwen3.5-2B",
        family="qwen3_5",
        trust_remote_code=False,
    ),
    "qwen3-vl-2b": ModelSpec(
        repo_id="Qwen/Qwen3-VL-2B-Instruct",
        family="qwen3_vl",
        trust_remote_code=False,
    ),
    "cosmos-reason2-2b": ModelSpec(
        repo_id="nvidia/Cosmos-Reason2-2B",
        family="cosmos_reason2",
        trust_remote_code=False,
    ),
    "alpamayo2-edge": ModelSpec(
        repo_id="nvidia/Alpamayo2-Edge",
        family="alpamayo2_edge",
        trust_remote_code=True,
        strip_expert=True,
    ),
}


def resolve_model_spec(model_name_or_path: str) -> ModelSpec:
    """Resolve an alias, HF repo ID, or local checkpoint path into a ModelSpec."""
    key = model_name_or_path.strip().lower()
    if key in MODEL_PRESETS:
        return MODEL_PRESETS[key]
    for spec in MODEL_PRESETS.values():
        if key == spec.repo_id.lower():
            return spec

    # Infer family from repo/path name for local checkpoints or fine-tuned dirs
    if "alpamayo" in key:
        return ModelSpec(
            repo_id=model_name_or_path,
            family="alpamayo2_edge",
            trust_remote_code=True,
            strip_expert=True,
        )
    if "cosmos" in key:
        return ModelSpec(
            repo_id=model_name_or_path,
            family="cosmos_reason2",
            trust_remote_code=False,
        )
    if "qwen3.5" in key or "qwen3_5" in key:
        return ModelSpec(
            repo_id=model_name_or_path,
            family="qwen3_5",
            trust_remote_code=False,
        )
    return ModelSpec(
        repo_id=model_name_or_path,
        family="qwen3_vl",
        trust_remote_code=False,
    )


def strip_alpamayo_expert_to_vlm_trunk(model: Any) -> Any:
    """Delete Alpamayo2's `expert.` diffusion head and return ONLY the text `vlm.` trunk.

    Handles both wrapper architectures (`model.vlm` + `model.expert`) and flat architectures
    with an attached `expert` submodule. Verifies zero `expert` parameters remain.
    """
    import torch.nn as nn

    removed: list[str] = []
    for attr in _ALPAMAYO_EXPERT_ATTRS:
        if hasattr(model, attr):
            try:
                delattr(model, attr)
                removed.append(attr)
            except AttributeError:
                setattr(model, attr, None)
                removed.append(attr)

    # Extract the inner VLM language-vision trunk when present
    if hasattr(model, "vlm") and isinstance(getattr(model, "vlm"), nn.Module):
        trunk = getattr(model, "vlm")
        for attr in _ALPAMAYO_EXPERT_ATTRS:
            if hasattr(trunk, attr):
                try:
                    delattr(trunk, attr)
                except AttributeError:
                    setattr(trunk, attr, None)
                removed.append(f"vlm.{attr}")
    else:
        trunk = model

    # Hard invariant: no expert/diffusion/action_proj parameters may survive into SFT
    forbidden_tokens = ("expert", "diffusion", "action_in_proj", "action_out_proj")
    stray_expert = [
        name
        for name, _ in trunk.named_parameters()
        if any(tok in part for part in name.lower().split(".") for tok in forbidden_tokens)
    ]
    if stray_expert:
        raise RuntimeError(
            f"Alpamayo2 expert parameters still present after stripping: {stray_expert[:5]}"
        )

    logger.info(
        "Stripped Alpamayo2 expert modules (%s); active VLM trunk=%s",
        removed,
        type(trunk).__name__,
    )
    return trunk


def configure_processor(processor: Any, min_pixels: int | None = None, max_pixels: int | None = None) -> Any:
    """Configure tokenizer padding and optional vision pixel bounds on a HF processor."""
    tok = getattr(processor, "tokenizer", processor)
    if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token
    if hasattr(tok, "padding_side"):
        tok.padding_side = "right"

    img_proc = getattr(processor, "image_processor", None)
    if img_proc is not None:
        if min_pixels is not None and hasattr(img_proc, "min_pixels"):
            img_proc.min_pixels = min_pixels
        if max_pixels is not None and hasattr(img_proc, "max_pixels"):
            img_proc.max_pixels = max_pixels
        size_dict = getattr(img_proc, "size", None)
        if isinstance(size_dict, dict):
            if min_pixels is not None and "shortest_edge" in size_dict:
                size_dict["shortest_edge"] = min_pixels
            if max_pixels is not None and "longest_edge" in size_dict:
                size_dict["longest_edge"] = max_pixels
    return processor


def _set_model_use_cache(model: Any, enabled: bool) -> tuple[bool | None, bool | None]:
    """Set `use_cache` on both top-level config and composite `text_config`, returning prior values."""
    cfg = getattr(model, "config", None)
    prev_top: bool | None = None
    prev_text: bool | None = None
    if cfg is not None:
        if hasattr(cfg, "use_cache"):
            prev_top = cfg.use_cache
            cfg.use_cache = enabled
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None and hasattr(text_cfg, "use_cache"):
            prev_text = text_cfg.use_cache
            text_cfg.use_cache = enabled
    return prev_top, prev_text


def _restore_model_use_cache(model: Any, prev_top: bool | None, prev_text: bool | None) -> None:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        if prev_top is not None and hasattr(cfg, "use_cache"):
            cfg.use_cache = prev_top
        text_cfg = getattr(cfg, "text_config", None)
        if prev_text is not None and text_cfg is not None and hasattr(text_cfg, "use_cache"):
            text_cfg.use_cache = prev_text


def apply_training_mode(
    model: Any,
    train_mode: str = "lora",
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_target_modules: Sequence[str] | None = None,
    gradient_checkpointing: bool = True,
) -> Any:
    """Configure either LoRA adapters or full SFT on the loaded VLM trunk."""
    if train_mode not in ("lora", "full"):
        raise ValueError(f"train_mode must be 'lora' or 'full', got {train_mode!r}")

    _set_model_use_cache(model, False)

    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()

    if train_mode == "full":
        for p in model.parameters():
            p.requires_grad = True
        return model

    # LoRA mode
    from peft import LoraConfig, TaskType, get_peft_model

    targets = list(lora_target_modules or DEFAULT_LORA_TARGET_MODULES)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        target_modules=targets,
        bias="none",
    )
    if gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    peft_model = get_peft_model(model, lora_cfg)
    return peft_model


def count_parameters(model: Any) -> dict[str, int | float]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_pct": round(pct, 4),
    }


def load_vlm_and_processor(
    model_name_or_path: str,
    train_mode: str | None = "lora",
    dtype: str = "bfloat16",
    attn_implementation: str = "sdpa",
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_target_modules: Sequence[str] | None = None,
    gradient_checkpointing: bool = True,
    device_map: str | dict[str, Any] | None = None,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> tuple[Any, Any, ModelSpec]:
    """Load VLM trunk and processor for any of the 4 supported 2B-class model families.

    Pass `train_mode=None` to load for evaluation/inference without attaching fresh LoRA weights.
    """
    import torch
    from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor

    spec = resolve_model_spec(model_name_or_path)
    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(dtype.lower())
    if torch_dtype is None:
        raise ValueError(f"Unsupported dtype {dtype!r}")

    processor = AutoProcessor.from_pretrained(
        spec.repo_id,
        trust_remote_code=spec.trust_remote_code,
    )
    processor = configure_processor(processor, min_pixels=min_pixels, max_pixels=max_pixels)

    load_kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "trust_remote_code": spec.trust_remote_code,
    }
    if attn_implementation:
        load_kwargs["attn_implementation"] = attn_implementation
    if device_map is not None:
        load_kwargs["device_map"] = device_map

    if spec.strip_expert:
        # Alpamayo2-Edge custom model class may register under AutoModel or AutoModelForImageTextToText
        try:
            raw_model = AutoModelForImageTextToText.from_pretrained(spec.repo_id, **load_kwargs)
        except (ValueError, KeyError, TypeError) as exc:
            logger.info(
                "AutoModelForImageTextToText fallback to AutoModel for %s: %s", spec.repo_id, exc
            )
            raw_model = AutoModel.from_pretrained(spec.repo_id, **load_kwargs)
        model = strip_alpamayo_expert_to_vlm_trunk(raw_model)
    else:
        model = AutoModelForImageTextToText.from_pretrained(spec.repo_id, **load_kwargs)

    # Sanitize generation_config for strict greedy decoding (passes save_pretrained validate(strict=True))
    sanitize_greedy_generation_config(getattr(model, "generation_config", None))

    if train_mode is not None:
        model = apply_training_mode(
            model,
            train_mode=train_mode,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_target_modules=lora_target_modules,
            gradient_checkpointing=gradient_checkpointing,
        )

    return model, processor, spec


def generate_trajectory_texts(
    model: Any,
    processor: Any,
    model_inputs: dict[str, Any],
    max_new_tokens: int = 48,
) -> list[str]:
    """Run deterministic greedy decoding (`do_sample=False`, no sampling/presence penalty)."""
    import torch

    tok = getattr(processor, "tokenizer", processor)
    device = next(model.parameters()).device
    inputs_dev = {
        k: v.to(device) if hasattr(v, "to") else v for k, v in model_inputs.items()
    }
    input_len = int(inputs_dev["input_ids"].shape[1])

    gen_cfg = getattr(model, "generation_config", None)
    gen_kwargs = build_greedy_generation_kwargs(
        max_new_tokens=max_new_tokens,
        generation_config=gen_cfg,
    )
    gen_kwargs["use_cache"] = True

    # Preserve multi-EOS lists (e.g. Qwen3-VL [151645, 151643]); only fill if unset on gen_cfg
    pad_id = getattr(tok, "pad_token_id", None)
    eos_id = getattr(tok, "eos_token_id", None)
    if getattr(gen_cfg, "pad_token_id", None) is None and pad_id is not None:
        gen_kwargs["pad_token_id"] = pad_id
    if getattr(gen_cfg, "eos_token_id", None) is None and eos_id is not None:
        gen_kwargs["eos_token_id"] = eos_id

    was_training = model.training
    prev_top, prev_text = _set_model_use_cache(model, True)
    model.eval()
    try:
        with torch.inference_mode():
            output_ids = model.generate(**inputs_dev, **gen_kwargs)
    finally:
        _restore_model_use_cache(model, prev_top, prev_text)
        if was_training:
            model.train()

    new_tokens = output_ids[:, input_len:]
    decoded = tok.batch_decode(new_tokens, skip_special_tokens=True)
    return [text.strip() for text in decoded]
