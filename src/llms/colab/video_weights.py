"""Weight conversion helpers for MiniMax-H3 / Singularity V3 single-file checkpoints.

Converts ComfyUI / native MiniMax-H3 transformer checkpoints (e.g.
``Minimax-h3_Singularity_ref2va_v3_bf16.safetensors``) into Diffusers
``MiniMaxH3Transformer3DModel`` key names and tensor layouts.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any


DROPPED_KEYS = frozenset({"rope.inv_freq"})
COMFY_PREFIX = "model.diffusion_model."


def strip_checkpoint_prefix(key: str) -> str:
    """Strip ComfyUI ``model.diffusion_model.`` prefix if present."""
    if key.startswith(COMFY_PREFIX):
        return key[len(COMFY_PREFIX):]
    return key


def reorder_interleaved_qkv(weight, num_attention_heads: int, attention_head_dim: int):
    """Reorder raw per-head interleaved QKV rows into contiguous [q_all; k_all; v_all]."""
    import torch

    expected_rows = num_attention_heads * 3 * attention_head_dim
    if weight.shape[0] != expected_rows:
        raise ValueError(
            f"fused qkv weight has {weight.shape[0]} rows, expected "
            f"{expected_rows} = {num_attention_heads} * 3 * {attention_head_dim}"
        )
    grouped = weight.reshape(num_attention_heads, 3 * attention_head_dim, *weight.shape[1:])
    query, key, value = grouped.split(attention_head_dim, dim=1)
    return torch.cat(
        [
            t.reshape(num_attention_heads * attention_head_dim, *weight.shape[1:])
            for t in (query, key, value)
        ],
        dim=0,
    )


def split_fused_qkv(weight, num_attention_heads: int, attention_head_dim: int, *, interleaved: bool = False):
    """Split fused QKV weight into contiguous ``(to_q, to_k, to_v)`` tensors."""
    if interleaved:
        weight = reorder_interleaved_qkv(weight, num_attention_heads, attention_head_dim)
    inner_dim = num_attention_heads * attention_head_dim
    if weight.shape[0] != 3 * inner_dim:
        raise ValueError(
            f"fused qkv weight has {weight.shape[0]} rows, expected "
            f"{3 * inner_dim} = 3 * {num_attention_heads} * {attention_head_dim}"
        )
    query, key, value = weight.split(inner_dim, dim=0)
    return tuple(t.contiguous() for t in (query, key, value))


def swap_swiglu_halves(weight):
    """Convert MiniMax-H3 / ComfyUI ``[gate; value]`` fc1 to Diffusers ``[value; gate]``."""
    import torch

    gate, value = weight.chunk(2, dim=0)
    return torch.cat([value, gate], dim=0).contiguous()


def map_transformer_key(source_key: str) -> str | None:
    """Rename a single native/ComfyUI MiniMax-H3 transformer key (non-split cases)."""
    key = strip_checkpoint_prefix(source_key)
    if key in DROPPED_KEYS:
        return None
    if key.startswith("token_refiner.blocks."):
        key = key.replace("token_refiner.blocks.", "token_refiner.refiner_blocks.", 1)
    elif key.startswith("blocks."):
        key = key.replace("blocks.", "transformer_blocks.", 1)
    replacements = (
        ("time_embedder.proj_in.", "time_embedder.linear_1."),
        ("time_embedder.proj_out.", "time_embedder.linear_2."),
        ("video_patch_proj.", "proj_in."),
        ("audio_patch_proj.", "audio_proj_in."),
        ("condition_proj.", "context_embedder."),
        ("final_layer.norm.", "norm_out.norm."),
        ("final_layer.adaln_proj.linear.", "norm_out.linear."),
        ("final_layer.video_out.", "proj_out."),
        ("final_layer.audio_out.", "audio_proj_out."),
        (".attn.q_norm.", ".attn.norm_q."),
        (".attn.k_norm.", ".attn.norm_k."),
        (".attn.out_proj.", ".attn.to_out.0."),
        (".mlp.fc1.", ".ff.net.0.proj."),
        (".mlp.fc2.", ".ff.net.2."),
    )
    for old, new in replacements:
        key = key.replace(old, new)
    return key


def convert_transformer_entry(
    source_key: str,
    tensor,
    *,
    num_attention_heads: int,
    attention_head_dim: int,
    interleaved_qkv: bool = False,
) -> list[tuple[str, Any]]:
    """Convert one native/ComfyUI key+tensor pair into Diffusers key+tensor pair(s)."""
    key = strip_checkpoint_prefix(source_key)
    if key in DROPPED_KEYS:
        return []
    mapped = map_transformer_key(key)
    assert mapped is not None

    if key.endswith(".attn.qkv_proj.weight"):
        q, k, v = split_fused_qkv(
            tensor,
            num_attention_heads,
            attention_head_dim,
            interleaved=interleaved_qkv,
        )
        prefix = mapped.removesuffix("qkv_proj.weight")
        return [
            (f"{prefix}to_q.weight", q),
            (f"{prefix}to_k.weight", k),
            (f"{prefix}to_v.weight", v),
        ]

    if key.endswith(".mlp.fc1.weight"):
        return [(mapped, swap_swiglu_halves(tensor))]

    return [(mapped, tensor)]


def detect_qkv_interleaved(
    single_file: Path,
    reference_diffusers_dir: Path,
    *,
    num_attention_heads: int,
    attention_head_dim: int,
) -> bool:
    """Empirically verify QKV layout against a known Diffusers transformer_ref shard.

    Compares block 0's Q projection against the reference Diffusers checkpoint
    using cosine similarity under both contiguous and interleaved interpretations.
    """
    import torch
    from safetensors import safe_open

    index_path = reference_diffusers_dir / "diffusion_pytorch_model.safetensors.index.json"
    if not index_path.is_file():
        return False
    weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
    ref_key = "transformer_blocks.0.attn.to_q.weight"
    shard_name = weight_map.get(ref_key)
    if not shard_name or not (reference_diffusers_dir / shard_name).is_file():
        return False

    with safe_open(str(reference_diffusers_dir / shard_name), framework="pt", device="cpu") as f:
        ref_q = f.get_tensor(ref_key).float().reshape(-1)

    with safe_open(str(single_file), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        src_key = (
            f"{COMFY_PREFIX}blocks.0.attn.qkv_proj.weight"
            if f"{COMFY_PREFIX}blocks.0.attn.qkv_proj.weight" in keys
            else "blocks.0.attn.qkv_proj.weight"
        )
        raw_qkv = f.get_tensor(src_key)

    q_contig = split_fused_qkv(raw_qkv, num_attention_heads, attention_head_dim, interleaved=False)[0].float().reshape(-1)
    q_inter = split_fused_qkv(raw_qkv, num_attention_heads, attention_head_dim, interleaved=True)[0].float().reshape(-1)

    cos_contig = float(torch.nn.functional.cosine_similarity(ref_q.unsqueeze(0), q_contig.unsqueeze(0)))
    cos_inter = float(torch.nn.functional.cosine_similarity(ref_q.unsqueeze(0), q_inter.unsqueeze(0)))
    return cos_inter > cos_contig


def load_single_file_transformer(
    single_file: Path,
    config_path: Path,
    *,
    interleaved_qkv: bool = False,
    dtype=None,
):
    """Load a ComfyUI/native MiniMax-H3 single-file checkpoint into MiniMaxH3Transformer3DModel.

    Streams tensors one-by-one from the mmap'd safetensors file directly into an
    empty-weight ``MiniMaxH3Transformer3DModel`` on CPU so peak RAM never doubles.
    """
    import torch
    from accelerate import init_empty_weights
    from diffusers import MiniMaxH3Transformer3DModel
    from safetensors import safe_open

    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    num_heads = int(cfg["num_attention_heads"])
    head_dim = int(cfg["attention_head_dim"])
    target_dtype = dtype or torch.bfloat16

    with init_empty_weights():
        model = MiniMaxH3Transformer3DModel.from_config(cfg)

    expected_params = set(model.state_dict().keys())
    loaded_params: set[str] = set()

    def _assign_tensor(target_key: str, tensor: torch.Tensor) -> None:
        parts = target_key.split(".")
        module = model
        for part in parts[:-1]:
            module = getattr(module, part)
        leaf = parts[-1]
        casted = tensor.to(dtype=target_dtype, device="cpu", copy=False).contiguous()
        if leaf in module._parameters:
            module._parameters[leaf] = torch.nn.Parameter(casted, requires_grad=False)
        elif leaf in module._buffers:
            module._buffers[leaf] = casted
        else:
            raise KeyError(f"Unexpected target key in MiniMaxH3Transformer3DModel: {target_key}")
        loaded_params.add(target_key)

    with safe_open(str(single_file), framework="pt", device="cpu") as f:
        for src_key in f.keys():
            tensor = f.get_tensor(src_key)
            for dst_key, dst_tensor in convert_transformer_entry(
                src_key,
                tensor,
                num_attention_heads=num_heads,
                attention_head_dim=head_dim,
                interleaved_qkv=interleaved_qkv,
            ):
                _assign_tensor(dst_key, dst_tensor)
            del tensor

    missing = sorted(expected_params - loaded_params)
    unexpected = sorted(loaded_params - expected_params)
    if missing or unexpected:
        raise RuntimeError(
            f"MiniMax-H3 single-file weight mismatch: missing={missing[:10]} ({len(missing)}), "
            f"unexpected={unexpected[:10]} ({len(unexpected)})"
        )
    gc.collect()
    return model
