"""Block-FP8 DFlash2 drafter -> bf16 drafter directory (what rad-convert --draft-model reads).

    dequant_fp8_drafter.py SRC_DIR OUT_DIR

SRC holds config.json + model.safetensors with float8_e4m3fn weights and a float32 `<name>_scale_inv`
per 128x128 block (the HF fp8 / DeepSeek convention: w = q * scale_inv, block-broadcast). Every
fp8 weight is expanded exactly (an e4m3 value times an f32 scale, rounded once to bf16); bf16
tensors are copied as they are; the scale tensors are dropped and config.json loses its
quantization_config. Run with a python that has torch + safetensors (~/opt/vllm/runtime/bin/python3).
"""
import json, shutil, sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
cfg = json.loads((src / "config.json").read_text())
blk = cfg.get("quantization_config", {}).get("weight_block_size", [128, 128])
cfg.pop("quantization_config", None)
cfg["dtype"] = "bfloat16"
(out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

t = load_file(str(src / "model.safetensors"))
res, n_fp8 = {}, 0
for k, v in t.items():
    if k.endswith("_scale_inv"):
        continue
    if v.dtype == torch.float8_e4m3fn:
        s = t[k + "_scale_inv"].float()
        r, c = v.shape
        full = s.repeat_interleave(blk[0], 0)[:r].repeat_interleave(blk[1], 1)[:, :c]
        res[k] = (v.float() * full).to(torch.bfloat16)
        n_fp8 += 1
    else:
        res[k] = v.to(torch.bfloat16) if v.is_floating_point() else v
save_file(res, str(out / "model.safetensors"), metadata={"format": "pt"})
for f in src.iterdir():
    if f.name not in ("config.json", "model.safetensors") and f.is_file():
        shutil.copy2(f, out / f.name)
print(f"{len(res)} tensors ({n_fp8} expanded from fp8) -> {out}")
