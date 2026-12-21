"""Convert a Wan 2.1 checkpoint (native ComfyUI key names) to ComfyUI's INT8 ConvRot format, on the CPU.

The attention and feed-forward linears of the blocks become int8_tensorwise + ConvRot (per-row scales, group size 256), as in
ComfyUI's own ConvRot files. Everything else (embeddings, head, norms, modulation, projections, biases) is stored as fp16.

    F:\\AI\\ComfyUI\\venv\\Scripts\\python.exe convert_wan_int8_convrot.py SOURCE.safetensors OUTPUT.safetensors
"""
import json, os, re, sys
import torch
from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout as Layout
from safetensors import safe_open
from safetensors.torch import save_file

GROUP = 256
CONF = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": GROUP}
LAYERS = re.compile(r"blocks\.\d+\.((self|cross)_attn\.[qkvo]|ffn\.[02])\.weight")


@torch.inference_mode()
def main(src, dst):
    if os.path.exists(dst):
        sys.exit("already exists: " + dst)
    out, errors = {}, []
    with safe_open(src, "pt") as f:
        meta = f.metadata()
        for k in f.keys():
            w = f.get_tensor(k)
            if not LAYERS.fullmatch(k):
                out[k] = w.half().contiguous()
                continue
            assert w.shape[1] % GROUP == 0, (k, w.shape)
            w = w.float()
            q, p = Layout.quantize(w, per_channel=True, convrot=True, convrot_groupsize=GROUP)
            errors.append(((Layout.dequantize(q, p).float() - w).norm() / w.norm()).item())
            base = k[:-len("weight")]
            out[k] = q.contiguous()
            out[base + "weight_scale"] = p.scale.float().reshape(-1, 1).contiguous()
            out[base + "comfy_quant"] = torch.tensor(list(json.dumps(CONF).encode()), dtype=torch.uint8)
            errors[-1] = (errors[-1], k)
    save_file(out, dst + ".part", metadata=meta)
    os.replace(dst + ".part", dst)
    errors.sort(reverse=True)
    print(f"{dst}: {os.path.getsize(dst) / 1e9:.2f} GB, {len(errors)} quantized layers")
    print(f"relative weight error: mean {sum(e for e, _ in errors) / len(errors):.4f}, worst " + ", ".join(f"{k} {e:.4f}" for e, k in errors[:5]))


if __name__ == "__main__":
    main(*sys.argv[1:])
