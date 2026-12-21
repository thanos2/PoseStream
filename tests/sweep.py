"""Video-to-video sweep with causal Wan 2.1 1.3B on the local ComfyUI.
The render is VAE-encoded, noised to the first sigma and denoised block by block (KV cache, past only).
usage: python sweep.py [--frames 49] [--model chunkwise|framewise] [--only 0.6 ...]"""
import argparse, asyncio, json, time, urllib.request, pathlib, uuid
import aiohttp

HOST = "http://127.0.0.1:8188"
HERE = pathlib.Path(__file__).resolve().parent
PROMPT = ("Photorealistic cinematic video of an adult woman with long straight blonde hair, wearing an elegant red satin "
          "evening dress, standing with her hands behind her head and gently swaying. Natural skin texture with pores, "
          "individual hair strands, realistic fabric folds. Dark blue studio background, soft blue and orange rim light, "
          "shot on a full-frame camera, 50mm lens.")
# The model was distilled at sigmas 1, .9375, .833, .625 (shift 5); later steps reuse those.
SWEEP = {"0.4": "0.4, 0", "0.5": "0.5, 0", "0.6": "0.625, 0", "0.7": "0.7, 0.4, 0", "0.83": "0.833, 0.625, 0",
         "0.94": "0.9375, 0.833, 0.625, 0"}


def call(path, data=None):
    req = urllib.request.Request(HOST + path, json.dumps(data).encode() if data else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def graph(a, name, sigmas):
    return {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": f"causal_forcing-{a.model}.safetensors", "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_int8_convrot.safetensors", "type": "wan"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": a.vae}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": PROMPT}},
        "neg": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["pos", 0]}},
        "src": {"class_type": "VHS_LoadVideoPath", "inputs": {"video": str(HERE / a.src), "force_rate": 0, "custom_width": a.width, "custom_height": a.height,
                "frame_load_cap": a.frames, "skip_first_frames": 0, "select_every_nth": 1, "format": "None"}},
        "enc": {"class_type": "VAEEncode", "inputs": {"pixels": ["src", 0], "vae": ["vae", 0]}},
        "smp": {"class_type": "SamplerARVideo", "inputs": {"num_frame_per_block": 3 if a.model == "chunkwise" else 1}},
        "sig": {"class_type": "ManualSigmas", "inputs": {"sigmas": sigmas}},
        "run": {"class_type": "SamplerCustom", "inputs": {"model": ["unet", 0], "add_noise": True, "noise_seed": a.seed, "cfg": 1.0,
                "positive": ["pos", 0], "negative": ["neg", 0], "sampler": ["smp", 0], "sigmas": ["sig", 0], "latent_image": ["enc", 0]}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["run", 0], "vae": ["vae", 0]}},
        "out": {"class_type": "VHS_VideoCombine", "inputs": {"images": ["dec", 0], "frame_rate": a.fps, "loop_count": 0,
                "filename_prefix": f"posestream/{a.tag}_d{name}", "format": "video/h264-mp4", "pingpong": False, "save_output": True,
                "pix_fmt": "yuv420p", "crf": 12, "save_metadata": True, "trim_to_audio": False}},
    }


p = argparse.ArgumentParser()
p.add_argument("--src", default="src_480x832_16fps.mp4")
p.add_argument("--frames", type=int, default=49)
p.add_argument("--model", default="chunkwise", choices=["chunkwise", "framewise"])
p.add_argument("--seed", type=int, default=7)
p.add_argument("--only", nargs="*")
p.add_argument("--vae", default="wan_2.1_vae.safetensors")
p.add_argument("--width", type=int, default=480)
p.add_argument("--height", type=int, default=832)
p.add_argument("--fps", type=int, default=16)
p.add_argument("--tag", default="chunkwise")
a = p.parse_args()


async def run(name, sigmas):
    """Queue one job and time every node from ComfyUI's websocket events."""
    cid, spent, node, t = uuid.uuid4().hex, {}, None, 0
    async with aiohttp.ClientSession() as ses, ses.ws_connect(f"{HOST}/ws?clientId={cid}".replace("http", "ws"), max_msg_size=0) as ws:
        pid = call("/prompt", {"prompt": graph(a, name, sigmas), "client_id": cid})["prompt_id"]
        async for m in ws:
            if m.type != aiohttp.WSMsgType.TEXT:
                continue
            e = json.loads(m.data)
            d = e.get("data", {})
            if d.get("prompt_id") != pid:
                continue
            if e["type"] == "execution_error":
                return print(name, "FAILED", d["node_type"], d["exception_message"])
            if e["type"] == "executing":
                now = time.perf_counter()
                if node:
                    spent[node] = spent.get(node, 0) + now - t
                node, t = d["node"], now
                if node is None:
                    break
    out = call("/history/" + pid)[pid]["outputs"]["out"]["gifs"][0]["fullpath"]
    k = {n: round(spent.get(n, 0), 2) for n in ("enc", "run", "dec")}
    print(a.tag, name, f"video {a.frames / a.fps:.2f}s | encode {k['enc']} model {k['run']} decode {k['dec']} = {sum(k.values()):.2f}s |", out, flush=True)


for name, sigmas in SWEEP.items():
    if not a.only or name in a.only:
        asyncio.run(run(name, sigmas))
