# PoseStream

Live video-to-video for a game or app: rendered frames go over a websocket to a small server that restyles them with a
causal **Wan 2.1 1.3B** (Causal Forcing) and the tiny VAE (TAEHV), and sends the generated frames back as they are made.

Every block of frames (4 framewise, 12 chunkwise) is encoded, noised to `denoise`, denoised in 1-2 steps with a rolling
KV cache of the previous blocks and decoded again. Frames that arrive while the model is busy wait; only the newest block
is used, so the stream never falls behind. After each block the server reports the frame rate it can keep up with.

Measured on an RTX 3060 12 GB (framewise int8 model, 1 step): ~250 ms per 4-frame block at ~272x432 (~16 fps),
~495 ms at 448x576.

## Layout

| Path | What |
|---|---|
| `server/posestream_server.py` | The websocket server (aiohttp), runs on ComfyUI's Python and uses its code and models |
| `server/run.bat` | Starts it with ComfyUI's venv (edit the path) |
| `server/test_client.py` | Plays a video into the server in real time and writes what comes back |
| `tools/convert_wan_int8_convrot.py` | Converts a Wan 2.1 checkpoint to ComfyUI's INT8 ConvRot format |
| `tests/sweep.py` | Offline video-to-video sweep through a local ComfyUI |

## Requirements

- A recent [ComfyUI](https://github.com/comfyanonymous/ComfyUI) install (its venv, code and model folders are used)
- In ComfyUI's model folders: a Causal Forcing Wan 2.1 1.3B checkpoint (`causal_forcing-framewise*` / `causal_forcing-chunkwise*`),
  `taew2_1.safetensors` (tiny VAE) and the UMT5-XXL text encoder. Weights are not included here.
- An NVIDIA GPU; 12 GB is plenty at these sizes

## Run

```
python server/posestream_server.py --comfy PATH/TO/ComfyUI --model causal_forcing-framewise_int8_convrot.safetensors
```

Listens on `ws://127.0.0.1:8791/ws`. For a rented GPU (e.g. vast.ai) run it there and tunnel the port:

```
ssh -p PORT root@HOST -L 8791:127.0.0.1:8791
```

Test without a client app:

```
python server/test_client.py in.mp4 out.mp4 --width 352 --height 608 --seconds 20
```

## Protocol (`ws://host:8791/ws`)

```
client -> text    {"type":"config", "gen", "width", "height", "denoise", "steps", "prompt", "seed", "max_fps", "window", "model", "last_only"}
client -> binary  <II gen, frame id> + JPEG
client -> text    {"type":"reset"}
server -> binary  <II gen, frame id> + JPEG     the frame made from that input frame
server -> text    {"type":"status", "state", "fps", "block_ms", "block", "dropped", "message", "models"}
```

`window`: memory in blocks of 12 frames; `last_only`: only the last picture of each block is encoded and sent.
