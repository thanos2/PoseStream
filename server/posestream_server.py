"""PoseStream server: live video-to-video with a causal Wan 2.1 1.3B (Causal Forcing) and the tiny VAE.

A client sends rendered frames over a websocket; every block (12 frames chunkwise, 4 framewise) is encoded, noised to
`denoise`, denoised with a rolling KV cache of the last blocks and decoded again. Frames that arrive while the model is
busy wait; only the newest block is used and the rest is thrown away, so the stream never falls behind. After each block
the server tells the client which frame rate it can keep up with.

Run with ComfyUI's Python (run.bat). Listens on 127.0.0.1 only; for a rented GPU use an SSH tunnel:
    ssh -p PORT root@HOST -L 8791:127.0.0.1:8791

Protocol (ws://host:8791/ws)
  client -> text    {"type":"config", "gen":int, "width", "height", "denoise", "steps", "prompt", "seed", "max_fps", "window", "model", "last_only"}
                    window: memory in blocks of 12 frames, for either kind of model; model: a file name, one of "models"
                    last_only: true = only the last picture of each block is encoded and sent
  client -> binary  <II gen, frame id> + JPEG
  client -> text    {"type":"reset"}
  server -> binary  <II gen, frame id> + JPEG          the frame made from that input frame
  server -> text    {"type":"status", "state", "fps", "block_ms", "block", "dropped", "message", "models"}
"""
import argparse, asyncio, collections, concurrent.futures, gc, hashlib, io, json, logging, logging.handlers, pathlib, struct, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--comfy", default=r"F:\AI\ComfyUI", help="ComfyUI folder (its code and models are used)")
ap.add_argument("--model", default="causal_forcing-framewise_int8_convrot.safetensors")
ap.add_argument("--vae", default="taew2_1.safetensors")
ap.add_argument("--clip", default="umt5_xxl_int8_convrot.safetensors")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8791)
ARGS = ap.parse_args()
sys.argv = sys.argv[:1]  # ComfyUI reads the command line too
sys.path.insert(0, ARGS.comfy)

import numpy as np
import torch
from aiohttp import web, WSMsgType
from PIL import Image
import comfy.model_management as mm
import comfy.sd
import comfy.utils
from comfy.ldm.flux.math import apply_rope1
from comfy.taesd.taehv import TAEHV, MemBlock

HERE = pathlib.Path(__file__).resolve().parent
MODELS = pathlib.Path(ARGS.comfy) / "models"
LOG = logging.getLogger("posestream")


def models():
    """The causal models a client can choose from."""
    return sorted(f.name for f in (MODELS / "diffusion_models").glob("causal_forcing-*.safetensors"))


DEFAULT_PROMPT = ("Photorealistic cinematic video of an adult woman, natural skin texture with pores, individual hair strands, "
                  "realistic fabric, soft studio light, shot on a full-frame camera, 50mm lens.")


class StreamCoder:
    """One half of TAEHV over an endless video: every memory block keeps the last frame of the previous call.
    The latents are the model's normalized ones. (ComfyUI's loader applies HunyuanVideo's scale to the fp16 file, wrong for Wan.)"""

    def __init__(self, layers):
        self.layers, self.last = layers, {}

    def reset(self):
        self.last.clear()

    def __call__(self, x):
        for i, layer in enumerate(self.layers):
            if isinstance(layer, MemBlock):
                before = self.last.get(i)
                before = torch.zeros_like(x[:1]) if before is None else before
                self.last[i] = x[-1:].clone()
                x = layer(x, torch.cat([before, x[:-1]]))
            else:
                x = layer(x)
        return x


class Engine:
    """Owns the GPU; used from one thread."""

    def __init__(self):
        self.dev = mm.get_torch_device()
        self.dtype = torch.float16
        self.use(ARGS.model)
        vae = TAEHV(16, latent_format=None)
        vae.load_state_dict(comfy.utils.load_torch_file(str(MODELS / "vae" / ARGS.vae)))
        vae = vae.to(self.dev, self.dtype).eval().requires_grad_(False)
        self.enc, self.dec = StreamCoder(vae.encoder), StreamCoder(vae.decoder)
        self.size, self.pending, self.laps = None, None, None

    def use(self, model):
        """Choose the model; the one before is dropped."""
        self.model = model
        self.block = 1 if "framewise" in model else 3         # latent frames per block
        self.frames = self.block * 4                          # video frames per block
        self.patcher = self.net = self.kv = self.cross = None
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()

    def load_net(self):
        if self.patcher is None:
            self.patcher = comfy.sd.load_diffusion_model(str(MODELS / "diffusion_models" / self.model), model_options={"dtype": self.dtype})
        mm.load_models_gpu([self.patcher], force_full_load=True)
        self.net = self.patcher.model.diffusion_model

    @staticmethod
    def prompt_file(text):
        return HERE / "cache" / (hashlib.sha256((ARGS.clip + text).encode()).hexdigest()[:24] + ".pt")

    def encode_prompt(self, text):
        """The 5.7 GB text encoder is only loaded for a new prompt; results are kept on disk."""
        f = self.prompt_file(text)
        if f.exists():
            ctx = torch.load(f, weights_only=True)
        else:
            clip = comfy.sd.load_clip([str(MODELS / "text_encoders" / ARGS.clip)], clip_type=comfy.sd.CLIPType.WAN)
            ctx = clip.encode_from_tokens_scheduled(clip.tokenize(text))[0][0].float().cpu()
            del clip
            mm.unload_all_models()
            mm.soft_empty_cache()
            f.parent.mkdir(exist_ok=True)
            torch.save(ctx, f)
        return ctx

    def configure(self, c):
        if c["model"] != self.model:
            self.use(c["model"])
        ctx = self.encode_prompt(c["prompt"])
        self.load_net()
        self.ctx = ctx.to(self.dev, self.dtype)
        self.size = (c["height"], c["width"])
        self.per_frame = (c["height"] // 16) * (c["width"] // 16)
        self.window = max(3, c["window"]) * 3                 # latent frames remembered, the current block included; the same time for both kinds
        self.kv = self.cross = None                           # the old size's memory goes first
        self.enc.reset()
        self.dec.reset()
        mm.soft_empty_cache()
        self.kv = self.net.init_kv_caches(1, self.window * self.per_frame, self.dev, self.dtype)
        self.seed = c["seed"]
        self.reset()

    def reset(self):
        self.enc.reset()
        self.dec.reset()
        if self.kv:
            self.net.reset_kv_caches(self.kv)
        self.cross = self.net.init_crossattn_caches(1, self.dev, self.dtype)
        self.start, self.pending = 0, None
        self.rng = torch.Generator(self.dev).manual_seed(self.seed)

    def _net(self, x, sigma):
        state = {"start_frame": self.start, "kv_caches": self.kv, "crossattn_caches": self.cross}
        t = torch.full((1,), sigma * 1000.0, device=self.dev)
        return x - sigma * self.net(x, t, self.ctx, transformer_options={"ar_state": state}).to(x.dtype)

    def _forget(self, n):
        """Memory full: drop the second block. The first one stays for good (the model falls apart without it, and it holds the
        look), the others move one block back in time: their keys are turned by the rotary embedding of -block frames."""
        back = torch.tensor([[[-float(self.block), 0., 0.]]], device=self.dev)
        turn = self.net.rope_embedder(back).movedim(1, 2)
        for k in self.kv:
            end = k["end"]
            k["k"][:, n:end - n] = apply_rope1(k["k"][:, 2 * n:end], turn).to(self.dtype)
            k["v"][:, n:end - n] = k["v"][:, 2 * n:end].clone()
            k["end"] = end - n
        self.start -= self.block

    def _rewind(self, n):
        for k in self.kv:
            k["end"] -= n

    def lap(self, name):
        """Stage times for the log, only on blocks that are measured (the waits would cost a little)."""
        if self.laps is not None:
            torch.cuda.synchronize()
            t = time.perf_counter()
            self.laps.append((name, t))

    @torch.inference_mode()
    def run(self, frames, denoise, steps):
        """frames: uint8 [T, H, W, 3] -> the same, generated. commit() must follow before the next block."""
        x = torch.from_numpy(frames).to(self.dev).permute(0, 3, 1, 2).to(self.dtype) / 255
        z = self.enc(x).transpose(0, 1)[None].float()
        self.lap("encode")
        n = self.block * self.per_frame
        if self.kv[0]["end"] + n > self.kv[0]["k"].shape[1]:
            self._forget(n)
        sigmas = [denoise * (1 - .25 * i) for i in range(steps)]  # .83 -> .62, the levels the model was distilled at
        noise = lambda: torch.randn(z.shape, device=self.dev, generator=self.rng)
        for i, s in enumerate(sigmas):
            if i:
                self._rewind(n)
            z = self._net(((1 - s) * z + s * noise()).to(self.dtype), s).float()
        self._rewind(n)
        self.pending = z
        self.lap("denoise")
        out = self.dec(z[0].transpose(0, 1).to(self.dtype))
        out = (out.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        self.lap("decode")
        return out

    @torch.inference_mode()
    def commit(self):
        """Remember the clean result of the last block. Runs after its pictures have gone out: only the next block needs it."""
        if self.pending is not None:
            self._net(self.pending.to(self.dtype), 0.0)
            self.start += self.block
            self.pending = None
        self.lap("remember")


def clean_config(d):
    def num(k, default, lo, hi, kind=float):
        return max(lo, min(hi, kind(d.get(k, default))))
    model = str(d.get("model") or ARGS.model)
    if model not in models():
        raise ValueError(f"no model {model} on the server")
    return {"model": model, "gen": int(d.get("gen", 0)) & 0xffffffff, "width": num("width", 352, 128, 1024, int) // 16 * 16, "height": num("height", 608, 128, 1024, int) // 16 * 16,
            "denoise": num("denoise", .7, .05, 1.0), "steps": num("steps", 2, 1, 4, int), "seed": num("seed", 7, 0, 2**31, int),
            "max_fps": num("max_fps", 16, 1, 30), "window": num("window", 4, 3, 7, int), "last_only": bool(d.get("last_only", False)), "prompt": (str(d.get("prompt") or "").strip() or DEFAULT_PROMPT)[:4000]}


class Session:
    """The connected client. The network side fills `inbox`; the GPU thread takes the newest block."""

    def __init__(self, loop):
        self.loop, self.out, self.ws = loop, asyncio.Queue(), None
        self.cond = threading.Condition()
        self.inbox = collections.deque(maxlen=64)
        self.config, self.want_reset, self.closed, self.dropped = None, False, False, 0

    def post(self, item):
        def put():
            while self.out.qsize() > 60:  # a slow connection: old pictures are worthless
                self.out.get_nowait()
            self.out.put_nowait(item)
        self.loop.call_soon_threadsafe(put)

    def status(self, **k):
        self.post(json.dumps({"type": "status", **k}))


class Server:
    def __init__(self):
        self.current, self.lock = None, threading.Lock()
        self.pool = concurrent.futures.ThreadPoolExecutor(6)
        threading.Thread(target=self.gpu_loop, daemon=True, name="gpu").start()

    def gpu_loop(self):
        engine, applied, ema, owner, blocks = None, None, None, None, 0
        while True:
            s = self.current
            if s is None or s.closed:
                time.sleep(.02)
                continue
            try:
                if engine is None:
                    s.status(state="loading", message="loading the model")
                    engine = Engine()
                if s is not owner:
                    owner, applied, ema = s, None, None
                with s.cond:
                    s.cond.wait_for(lambda: s.closed or s.want_reset or s.config is not applied or len(s.inbox) >= engine.frames, timeout=.5)
                    c, reset, s.want_reset = s.config, s.want_reset, False
                    take = None
                    if c is applied and not reset and len(s.inbox) >= engine.frames:
                        s.dropped += len(s.inbox) - engine.frames
                        take = list(s.inbox)[-engine.frames:]
                        s.inbox.clear()
                if s.closed or c is None:
                    continue
                if c is not applied:
                    heavy = applied is None or any(c[k] != applied[k] for k in ("width", "height", "prompt", "seed", "window", "model"))
                    if heavy:
                        s.status(state="loading", message=("loading the model, " if c["model"] != engine.model or engine.patcher is None else "") + f"preparing {c['width']}x{c['height']}" if engine.prompt_file(c["prompt"]).exists() else "reading the new prompt, this takes a minute or two")
                        t = time.perf_counter()
                        LOG.info("preparing %s, %dx%d, %d steps, memory %d", c["model"], c["width"], c["height"], c["steps"], c["window"])
                        engine.configure(c)
                        # two blocks of grey: the first runs are slow, their time would give a wrong frame rate
                        for _ in range(2):
                            engine.run(np.full((engine.frames, *engine.size, 3), 128, np.uint8), c["denoise"], c["steps"])
                            engine.commit()
                        engine.reset()
                        mm.soft_empty_cache()
                        LOG.info("ready in %.1f s, %s", time.perf_counter() - t, vram())
                        with s.cond:
                            s.inbox.clear()
                    if heavy or c["steps"] != applied["steps"]:
                        ema = None
                    applied = c
                    s.status(state="ready", message="ready", models=models(), fps=c["max_fps"] if ema is None else None, block=engine.frames, gen=c["gen"])
                if reset:
                    engine.reset()
                if take is None:
                    continue
                blocks += 1
                engine.laps = [] if blocks % 50 == 1 else None
                t = time.perf_counter()
                frames = np.stack(list(self.pool.map(lambda f: decode(f[1], engine.size), take)))
                engine.lap("read")
                out = engine.run(frames, c["denoise"], c["steps"])
                shown = time.perf_counter() - t
                # the pictures go out (JPEG in the pool) while the GPU remembers the block; the status follows the last picture
                status = dict(state="running", block=engine.frames, dropped=s.dropped, gen=c["gen"])
                if ema:
                    status.update(fps=round(min(c["max_fps"], .93 * engine.frames / ema), 2), block_ms=round(ema * 1000))
                ids = [fid for fid, _ in take]
                if c["last_only"]:  # the client shows only the newest picture: don't encode the rest
                    ids, out = ids[-1:], out[-1:]
                sent = self.pool.submit(self.deliver, s, c["gen"], ids, out, status)
                engine.commit()
                sent.result()
                dt = time.perf_counter() - t
                if ema and dt > 3 * ema:
                    LOG.warning("slow block: %.0f ms instead of %.0f, %s", dt * 1000, ema * 1000, vram())
                ema = dt if ema is None else ema * .7 + dt * .3
                if engine.laps:
                    stages = ", ".join(f"{name} {(b - a) * 1000:.0f}" for (_, a), (name, b) in zip([("", t)] + engine.laps, engine.laps))
                    LOG.info("block %d: %.0f ms, pictures out after %.0f ms (%s), %d frames dropped, %s",
                             blocks, dt * 1000, shown * 1000, stages, s.dropped, vram())
            except Exception as e:
                LOG.exception("gpu")
                s.status(state="error", message=f"{type(e).__name__}: {e}"[:400])
                applied = None
                with s.cond:
                    s.inbox.clear()
                if isinstance(e, torch.cuda.OutOfMemoryError):
                    if engine:
                        engine.kv = None
                    mm.soft_empty_cache()
                time.sleep(2)

    def deliver(self, s, gen, ids, out, status):
        for fid, j in zip(ids, self.pool.map(encode, out)):
            s.post(struct.pack("<II", gen, fid) + j)
        s.status(**status)

    async def ws(self, request):
        ws = web.WebSocketResponse(max_msg_size=8 << 20, heartbeat=20)
        await ws.prepare(request)
        s = Session(asyncio.get_running_loop())
        s.ws = ws
        with self.lock:
            old, self.current = self.current, s
        if old and not old.closed:
            old.closed = True
            if old.ws is not None:  # tell it, or it would wait for pictures forever
                asyncio.create_task(old.ws.close(message=b"another client took over"))
        LOG.info("client connected")

        async def sender():
            while True:
                item = await s.out.get()
                await (ws.send_str(item) if isinstance(item, str) else ws.send_bytes(item))
        task = asyncio.create_task(sender())
        try:
            async for m in ws:
                if m.type == WSMsgType.BINARY and len(m.data) > 8:
                    gen, fid = struct.unpack_from("<II", m.data)
                    with s.cond:
                        if s.config and gen == s.config["gen"]:
                            s.inbox.append((fid, m.data[8:]))
                            s.cond.notify()
                elif m.type == WSMsgType.TEXT:
                    try:
                        d = json.loads(m.data)
                        with s.cond:
                            if d.get("type") == "config":
                                s.config = clean_config(d)
                                s.inbox.clear()
                            elif d.get("type") == "reset":
                                s.want_reset = True
                            s.cond.notify()
                    except (ValueError, TypeError, AttributeError) as e:
                        s.status(state="error", message=f"bad message: {e}")
        finally:
            s.closed = True
            with s.cond:
                s.cond.notify()
            task.cancel()
            LOG.info("client gone, %d frames dropped", s.dropped)
        return ws


def vram():
    free, total = torch.cuda.mem_get_info()
    return f"graphics memory: {torch.cuda.memory_reserved() / 2**30:.1f} GB ours, {free / 2**30:.1f} of {total / 2**30:.1f} GB free"


def decode(jpg, size):
    im = Image.open(io.BytesIO(jpg)).convert("RGB")
    if im.size != (size[1], size[0]):
        im = im.resize((size[1], size[0]), Image.BILINEAR)
    return np.asarray(im)


def encode(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=92)
    return b.getvalue()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    if ARGS.port == 8791:
        fh = logging.handlers.RotatingFileHandler(HERE / "server.log", maxBytes=2 << 20, backupCount=1, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
        logging.getLogger().addHandler(fh)
    app = web.Application()
    srv = Server()
    app.add_routes([web.get("/ws", srv.ws), web.get("/health", lambda r: web.json_response({"ok": True, "model": ARGS.model}))])
    LOG.info("listening on ws://%s:%d/ws (%s)", ARGS.host, ARGS.port, ARGS.model)
    web.run_app(app, host=ARGS.host, port=ARGS.port, print=None)
