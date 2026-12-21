"""Plays a video into the server in real time, like the app does, and writes what comes back.
python test_client.py in.mp4 out.mp4 --width 352 --height 608 --seconds 20"""
import argparse, asyncio, io, json, struct, subprocess, time
import aiohttp, numpy as np
from PIL import Image
p = argparse.ArgumentParser()
p.add_argument("src"); p.add_argument("out"); p.add_argument("--width", type=int, default=352); p.add_argument("--height", type=int, default=608)
p.add_argument("--denoise", type=float, default=.7); p.add_argument("--steps", type=int, default=2); p.add_argument("--max-fps", type=float, default=16)
p.add_argument("--seconds", type=float, default=20); p.add_argument("--prompt", default=""); p.add_argument("--url", default="ws://127.0.0.1:8791/ws")
a = p.parse_args()
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", a.src, "-vf", f"fps=48,scale={a.width}:{a.height}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
src = np.frombuffer(raw, np.uint8).reshape(-1, a.height, a.width, 3)

async def main():
    sent, got, fps, stat, live = {}, [], a.max_fps, {}, asyncio.Event()
    async with aiohttp.ClientSession() as ses, ses.ws_connect(a.url, max_msg_size=0) as ws:
        await ws.send_json(dict(type="config", gen=1, width=a.width, height=a.height, denoise=a.denoise, steps=a.steps, max_fps=a.max_fps, prompt=a.prompt, seed=7, window=4))
        async def rx():
            nonlocal fps, stat
            async for m in ws:
                if m.type == aiohttp.WSMsgType.TEXT:
                    d = json.loads(m.data)
                    if d["state"] != "running": print(d, flush=True)
                    else: stat = d
                    if d.get("fps"): fps = d["fps"]
                    if d["state"] == "ready": live.set()
                    if d["state"] == "error": return
                else:
                    g, i = struct.unpack_from("<II", m.data); got.append((i, time.perf_counter(), m.data[8:]))
        t = asyncio.create_task(rx())
        done, _ = await asyncio.wait([t, asyncio.create_task(live.wait())], return_when=asyncio.FIRST_COMPLETED, timeout=600)
        if not live.is_set(): return
        t0 = time.perf_counter(); n = 0; nxt = t0
        while time.perf_counter() - t0 < a.seconds:
            now = time.perf_counter()
            if now < nxt: await asyncio.sleep(min(.004, nxt - now)); continue
            nxt = max(nxt + 1 / fps, now)
            k = int((now - t0) * 48) % (2 * len(src) - 2); k = k if k < len(src) else 2 * len(src) - 2 - k   # ping-pong
            b = io.BytesIO(); Image.fromarray(src[k]).save(b, "JPEG", quality=92)
            n += 1; sent[n] = (now, k); await ws.send_bytes(struct.pack("<II", 1, n) + b.getvalue())
        await asyncio.sleep(3); t.cancel()
    lat = np.array([r - sent[i][0] for i, r, _ in got][24:])
    print(f"sent {n} in {a.seconds:.0f}s, back {len(got)}, last status {stat}")
    print(f"arrival delay ms: oldest of a block {np.percentile(lat, 95) * 1000:.0f}, median {np.median(lat) * 1000:.0f}, newest {np.percentile(lat, 5) * 1000:.0f}")
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * a.width}x{a.height}", "-r", str(round(fps, 2)), "-i", "-", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    for i, _, j in got: ff.stdin.write(np.hstack([src[sent[i][1]], np.asarray(Image.open(io.BytesIO(j)))]).tobytes())
    ff.stdin.close(); ff.wait()
asyncio.run(main())
