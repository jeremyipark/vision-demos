"""Play the clip at real speed into one VLM Run WebSocket session, like a camera, and log when each embedding comes back.

One frame is in flight at a time: when its vector arrives (and under the session's max_fps) the newest frame goes out and the
ones that went by are skipped. animate_map.py --live then draws each dot at the moment its vector arrived.

  python live.py     # -> data/live.npz
"""
import asyncio, base64, json, time
import cv2
import numpy as np
from common import FPS, HERE, frames
from embed import HEIGHT, api_key, open_session


async def main():
    jpegs = []
    for p in frames():                                      # resized and encoded before the clock starts
        f = cv2.imread(str(p)); h, w = f.shape[:2]; f = cv2.resize(f, (round(w * HEIGHT / h / 2) * 2, HEIGHT), interpolation=cv2.INTER_AREA); jpegs.append(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    ws, max_fps = await open_session(api_key(), max_inflight=1); rows, drops, last, end, t0 = [], [], -1e9, len(jpegs) / FPS, time.perf_counter()
    while (now := time.perf_counter() - t0) < end:
        if now - last < 1 / min(max_fps, 9.8): await asyncio.sleep(.002); continue
        k, last = min(int(now * FPS), len(jpegs) - 1), now; await ws.send(jpegs[k])
        while (ev := json.loads(await asyncio.wait_for(ws.recv(), 30))).get("type") not in ("realtime.delta.v1alpha", "frame.dropped", "error"): pass
        if ev["type"] == "realtime.delta.v1alpha": x = np.frombuffer(base64.b64decode(ev["content"]["embedding"]), np.float32); rows.append((k, now, time.perf_counter() - t0, ev.get("latency_ms") or 0, x / np.linalg.norm(x)))
        else: drops.append(ev)
    await ws.send(json.dumps({"type": "session.close"})); await ws.close()
    k, sent, recv, ms, X = (np.array(v) for v in zip(*rows)); np.savez_compressed(HERE / "data" / "live.npz", k=k, sent=sent, recv=recv, ms=ms, X=X); rt = (recv - sent) * 1000; off = np.load(HERE / "data" / "embeddings.npy")
    print(f"max_fps {max_fps:g}: {len(k)} embeddings in {end:.0f} s, {len(k) / end:.1f}/s, round trip p50 {np.median(rt):.0f} p95 {np.percentile(rt, 95):.0f} max {rt.max():.0f} ms, server p50 {np.median(ms):.0f} ms, {len(drops)} dropped {drops[:2]}, cosine to the offline vectors min {(off[k] * X).sum(1).min():.4f}")


if __name__ == "__main__":
    asyncio.run(main())
