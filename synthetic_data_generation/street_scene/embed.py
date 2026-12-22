"""Embed every frame with EmbeddingGemma 2 over the live VLM Run WebSocket.

One JPEG in, one 768-d vector out. Gemma sees pixels only: no timestamps, labels or file names.
Writes data/scenes/<name>/embeddings.npy (frames x 768, unit length).
"""
import asyncio, base64, json, os, pathlib, time
import cv2
import numpy as np
import websockets

HERE = pathlib.Path(__file__).parent
URL, MODEL = "wss://gateway.vlm.run/v1/ws", "google/embeddinggemma-2"
HEIGHT, SESSIONS, MAX_FPS = 448, 4, 9.5


def api_key():
    if os.environ.get("VLMRUN_API_KEY"): return os.environ["VLMRUN_API_KEY"]
    for d in HERE.parents:
        if (d / ".env").exists():
            for line in (d / ".env").read_text().splitlines():
                if line.startswith("VLMRUN_API_KEY="): return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit("VLMRUN_API_KEY not found")


async def open_session(key):
    url = URL
    while True:
        ws = await websockets.connect(url, additional_headers={"Authorization": f"Bearer {key}"}, max_size=2**24)
        await ws.send(json.dumps({"type": "session.create", "version": "v1alpha", "model": MODEL}))
        while True:
            ev = json.loads(await ws.recv()); et = ev.get("type")
            if et == "session.queued": continue
            if et == "session.created": return ws
            await ws.close()
            if et == "session.redirect": url, key = ev["url"], ev["client_secret"]; break
            if et == "error" and ev.get("error_type") == "model_provisioning_error":
                await asyncio.sleep(float(ev.get("retry_after") or 5)); break
            raise RuntimeError(f"open failed: {ev}")


async def worker(jobs, out, lat, key):
    ws = await open_session(key); last = 0.0
    try:
        for i, jpg in jobs:
            for _ in range(5):
                await asyncio.sleep(max(0, last + 1 / MAX_FPS - time.perf_counter())); last = time.perf_counter()
                await ws.send(jpg)
                while True:
                    ev = json.loads(await asyncio.wait_for(ws.recv(), 60))
                    if ev.get("type") in ("realtime.delta.v1alpha", "frame.dropped", "error"): break
                if ev["type"] == "realtime.delta.v1alpha":
                    out[i] = np.frombuffer(base64.b64decode(ev["content"]["embedding"]), np.float32); lat.append(ev.get("latency_ms") or 0); break
                await asyncio.sleep(float(ev.get("retry_after") or .5))
        await ws.send(json.dumps({"type": "session.close"}))
    finally:
        await ws.close()


async def embed(paths):
    jobs = []
    for i, p in enumerate(paths):
        f = cv2.imread(str(p)); h, w = f.shape[:2]
        f = cv2.resize(f, (round(w * HEIGHT / h / 2) * 2, HEIGHT), interpolation=cv2.INTER_AREA)
        jobs.append((i, cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()))
    out, lat, key = {}, [], api_key()
    await asyncio.gather(*(worker(jobs[k::SESSIONS], out, lat, key) for k in range(min(SESSIONS, len(jobs)))))
    missing = [i for i in range(len(paths)) if i not in out]
    if missing: raise SystemExit(f"{len(missing)} frames got no embedding: {missing[:10]}")
    X = np.stack([out[i] for i in range(len(paths))]).astype(np.float64)
    return X / np.linalg.norm(X, axis=1, keepdims=True), float(np.median(lat))


if __name__ == "__main__":
    import sys
    from build_config import load_scenes
    for sc in load_scenes()["scenes"]:
        if sys.argv[1:] and sc["name"] not in sys.argv[1:]: continue
        d = HERE / "data" / "scenes" / sc["name"]; t = time.time(); paths = sorted((d / "video").glob("*.jpg"))
        X, ms = asyncio.run(embed(paths)); np.save(d / "embeddings.npy", X)
        print(f"{sc['name']}: {X.shape} in {time.time() - t:.0f}s, server latency {ms:.0f} ms per frame")
