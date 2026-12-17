"""Live VLM Run hub: a local relay between the webcam page and the gateway's realtime socket (`WS /v1/ws`).

A browser cannot set an Authorization header on a WebSocket, so the page talks to this relay
and the relay holds the API key. The page opens one socket (`/ws`) and sends each camera frame
once; the relay fans it out to the models switched on in the page (MODELS below).

More fps than one session allows: the gateway caps each session's frame rate (`max_fps` in
session.created), so with an API key a model can run on several sessions at once ("lanes"). The
relay deals frames out to its lanes in turn, so 2 lanes give twice the rate, each billed at the
model's $/hr. The anonymous tier holds one session, so one model on one lane.

Page -> relay, text:   {"type": "open", "stream": name, "params": {...}, "lanes": n, "token": t}
                       {"type": "close", "stream": name}
Page -> relay, binary: 1 byte stream mask (bit i = MODELS' i-th entry), 4 bytes frame id (uint32 BE), the JPEG.
Relay -> page: JSON with `stream` and `token` (the open it belongs to, so a replaced session's late
results are ignored), and the page's own frame id on results, so ids survive a lane reconnecting
(gateway sessions expire after a few minutes). Status events also carry `lane` and `gen`.

The key: VLMRUN_API_KEY from the environment or the nearest `.env` at or above this folder, else
the anonymous tier. The page can paste one in (GET/POST /key); it is checked with the gateway, kept
in memory, and written to that `.env` only if the page's checkbox is ticked. The key never goes
back to the page, only its last four characters.

Every route but /ca.crt needs the access code printed at startup (`?k=`), so other people on the
same network can't open the page and run models on your API key.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import FileResponse, Response
from starlette.websockets import WebSocketState
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

HERE = Path(__file__).resolve().parent
CERT_DIR = HERE / ".certs"
GATEWAY_WS = os.getenv("VLMRUN_GATEWAY_WS", "wss://gateway.vlm.run/v1/ws")
GATEWAY_HTTP = GATEWAY_WS.replace("wss://", "https://").replace("ws://", "http://").rsplit("/ws", 1)[0]

# The models the page can switch on. To add one: an entry here (its bit is its position) and a card in index.html.
# `params` are the method_params the page may set; anything else it sends is ignored.
# The page's MODELS (index.html) lists the same names in the same order: bit i = i-th entry.
# `params`: what the page may set; a name in `top` goes in session.create itself, the rest in method_params.
MODELS = {
    "sam": {"model": "sam3.1", "method": "segment",
            "method_params": {"prompt": "apple", "mask_format": "png"}, "params": ["prompt"], "top": []},
    "pose": {"model": "vitpose-plus-large", "method": "pose", "method_params": {}, "params": [], "top": []},
    "hands": {"model": "geopavlakos/hamer", "method": "pose", "method_params": {}, "params": [], "top": []},
    "ocr": {"model": "paddleocr/pp-ocrv6", "method": "ocr", "method_params": {}, "params": [], "top": []},
    "det": {"model": "roboflow/rfdetr-large", "method": "detect", "method_params": {}, "params": [], "top": []},
    "seg": {"model": "roboflow/rfdetr-seg-large", "method": "segment",
            "method_params": {"mask_format": "png"}, "params": [], "top": []},
    "cap": {"model": "google/gemma4-e2b-it", "method": None, "method_params": {},
            "session": {"audio": False, "prompt": "Describe what is happening in one short sentence."},
            "params": ["prompt"], "top": ["prompt"]},
}
BITS = {name: 1 << i for i, name in enumerate(MODELS)}
MAX_LANES = 3
MAX_INFLIGHT = 4          # per lane, asked for; session.created says what the gateway grants (anonymous: 1)

WARMUP_POLL_S = 10.0
MIN_SESSION_S = 30.0      # a session that ends sooner than this is an error, not an expiry: don't loop
STATS_EVERY_S = 5.0
CLOSE_WAIT_S = 1.0        # how long a replaced lane gets to say session.close before the socket is dropped
PROMPT_MAX = 200


def lane_count(value: object) -> int:
    """A page's lane request, clamped to what this relay will open."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return 1
    try:
        count = int(value)
    except ValueError:
        return 1
    return max(1, min(MAX_LANES, count))


def client_token(value: object) -> int:
    """The page's id for one open. Late events from the session it replaced carry the old one."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def model_params(allowed: list[str], params: object) -> dict[str, str]:
    """The method_params the page may set. Anything else it sends is ignored."""
    if not isinstance(params, dict):
        return {}
    clean: dict[str, str] = {}
    for key in allowed:
        value = params.get(key)
        if isinstance(value, str) and (value := value.strip()[:PROMPT_MAX]):
            clean[key] = value
    return clean


def open_failure(event: dict) -> str:
    """'retry' when a refused open is worth another try (the model is cold, or the cluster is full).

    A plan's session cap is 'stop': retrying it would spin on the same refusal.
    """
    kind = event.get("error_type")
    if kind in ("model_provisioning_error", "capacity_error"):
        return "retry"
    return "stop"


def transient_close(code: int | None, reason: str) -> bool:
    """A 1013 close the lane should retry. The plan cap uses 1013 too, and retrying it spins."""
    if code != 1013:
        return False
    text = reason.lower()
    return "websocket session" not in text and "at capacity" not in text


# The gateway's anonymous tier: no account needed. It holds 1 session at a time, at 10 fps, and each session
# lasts 2 minutes (the relay reopens it). This is its documented public key, not a secret.
ANON_KEY = "vlmrun"
KEY_RE = re.compile(r"^[A-Za-z0-9._\-]{8,200}$")


def find_env_file() -> Path | None:
    """The nearest `.env` at or above this folder: the one the key is read from, and saved to."""
    for directory in [HERE, *HERE.parents]:
        if (directory / ".env").is_file():
            return directory / ".env"
    return None


def read_env_key(path: Path | None) -> str | None:
    if path is None:
        return None
    for line in path.read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip().removeprefix("export ").strip() == "VLMRUN_API_KEY" and value.strip():
            return value.strip().strip("\"'")
    return None


def load_api_key() -> tuple[str, str]:
    """The key and where it came from: `VLMRUN_API_KEY` in the environment, else the nearest `.env` at or
    above this folder, else the anonymous tier."""
    key = os.getenv("VLMRUN_API_KEY")
    if key and key != ANON_KEY:
        return key, "environment"
    env_file = find_env_file()
    key = read_env_key(env_file)
    if key and key != ANON_KEY:
        return key, "env-file"
    return ANON_KEY, "anonymous"


REPO_ROOT = HERE.parent   # the vision-demos checkout; its .gitignore covers `.env`


def save_target() -> Path:
    """Where a pasted key is saved: the nearest `.env` from this folder up to the repo root, never above it.

    Reading still walks all the way up (one `.env` can serve a whole tree), but writing stops at the repo,
    so a key never lands in some other project's `.env` that may not be gitignored. A `.env` saved at the
    repo root is also the nearest one, so it is the one read next time.
    """
    for directory in [HERE, *HERE.parents]:
        if (directory / ".env").is_file():
            return directory / ".env"
        if directory == REPO_ROOT:
            break
    return REPO_ROOT / ".env"


def git_tracks(path: Path) -> bool:
    """True if *path* sits in a git checkout that would not ignore it. No git, or no checkout: False."""
    try:
        inside = subprocess.run(["git", "-C", str(path.parent), "rev-parse", "--is-inside-work-tree"],
                                capture_output=True, text=True, timeout=5)
        if inside.returncode != 0 or inside.stdout.strip() != "true":
            return False
        ignored = subprocess.run(["git", "-C", str(path.parent), "check-ignore", "-q", path.name],
                                 capture_output=True, timeout=5)
        return ignored.returncode != 0
    except (OSError, subprocess.SubprocessError):
        return False


def save_env_key(key: str) -> Path:
    """Write VLMRUN_API_KEY into save_target() (replacing the line if there is one). Every other line is kept.
    Refuses a file git would commit."""
    path = save_target()
    if git_tracks(path):
        raise OSError(f"{display_path(path)} is not gitignored, so the key was not written to it")
    lines = path.read_text().splitlines() if path.is_file() else []
    out, done = [], False
    for line in lines:
        if line.partition("=")[0].strip().removeprefix("export ").strip() == "VLMRUN_API_KEY":
            if not done:
                out.append(f"VLMRUN_API_KEY={key}")
                done = True
            continue
        out.append(line)
    if not done:
        out.append(f"VLMRUN_API_KEY={key}")
    created = not path.exists()
    path.write_text("\n".join(out) + "\n")
    if created:
        path.chmod(0o600)
    return path


def display_path(path: Path) -> str:
    """A path for the page, relative to this folder (`../.env`), so it doesn't show the home directory."""
    return os.path.relpath(path, HERE)


def check_key(key: str) -> str | None:
    """None if the gateway accepts *key*, else why not."""
    import urllib.error
    import urllib.request
    req = urllib.request.Request(f"{GATEWAY_HTTP}/models", headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=15):
            return None
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return "The gateway rejected that API key."
        return f"Could not check the key: the gateway answered HTTP {exc.code}."
    except OSError as exc:
        return f"Could not reach the gateway to check the key: {exc}"


app = FastAPI(title="real_time")


def allowed(code: str | None) -> bool:
    got = (code or "").encode()
    expect = str(getattr(app.state, "code", "")).encode()
    # compare_digest raises when the lengths differ; a wrong-length code is just a refusal.
    if len(got) != len(expect):
        return False
    return secrets.compare_digest(got, expect)


DENIED = Response("<h3>Wrong or missing access code.</h3><p>Open the full link server.py printed, the one ending in ?k=...</p>",
                  status_code=403, media_type="text/html")


@app.get("/", response_model=None)
async def index(k: str = "") -> Response:
    if not allowed(k):
        return DENIED
    return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/ca.crt")
async def ca_cert() -> Response:
    """The local CA, for a phone that must trust it (iPhone: Settings > General > About > Certificate Trust)."""
    path = CERT_DIR / "ca.crt"
    if not path.is_file():
        return Response("Not serving HTTPS.", status_code=404)
    return Response(path.read_bytes(), media_type="application/x-x509-ca-cert",
                    headers={"Content-Disposition": "attachment; filename=live-vlmrun-ca.crt"})


_catalog: dict = {"at": 0.0, "data": {}}


def _fetch_catalog(key: str) -> dict:
    """Which of MODELS the gateway serves on the realtime socket, with price and readiness."""
    import urllib.request
    req = urllib.request.Request(f"{GATEWAY_HTTP}/models", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        listing = json.load(resp).get("data", [])
    out: dict = {}
    for name, spec in MODELS.items():
        for m in listing:
            names = {m.get("id"), *(m.get("aliases") or []), str(m.get("id", "")).split("/")[-1]}
            if spec["model"] in names and m.get("realtime"):
                out[name] = {"price": m["realtime"].get("usd_per_hour"), "max_fps": m["realtime"].get("max_fps"),
                             "ready": bool(m.get("is_ready", True)), "title": m.get("name")}
                break
    return out


@app.get("/models", response_model=None)
async def models(k: str = "") -> Response:
    """The page's model picker: what the gateway offers on its realtime socket (cached for a minute)."""
    if not allowed(k):
        return DENIED
    if time.monotonic() - _catalog["at"] > 60:
        try:
            _catalog["data"] = await asyncio.to_thread(_fetch_catalog, app.state.api_key)
            _catalog["at"] = time.monotonic()
        except Exception as exc:  # noqa: BLE001 — the page falls back to its built-in list
            return Response(json.dumps({"error": str(exc)[:200], "models": {}}), media_type="application/json")
    return Response(json.dumps({"models": _catalog["data"]}), media_type="application/json")


def key_state() -> dict:
    """What the page shows about the key. Never the key itself: only its last four characters."""
    key, source = app.state.api_key, app.state.key_source
    env_file = find_env_file()
    return {
        "mode": "anonymous" if source == "anonymous" else "key",
        "source": source,
        "hint": None if source == "anonymous" else f"…{key[-4:]}",
        "env_file": display_path(env_file) if source == "env-file" and env_file else None,
        "save_to": display_path(save_target()),
        "can_save": app.state.can_save,
        "sessions": 1 if source == "anonymous" else 5,   # a key: a starting guess; the page reads the real limit from the gateway
    }


@app.get("/info", response_model=None)
async def info(k: str = "") -> Response:
    """What the page draws that isn't a model result: the credit in the corner (--li, --x, --ig)."""
    if not allowed(k):
        return DENIED
    return Response(json.dumps({"credit": app.state.credit}), media_type="application/json")


@app.get("/key", response_model=None)
async def get_key(k: str = "") -> Response:
    if not allowed(k):
        return DENIED
    return Response(json.dumps(key_state()), media_type="application/json")


@app.post("/key", response_model=None)
async def set_key(request: Request, k: str = "") -> Response:
    """The page's key panel: use a pasted key (checked with the gateway first, saved to .env only if the box
    was ticked), or go back to the anonymous tier. Applies from the next Start."""
    if not allowed(k):
        return DENIED
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return Response(json.dumps({"error": "Bad request."}), status_code=400, media_type="application/json")
    if body.get("mode") == "anonymous":
        app.state.api_key, app.state.key_source = ANON_KEY, "anonymous"
    else:
        key = str(body.get("key") or "").strip()
        if not KEY_RE.match(key) or key == ANON_KEY:
            return Response(json.dumps({"error": "That doesn't look like a VLM Run API key."}),
                            status_code=400, media_type="application/json")
        problem = await asyncio.to_thread(check_key, key)
        if problem:
            return Response(json.dumps({"error": problem}), status_code=400, media_type="application/json")
        app.state.api_key, app.state.key_source = key, "pasted"
        if body.get("save") and app.state.can_save:
            try:
                path = await asyncio.to_thread(save_env_key, key)
            except OSError as exc:
                return Response(json.dumps({"error": f"Key works, but saving it failed: {exc}", **key_state()}),
                                status_code=500, media_type="application/json")
            app.state.key_source = "env-file"
            print(f"  API key saved to {path}", flush=True)
    _catalog["at"] = 0.0   # prices and readiness can differ by plan
    print(f"  Using {'the anonymous tier' if app.state.key_source == 'anonymous' else 'your API key'} from the next Start",
          flush=True)
    return Response(json.dumps(key_state()), media_type="application/json")


@app.get("/video", response_model=None)
async def test_video(k: str = "") -> Response:
    """The clip given with --video, played in place of the camera (open the page with ?video)."""
    if not allowed(k):
        return DENIED
    path = getattr(app.state, "video", None)
    if not path:
        return Response("Start the server with --video PATH.", status_code=404)
    return FileResponse(path)


class Lane:
    """One gateway session of a model: its queue of frames and the task that runs it."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[tuple[int, bytes] | None] = asyncio.Queue(maxsize=2)
        self.task: asyncio.Task[None] | None = None
        self.live = False


class Stream:
    """One model, on one or more lanes. Frames are dealt to the live lanes in turn."""

    def __init__(self, name: str, gen: int, lanes: int, token: int) -> None:
        self.name, self.gen, self.token = name, gen, token
        self.lanes = [Lane() for _ in range(lanes)]
        self.turn = 0
        self.results = 0   # for the terminal's fps line
        self.closed = asyncio.Event()

    def put(self, item: tuple[int, bytes]) -> int | None:
        """Queue *item* on the next live lane. The frame id displaced to make room, if one was."""
        live = [lane for lane in self.lanes if lane.live] or self.lanes
        lane = live[self.turn % len(live)]
        self.turn += 1
        dropped: int | None = None
        if lane.queue.full():
            old = lane.queue.get_nowait()
            if isinstance(old, tuple):
                dropped = old[0]
        lane.queue.put_nowait(item)
        return dropped


def _put(queue: asyncio.Queue[tuple[int, bytes] | None], item: tuple[int, bytes] | None) -> None:
    if queue.full():
        queue.get_nowait()
    queue.put_nowait(item)


def _task_error(task: asyncio.Task[None]) -> BaseException | None:
    """An exception that ended *task*, or None if it finished, was cancelled, or is still running."""
    if not task.done() or task.cancelled():
        return None
    with contextlib.suppress(asyncio.CancelledError):
        return task.exception()
    return None


def _unwrap(event: dict) -> dict:
    """A gateway `result` as `{frame, latency_ms, content}`; `content` is the model's payload."""
    message = event["response"]["choices"][0]["message"]["content"]
    if isinstance(message, str):
        content = json.loads(message) if message else {"items": []}
    elif isinstance(message, dict):
        content = message
    else:
        content = {"items": []}
    return {"type": "result", "frame": event.get("frame"), "latency_ms": event.get("latency_ms"), "content": content}


class Session:
    """One browser socket and its gateway sessions."""

    def __init__(self, browser: WebSocket, key: str):
        self.browser = browser
        self.key = key
        self.lock = asyncio.Lock()
        self.streams: dict[str, Stream] = {}
        self.gen = 0
        self.gone = False
        self.commands: dict[str, asyncio.Queue[tuple[str, tuple] | None]] = {}
        self.ops: dict[str, asyncio.Task[None]] = {}
        self.notes: set[asyncio.Task[None]] = set()
        self.stats_task = asyncio.create_task(self.print_stats())

    async def emit(self, event: dict) -> None:
        if self.browser.client_state != WebSocketState.CONNECTED:
            return
        async with self.lock:
            try:
                await self.browser.send_text(json.dumps(event))
            except Exception:  # noqa: BLE001 — the page went away mid-send
                pass

    async def status(self, stream: Stream, lane: int, state: str, **fields) -> None:
        await self.emit({"type": "status", "stream": stream.name, "lane": lane, "gen": stream.gen,
                         "token": stream.token, "state": state, **fields})

    # ── control from the page ────────────────────────────────────────────────

    def open(self, name: object, params: object, lanes: object, token: object) -> None:
        if not isinstance(name, str) or name not in MODELS:
            return
        spec = MODELS[name]
        payload = (model_params(spec["params"], params), lane_count(lanes), client_token(token))
        self._submit(name, ("open", payload))

    def request_close(self, name: object) -> None:
        if isinstance(name, str) and name in MODELS:
            self._submit(name, ("close", ()))

    def _submit(self, name: str, command: tuple[str, tuple]) -> None:
        """Queue *command* for *name*. A newer one replaces one the worker has not started yet.

        Opens and closes run one at a time, off the socket reader, so a prompt change waits until
        the old lanes have released their gateway sessions before the new ones take them. The page's
        frames keep flowing to every other model while that happens.
        """
        if self.gone:
            return
        queue = self.commands.get(name)
        worker = self.ops.get(name)
        if queue is None or worker is None or worker.done():
            if worker is not None and worker.done() and not worker.cancelled():
                with contextlib.suppress(asyncio.CancelledError):
                    if (err := worker.exception()) is not None:
                        print(f"  {name}: control task stopped: {err}", flush=True)
            if queue is None:
                queue = asyncio.Queue()
                self.commands[name] = queue
            self.ops[name] = asyncio.create_task(self._drive(name, queue), name=f"drive-{name}")
        pending: list[tuple[str, tuple] | None] = []
        while True:
            try:
                pending.append(queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        if any(item is None for item in pending):   # shutdown won the race
            queue.put_nowait(None)
            return
        queue.put_nowait(command)

    async def _drive(self, name: str, queue: asyncio.Queue[tuple[str, tuple] | None]) -> None:
        try:
            while True:
                command = await queue.get()
                if command is None:
                    await self.close(name)
                    return
                kind, payload = command
                await self.close(name)
                if kind == "close" or not queue.empty():
                    # A newer open or close is already waiting: don't take sessions we'd drop.
                    continue
                params, lanes, token = payload
                self._start(name, params, lanes, token)
        except asyncio.CancelledError:
            await self.close(name)
            raise

    def _start(self, name: str, params: dict[str, str], lanes: int, token: int) -> None:
        spec = MODELS[name]
        top = {k: v for k, v in params.items() if k in spec["top"]}
        inner = {k: v for k, v in params.items() if k not in spec["top"]}
        config = {"model": spec["model"], "max_inflight": MAX_INFLIGHT, **spec.get("session", {}), **top}
        if spec["method"]:
            config["method"] = spec["method"]
            config["method_params"] = {**spec["method_params"], **inner}
        self.gen += 1
        stream = Stream(name, self.gen, lanes, token)
        self.streams[name] = stream
        for i, lane in enumerate(stream.lanes):
            lane.task = asyncio.create_task(self.run(stream, i, config), name=f"{name}-{i}")

    async def close(self, name: str) -> None:
        """Drop *name*'s lanes. Each gets a moment to send session.close; the socket closes either way."""
        stream = self.streams.pop(name, None)
        if stream is None:
            return
        stream.closed.set()
        tasks = [lane.task for lane in stream.lanes if lane.task is not None]
        for lane in stream.lanes:
            _put(lane.queue, None)
        if not tasks:
            return
        try:
            await asyncio.wait(tasks, timeout=CLOSE_WAIT_S)
        except asyncio.CancelledError:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def frame(self, data: bytes) -> None:
        if len(data) < 6:
            return
        mask, frame_id = data[0], struct.unpack(">I", data[1:5])[0]
        jpeg = data[5:]
        for name, stream in self.streams.items():
            if mask & BITS[name]:
                dropped = stream.put((frame_id, jpeg))
                if dropped is not None:
                    # The page counted this frame in flight. Tell it, or the lane looks busy and slows down.
                    self._notify({"type": "frame.dropped", "stream": name, "frame": dropped,
                                  "token": stream.token, "reason": "relay"})

    def _notify(self, event: dict) -> None:
        task = asyncio.create_task(self.emit(event))
        self.notes.add(task)
        task.add_done_callback(self.notes.discard)

    async def shutdown(self) -> None:
        self.gone = True
        self.stats_task.cancel()
        for queue in self.commands.values():
            while True:
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            queue.put_nowait(None)
        tasks = [*self.ops.values(), self.stats_task]
        _, pending = await asyncio.wait(tasks, timeout=CLOSE_WAIT_S + 0.5)
        for task in pending:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for task in list(self.notes):
            task.cancel()
        await asyncio.gather(*self.notes, return_exceptions=True)
        for name in list(self.streams):
            await self.close(name)

    async def print_stats(self) -> None:
        """One line in the terminal every few seconds: each running model's results per second."""
        while True:
            await asyncio.sleep(STATS_EVERY_S)
            parts = []
            for stream in self.streams.values():
                live = sum(lane.live for lane in stream.lanes)
                parts.append(f"{stream.name} {stream.results / STATS_EVERY_S:5.1f} fps ({live}/{len(stream.lanes)} lanes)")
                stream.results = 0
            if parts:
                print("  " + "   ".join(parts), flush=True)

    # ── one gateway session (a lane), reconnected as needed ──────────────────

    async def run(self, stream: Stream, i: int, config: dict) -> None:
        lane = stream.lanes[i]
        opening = json.dumps({"type": "session.create", **config})
        headers = {"Authorization": f"Bearer {self.key}"}
        current = lambda: not stream.closed.is_set() and self.streams.get(stream.name) is stream  # noqa: E731
        try:
            while current():
                await self.status(stream, i, "connecting")
                started = time.monotonic()
                retry = False
                stop = False
                opened: dict | str | None = None
                try:
                    async with connect(GATEWAY_WS, additional_headers=headers, max_size=None,
                                       compression=None, open_timeout=20) as upstream:
                        opened = await self._handshake(stream, i, upstream, opening)
                        if opened == "retry":
                            retry = True
                        elif opened == "stop":
                            stop = True   # refused for good; a close frame on the way out must not reconnect it
                        elif isinstance(opened, dict) and current():
                            lane.live = True
                            await self.status(stream, i, "live", session=opened)
                            ids: dict[int, int] = {}
                            sender = asyncio.create_task(self._send(lane.queue, upstream, ids))
                            receiver = asyncio.create_task(self._receive(stream, upstream, ids))
                            # Leave the socket before deciding. Its close can raise, and a return
                            # inside the `async with` would be lost if that close raises.
                            if await self._session_ended(sender, receiver, stream):
                                stop = True
                except ConnectionClosed as exc:
                    established = lane.live
                    lane.live = False
                    if stop or not current():
                        return
                    if retry:
                        continue
                    reason = (exc.rcvd.reason if exc.rcvd else "") or str(exc)
                    code = exc.rcvd.code if exc.rcvd else None
                    plan_cap = "websocket session" in reason.lower() or "at capacity" in reason.lower()
                    if code == 1008 or plan_cap:
                        await self._fail(stream, i, reason or "gateway closed the socket")
                        return
                    # Never got a session, a 1013 "try again", or the TCP connection dropped: open another.
                    # A session that dies in its first few seconds, cleanly, is a refusal — stop.
                    if not established or transient_close(code, reason) or code in (None, 1006, 1011):
                        match = re.search(r"(\d+) s", reason)
                        await self.status(stream, i, "warming", message=reason or "reconnecting",
                                          retry_in=int(match.group(1)) if match else None)
                        await self._pause(stream, WARMUP_POLL_S)
                        continue
                    if time.monotonic() - started < MIN_SESSION_S:
                        await self._fail(stream, i, reason or "gateway closed the socket")
                        return
                    # Most likely the 10-minute session limit: open a fresh one.
                    await self.status(stream, i, "renewing", message=reason or "session ended")
                    continue
                except InvalidStatus as exc:
                    code = exc.response.status_code
                    message = f"gateway refused the upgrade: HTTP {code}"
                    if code in (502, 503, 504) and current():
                        await self.status(stream, i, "warming", message=message)
                        await self._pause(stream, WARMUP_POLL_S)
                        continue
                    await self._fail(stream, i, message)
                    return
                except (OSError, TimeoutError) as exc:
                    if not current():
                        return
                    # A Wi-Fi blip. The page keeps the model switched on, so try again.
                    await self.status(stream, i, "warming", message=f"cannot reach the gateway: {exc}")
                    await self._pause(stream, WARMUP_POLL_S)
                    continue
                except Exception as exc:  # noqa: BLE001 — a dead lane should say why, not vanish
                    if not current():
                        return
                    await self._fail(stream, i, f"lane stopped: {exc}")
                    return
                if stop or not current():
                    return
                if retry:
                    continue
                if not isinstance(opened, dict):
                    return
                lane.live = False
                if time.monotonic() - started < MIN_SESSION_S:
                    await self._fail(stream, i, "session closed by the gateway")
                    return
                await self.status(stream, i, "renewing", message="session ended")
        except asyncio.CancelledError:
            raise
        finally:
            lane.live = False
            await self.status(stream, i, "idle")

    async def _fail(self, stream: Stream, lane: int, message: str) -> None:
        print(f"  {stream.name} lane {lane}: {message}", flush=True)
        await self.status(stream, lane, "error", message=message[:500])

    async def _pause(self, stream: Stream, seconds: float) -> None:
        """Wait *seconds*, or until the page closes *stream*, whichever comes first."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stream.closed.wait(), timeout=seconds)

    async def _handshake(self, stream: Stream, i: int, upstream, opening: str) -> dict | str | None:
        """Send session.create and wait for session.created.

        A cold model holds the socket and sends session.status for a while first (the gateway waits
        up to a few minutes). Treating that first message as a failure used to drop the lane.
        Returns ``"retry"`` when the lane should open a fresh socket, ``"stop"`` when the open was
        refused for good, and None when the page closed the stream.
        """
        await upstream.send(opening)
        while not stream.closed.is_set():
            event = await self._next(upstream, stream)
            if event is None:
                if stream.closed.is_set():
                    return None
                continue
            kind = event.get("type")
            if kind == "session.created":
                return event
            if kind == "session.status":
                waited = event.get("waited_s")
                detail = f" ({waited:.0f}s)" if isinstance(waited, (int, float)) else ""
                await self.status(stream, i, "warming", message=f"Model is starting up{detail}.")
                continue
            if kind != "error":
                await self._fail(stream, i, str(event.get("message") or "unexpected reply to session.create")[:500])
                return "stop"
            message = str(event.get("message") or "gateway refused the session")
            retry = event.get("retry_after")
            retry_in = int(retry) if isinstance(retry, (int, float)) and not isinstance(retry, bool) else None
            if open_failure(event) == "retry" and not stream.closed.is_set():
                await self.status(stream, i, "warming", message=message[:500], retry_in=retry_in)
                await self._pause(stream, WARMUP_POLL_S)
                return None if stream.closed.is_set() else "retry"
            await self._fail(stream, i, message)
            return "stop"
        return None

    async def _next(self, upstream, stream: Stream) -> dict | None:
        """The next JSON event, or None if the page closed *stream* first."""
        incoming = asyncio.create_task(upstream.recv())
        closed = asyncio.create_task(stream.closed.wait())
        try:
            done, _pending = await asyncio.wait({incoming, closed}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            incoming.cancel()
            closed.cancel()
            raise
        if incoming not in done:
            incoming.cancel()
            with contextlib.suppress(asyncio.CancelledError, ConnectionClosed):
                await incoming
            return None
        closed.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await closed
        raw = incoming.result()
        if not isinstance(raw, str):
            return None
        try:
            event = json.loads(raw)
        except ValueError:
            return None
        return event if isinstance(event, dict) else None

    async def _session_ended(self, sender: asyncio.Task[None], receiver: asyncio.Task[None], stream: Stream) -> bool:
        """True if the lane should stop. False if the gateway session ended and the lane should reconnect.

        A close that happens while sending used to look like the page hanging up, so the lane went
        idle instead of renewing. Both tasks' exceptions are retrieved either way.
        """
        try:
            done, pending = await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            sender.cancel()
            receiver.cancel()
            await asyncio.gather(sender, receiver, return_exceptions=True)
            raise
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        send_error, recv_error = _task_error(sender), _task_error(receiver)
        if stream.closed.is_set() or (sender in done and send_error is None and not sender.cancelled()):
            return True
        error = send_error or recv_error
        if error is not None:
            raise error
        return False

    @staticmethod
    async def _send(queue: asyncio.Queue[tuple[int, bytes] | None], upstream, ids: dict[int, int]) -> None:
        count = 0
        while True:
            item = await queue.get()
            if item is None:
                with contextlib.suppress(ConnectionClosed):
                    await upstream.send(json.dumps({"type": "session.close"}))
                    await asyncio.sleep(0.3)
                return
            frame_id, jpeg = item
            count += 1
            ids[count] = frame_id   # the gateway counts frames from 1, per session
            if len(ids) > 64:        # a result that never came back should not pin its id forever
                ids.pop(next(iter(ids)))
            await upstream.send(jpeg)

    async def _receive(self, stream: Stream, upstream, ids: dict[int, int]) -> None:
        async for raw in upstream:
            if not isinstance(raw, str):
                continue
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "session.stats":
                continue
            if kind == "realtime.delta.v1alpha":
                # newer gateway: the model's payload sits in `content`, frames count from 0 (`frame_id`)
                if not isinstance(event.get("frame_id"), int) or not isinstance(event.get("content"), dict):
                    continue
                event = {"type": "result", "frame": ids.pop(event["frame_id"] + 1, None),
                         "latency_ms": event.get("latency_ms"), "content": event["content"]}
                stream.results += 1
                event["stream"] = stream.name
                event["token"] = stream.token
                await self.emit(event)
                continue
            if kind in {"result", "frame.dropped", "error"} and isinstance(event.get("frame"), int):
                event["frame"] = ids.pop(event["frame"], None)
            if kind == "result":
                stream.results += 1
                try:
                    event = _unwrap(event)
                except (KeyError, IndexError, TypeError, ValueError) as exc:
                    event = {"type": "error", "message": f"unreadable result: {exc}", "frame": event.get("frame")}
            event["stream"] = stream.name
            event["token"] = stream.token
            await self.emit(event)


@app.websocket("/ws")
async def relay(browser: WebSocket) -> None:
    if not allowed(browser.query_params.get("k")):
        await browser.close(code=1008)   # refused before the upgrade: the browser sees a failed connection
        return
    await browser.accept()
    session = Session(browser, app.state.api_key)
    try:
        while True:
            message = await browser.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                session.frame(message["bytes"])
            elif message.get("text"):
                try:
                    command = json.loads(message["text"])
                except ValueError:
                    continue
                if not isinstance(command, dict):
                    continue
                if command.get("type") == "open":
                    session.open(command.get("stream"), command.get("params"), command.get("lanes"), command.get("token"))
                elif command.get("type") == "close":
                    session.request_close(command.get("stream"))
    except Exception:  # noqa: BLE001 — any receive failure means the page is gone
        pass
    finally:
        await session.shutdown()


# ── HTTPS, so a phone browser may use its camera ─────────────────────────────

def lan_addresses() -> list[str]:
    """Addresses a phone on the same network can reach: IPv4 first, then IPv6.

    Some phone hotspots hand out IPv6 only. macOS then shows a stand-in IPv4 address, 192.0.0.2 (464XLAT),
    that no other device can reach, so it is left out and the IPv6 addresses are what the phone uses.
    """
    v4: set[str] = set()
    v6: set[str] = set()
    try:
        out = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=5).stdout
        v4.update(re.findall(r"inet (\d+\.\d+\.\d+\.\d+)", out))
        v6.update(a.split("%")[0] for a in re.findall(r"inet6 ([0-9a-fA-F:%a-z0-9]+)", out))
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        v4.update(info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass

    def usable(a: str) -> bool:
        try:
            ip = ipaddress.ip_address(a)
        except ValueError:
            return False
        return not (ip.is_loopback or ip.is_link_local or ip.is_unspecified or a.startswith("192.0.0."))

    return sorted(a for a in v4 if usable(a)) + sorted(a for a in v6 if usable(a))


def listen_all(port: int) -> list[socket.socket]:
    """One listening socket for IPv4 and one for IPv6 on *port*."""
    sockets = []
    for family, address in ((socket.AF_INET, "0.0.0.0"), (socket.AF_INET6, "::")):
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if family == socket.AF_INET6:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        try:
            sock.bind((address, port))
        except OSError as exc:
            sock.close()
            if family == socket.AF_INET:
                raise SystemExit(f"Port {port} is in use: is another server.py still running? ({exc})")
            continue   # no IPv6 on this Mac: IPv4 alone
        sock.listen(128)
        sock.set_inheritable(True)
        sockets.append(sock)
    return sockets


def url_host(address: str) -> str:
    return f"[{address}]" if ":" in address else address


def make_certs(addresses: list[str]) -> tuple[Path, Path]:
    """A local CA (kept, so a phone trusts it once) and a server cert for *addresses* (remade each run)."""
    openssl = shutil.which("openssl")
    if not openssl:
        raise SystemExit("--https needs openssl on the PATH.")
    CERT_DIR.mkdir(exist_ok=True)
    ca_key, ca_crt = CERT_DIR / "ca.key", CERT_DIR / "ca.crt"
    key, csr, crt, ext = (CERT_DIR / n for n in ("server.key", "server.csr", "server.crt", "server.ext"))

    def run(*args: str) -> None:
        subprocess.run([openssl, *args], check=True, capture_output=True)

    if not (ca_key.is_file() and ca_crt.is_file()):
        run("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(ca_key), "-out", str(ca_crt),
            "-days", "825", "-subj", "/CN=Live VLM Run Local CA",
            "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign,cRLSign")
    names = ["DNS:localhost", "IP:127.0.0.1", *(f"IP:{a}" for a in addresses)]
    ext.write_text("basicConstraints=CA:FALSE\nkeyUsage=digitalSignature,keyEncipherment\n"
                   f"extendedKeyUsage=serverAuth\nsubjectAltName={','.join(names)}\n")
    run("req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(csr),
        "-subj", "/CN=live-vlmrun")
    # 825 days is the longest an iPhone accepts for a server cert.
    run("x509", "-req", "-in", str(csr), "-CA", str(ca_crt), "-CAkey", str(ca_key), "-CAcreateserial",
        "-out", str(crt), "-days", "825", "-sha256", "-extfile", str(ext))
    return key, crt


def print_qr(url: str) -> None:
    try:
        import qrcode
    except ImportError:
        return
    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    qr.print_ascii(invert=True)


def start_tunnel(port: int, scheme: str, code: str) -> subprocess.Popen | None:
    """A Cloudflare quick tunnel: a public https URL to this relay, no account needed."""
    exe = shutil.which("cloudflared")
    if not exe:
        print("  --tunnel needs cloudflared:  brew install cloudflared\n")
        return None
    args = [exe, "tunnel", "--no-autoupdate", "--url", f"{scheme}://127.0.0.1:{port}"]
    if scheme == "https":
        args.insert(2, "--no-tls-verify")
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

    def watch() -> None:
        for line in proc.stderr:
            match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if match:
                url = f"{match.group(0)}/?k={code}"
                print(f"\n  Tunnel (any network)  ->  {url}\n")
                print_qr(url)
                sys.stdout.flush()

    import threading
    threading.Thread(target=watch, daemon=True).start()
    return proc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default=None, help="default 127.0.0.1, or every interface (IPv4 and IPv6) with --https")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--https", action="store_true",
                        help="serve HTTPS on every network interface, for a phone on the same network or hotspot")
    parser.add_argument("--tunnel", action="store_true",
                        help="also open a Cloudflare quick tunnel (public https URL); needs cloudflared")
    parser.add_argument("--video", type=Path, default=None,
                        help="a recorded clip (H.264 mp4) to play instead of the camera: open the page with ?video")
    parser.add_argument("--code", default=None,
                        help="access code for the link (default: a new random one each run)")
    credit = parser.add_argument_group(
        "credit", "one line in the video's bottom-right corner, drawn by the page (never sent to the models)")
    credit.add_argument("--li", metavar="TEXT", help='LinkedIn, e.g. "Jeremy Park, PhD"')
    credit.add_argument("--x", metavar="HANDLE", help="X handle, e.g. @jeremyparkphd")
    credit.add_argument("--ig", metavar="HANDLE", help="Instagram handle")
    args = parser.parse_args()
    at = lambda handle: handle if handle.startswith("@") else f"@{handle}"  # noqa: E731
    app.state.credit = [[label, value.strip()] for label, value in
                        (("LI", args.li or ""), ("X", at(args.x) if args.x else ""), ("IG", at(args.ig) if args.ig else ""))
                        if value.strip()]
    app.state.code = args.code or secrets.token_urlsafe(9)
    q = f"?k={app.state.code}"
    if args.video and not args.video.is_file():
        raise SystemExit(f"No such clip: {args.video}")
    app.state.video = args.video.resolve() if args.video else None
    host = args.host or ("::" if args.https else "127.0.0.1")   # "::" = every interface, IPv4 and IPv6
    app.state.api_key, app.state.key_source = load_api_key()
    # Only a page served to this machine may write the key into a file on it.
    app.state.can_save = not (args.https or args.tunnel)

    ssl = {}
    scheme = "https" if args.https else "http"
    print(f"\n  Live VLM Run hub ->  {scheme}://127.0.0.1:{args.port}/{q}")
    if args.https:
        addresses = lan_addresses()
        key, crt = make_certs(addresses)
        ssl = {"ssl_keyfile": str(key), "ssl_certfile": str(crt)}
        for address in addresses:
            print(f"  On your phone    ->  https://{url_host(address)}:{args.port}/{q}")
        if not addresses:
            print("  No network address a phone could reach. Is the Mac on Wi-Fi or the phone's hotspot?")
        if addresses and ":" in addresses[0]:
            print("  This network is IPv6 only (common on phone hotspots): use the [....] address above.")
        if addresses:
            print()
            print_qr(f"https://{url_host(addresses[0])}:{args.port}/{q}")
        print("  The phone warns about the certificate once: Advanced > Proceed.")
        print(f"  If the camera starts but the models never connect (iPhone), install https://<ip>:{args.port}/ca.crt")
        print("  and trust it under Settings > General > About > Certificate Trust Settings.")
    if args.video:
        print(f"  Recorded clip    ->  {scheme}://127.0.0.1:{args.port}/{q}&video   ({args.video.name})")
    print(f"  gateway          ->  {GATEWAY_WS}")
    if app.state.key_source == "anonymous":
        print("  API key          ->  none: the free anonymous tier (1 session at a time, 10 fps).")
        print("                      Add one in the page, or set VLMRUN_API_KEY in a .env (see ../.env.example).")
    else:
        where = "VLMRUN_API_KEY in the environment" if app.state.key_source == "environment" else display_path(find_env_file())
        print(f"  API key          ->  …{app.state.api_key[-4:]} from {where}")
        print("  Anyone with the full link (it ends in ?k=...) can use your API key. Don't share it.")
    print()
    tunnel = start_tunnel(args.port, scheme, app.state.code) if args.tunnel else None
    try:
        if host == "::":
            # Every interface, IPv4 and IPv6: some phone hotspots give the Mac IPv6 only.
            config = uvicorn.Config(app, port=args.port, log_level="warning", **ssl)
            uvicorn.Server(config).run(sockets=listen_all(args.port))
        else:
            uvicorn.run(app, host=host, port=args.port, log_level="warning", **ssl)
    finally:
        if tunnel:
            tunnel.terminate()


if __name__ == "__main__":
    main()
