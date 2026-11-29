"""Real-time test harness: drive live calls through the running console and measure latency.

Connects to /ws/live like a client would, replays stored calls at 1x speed (text or
audio mode), optionally with packet loss / jitter / satellite delay, and records:
time to first text, time to position, time to alert, field flip-flops, real-time
factor. Several calls can run concurrently to load-test the server.

    uvicorn mdi.api:app --port 8000          (in another terminal)
    python scripts/test_realtime.py --calls 5 --concurrency 5 --mode text
    python scripts/test_realtime.py --calls 2 --mode audio --loss 0.1 --jitter-ms 80 --delay-ms 500
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
import urllib.request
from pathlib import Path

import websockets


def _wait_ready(base: str, timeout_s: float = 120) -> None:
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(f"http://{base}/api/health", timeout=5)
            return
        except Exception:
            if time.time() - t0 > timeout_s:
                raise SystemExit(f"server at {base} not reachable")
            time.sleep(2)


def _login(base: str, user: str, password: str) -> str:
    _wait_ready(base)
    req = urllib.request.Request(f"http://{base}/api/auth/login", method="POST",
                                 data=json.dumps({"username": user, "password": password}).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read())["token"]


def _get(base: str, path: str):
    return json.loads(urllib.request.urlopen(f"http://{base}{path}").read())


async def run_call(base: str, token: str, call_id: str, args) -> dict:
    url = (f"ws://{base}/ws/live?call_id={call_id}&mode={args.mode}&speed={args.speed}"
           f"&loss={args.loss}&jitter_ms={args.jitter_ms}&delay_ms={args.delay_ms}")
    t0, events, out = time.perf_counter(), 0, {"call_id": call_id}
    async with websockets.connect(url, max_size=2**22) as ws:
        await ws.send(json.dumps({"token": token}))
        async for raw in ws:
            ev = json.loads(raw)
            events += 1
            if ev["type"] == "error":
                out["error"] = ev["message"]
                break
            if ev["type"] == "done":
                out.update(ev["metrics"])
                break
    out["events"], out["wall_s"] = events, round(time.perf_counter() - t0, 2)
    return out


def _pct(xs: list[float], q: float) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 2) if xs else None


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="localhost:8000")
    ap.add_argument("--user", default="op.mumbai")
    ap.add_argument("--password", default=os.environ.get("MDI_DEMO_PASSWORD"),
                    help="defaults to the demo password in data/seed_users.json")
    ap.add_argument("--calls", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--mode", choices=["text", "audio"], default="text")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--loss", type=float, default=0.0)
    ap.add_argument("--jitter-ms", type=float, default=0.0)
    ap.add_argument("--delay-ms", type=float, default=0.0)
    ap.add_argument("--out", type=Path, default=Path("reports/realtime.json"))
    args = ap.parse_args()
    if not args.password:
        seed = json.loads(Path("data/seed_users.json").read_text(encoding="utf-8"))["users"]
        args.password = next(u["password"] for u in seed if u["username"] == args.user)
    token = _login(args.base, args.user, args.password)
    ids = [c["id"] for c in _get(args.base, f"/api/calls?audio_only={'true' if args.mode == 'audio' else 'false'}&limit=200")]
    ids = ids[: args.calls]
    sem = asyncio.Semaphore(args.concurrency)

    async def one(cid):
        async with sem:
            return await run_call(args.base, token, cid, args)

    t0 = time.perf_counter()
    results = await asyncio.gather(*(one(c) for c in ids))
    ok = [r for r in results if "error" not in r]
    summary = {
        "config": {k: getattr(args, k) for k in ("mode", "speed", "loss", "jitter_ms", "delay_ms", "concurrency")},
        "calls": len(results), "errors": len(results) - len(ok), "wall_s": round(time.perf_counter() - t0, 1),
    }
    for key in ("time_to_first_text_s", "time_to_position_s", "time_to_alert_s", "real_time_factor"):
        xs = [r.get(key) for r in ok]
        summary[key] = {"p50": _pct(xs, 0.5), "p95": _pct(xs, 0.95), "missing": sum(x is None for x in xs)}
    flips = [sum(r.get("field_flip_flops", {}).values()) for r in ok]
    summary["flip_flops_per_call"] = round(statistics.mean(flips), 2) if flips else None
    summary["per_call"] = results
    args.out.parent.mkdir(parents=True, exist_ok=True)
    runs = json.loads(args.out.read_text()) if args.out.exists() else []
    runs = [r for r in runs if r.get("config") != summary["config"]] + [summary]
    args.out.write_text(json.dumps(runs, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_call"}, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
