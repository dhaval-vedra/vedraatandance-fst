"""
Vedra AI V6.2 - Auto-Scaling Load Balancer (load_balancer.py)

Architecture:
  - Entry point: port 8000 (configurable via LB_PORT env var)
  - Workers:     ports 8001, 8002, 8003, 8004 (internal, managed automatically)
  - Strategy:    Round-robin traffic distribution
  - Auto-scale:  Adds workers when RPS > SCALE_UP_RPS_THRESHOLD
                 Removes workers when RPS < SCALE_DOWN_RPS_THRESHOLD
"""

import asyncio
import aiohttp
from aiohttp import web
import subprocess
import sys
import os
import time
import logging
from collections import deque

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [LB] %(levelname)s - %(message)s",
)
logger = logging.getLogger("VedraLoadBalancer")

# ─── Configuration (override via env vars) ────────────────────────────────────
LB_ENTRY_PORT        = int(os.environ.get("LB_PORT", 8000))
BASE_WORKER_PORT     = int(os.environ.get("LB_BASE_WORKER_PORT", 8001))
MIN_WORKERS          = int(os.environ.get("LB_MIN_WORKERS", 1))
MAX_WORKERS          = int(os.environ.get("LB_MAX_WORKERS", 4))
SCALE_UP_RPS         = float(os.environ.get("LB_SCALE_UP_RPS", 10.0))
SCALE_DOWN_RPS       = float(os.environ.get("LB_SCALE_DOWN_RPS", 3.0))
CHECK_INTERVAL_SECS  = float(os.environ.get("LB_CHECK_INTERVAL", 10.0))
WORKER_STARTUP_WAIT  = float(os.environ.get("LB_WORKER_STARTUP_WAIT", 4.0))
RPS_WINDOW_SECS      = 10.0
#WORKER_SCRIPT        = os.environ.get("LB_WORKER_SCRIPT", "v6_2_fapi_secure.py")
WORKER_SCRIPT = r"C:\Users\gamet\Desktop\vedra-ai-v6.2\vedra-ai-v6.2\v6_2_fapi_secure.py"

PROXY_TIMEOUT_SECS   = float(os.environ.get("LB_PROXY_TIMEOUT", 120.0))


# ─── Worker Manager ───────────────────────────────────────────────────────────

class WorkerManager:
    """Manages a pool of FastAPI worker subprocesses with round-robin routing."""

    def __init__(self):
        # Initialize a dictionary to store worker processes with their IDs as keys
        self.workers: dict[int, subprocess.Popen] = {}
        self._rr_index: int = 0
        self._req_times: deque = deque()
        self._scale_lock = asyncio.Lock()

    # ── RPS tracking ─────────────────────────────────────────────────────────

    def record_request(self):

        """Record the current time when a request is made.
        
        This method captures the monotonic time of a request and stores it in 
        the _req_times list. Monotonic time is used because it only goes forward 
        and is not affected by system time changes.
        """
        self._req_times.append(time.monotonic())  # Append current monotonic time to request times list

    def get_rps(self) -> float:
        cutoff = time.monotonic() - RPS_WINDOW_SECS
        while self._req_times and self._req_times[0] < cutoff:
            self._req_times.popleft()
        return len(self._req_times) / RPS_WINDOW_SECS

    # ── Port selection ────────────────────────────────────────────────────────

    @property
    def active_ports(self) -> list:
        return sorted(self.workers.keys())

    def next_port(self) -> int | None:
        ports = self.active_ports
        if not ports:
            return None
        port = ports[self._rr_index % len(ports)]
        self._rr_index += 1
        return port

    # ── Worker lifecycle ─────────────────────────────────────────────────────

    async def start_worker(self, port: int):
        if port in self.workers:
            logger.warning(f"Worker on port {port} already running — skipped")
            return
        env = os.environ.copy()
        env["VEDRA_WORKER_PORT"]      = str(port)
        env["VEDRA_SECURE_ENCRYPT_DB"] = env.get("VEDRA_SECURE_ENCRYPT_DB", "false")
        try:
            proc = subprocess.Popen(
                [sys.executable, "-u", WORKER_SCRIPT],
                env=env,
            )
            self.workers[port] = proc
            logger.info(f"🟢 Worker started → port {port} (PID {proc.pid})")
            await asyncio.sleep(WORKER_STARTUP_WAIT)
        except Exception as e:
            logger.error(f"❌ Failed to start worker on port {port}: {e}")

    def stop_worker(self, port: int):
        proc = self.workers.pop(port, None)
        if proc:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            except Exception:
                pass
            logger.info(f"🔴 Worker on port {port} stopped")

    def cleanup_dead_workers(self):
        dead = [p for p, proc in self.workers.items() if proc.poll() is not None]
        for port in dead:
            logger.warning(f"⚠️  Worker on port {port} died unexpectedly — removing")
            self.workers.pop(port, None)
        return dead

    def shutdown_all(self):
        for port in list(self.workers.keys()):
            self.stop_worker(port)


# ─── Global manager instance ──────────────────────────────────────────────────
manager = WorkerManager()


# ─── Reverse Proxy ────────────────────────────────────────────────────────────

async def proxy_handler(request: web.Request) -> web.Response:
    manager.record_request()
    port = manager.next_port()
    if port is None:
        return web.Response(status=503, text="No workers available — try again shortly")

    target_url = f"http://127.0.0.1:{port}{request.path_qs}"
    skip_headers = {"host", "content-length", "transfer-encoding", "connection"}

    try:
        connector = aiohttp.TCPConnector(limit=0)
        timeout   = aiohttp.ClientTimeout(total=PROXY_TIMEOUT_SECS)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            body = await request.read()
            fwd_headers = {
                k: v for k, v in request.headers.items()
                if k.lower() not in skip_headers
            }
            fwd_headers["X-Forwarded-For"] = request.remote or "unknown"
            fwd_headers["X-Worker-Port"]   = str(port)

            async with session.request(
                method=request.method,
                url=target_url,
                headers=fwd_headers,
                data=body,
                allow_redirects=False,
            ) as resp:
                content = await resp.read()
                resp_headers = {
                    k: v for k, v in resp.headers.items()
                    if k.lower() not in {"transfer-encoding", "content-encoding", "connection"}
                }
                return web.Response(
                    status=resp.status,
                    headers=resp_headers,
                    body=content,
                )

    except aiohttp.ClientConnectorError:
        logger.warning(f"Worker on port {port} unreachable — marking for removal")
        manager.stop_worker(port)
        return web.Response(status=502, text="Worker connection refused — please retry")
    except asyncio.TimeoutError:
        return web.Response(status=504, text="Worker timed out — request took too long")
    except Exception as e:
        logger.error(f"Proxy error (port={port}): {e}")
        return web.Response(status=500, text=f"Internal proxy error: {e}")


# ─── Auto-Scaler ──────────────────────────────────────────────────────────────

async def auto_scaler():
    """Background task: monitor RPS and scale workers up/down."""
    while True:
        await asyncio.sleep(CHECK_INTERVAL_SECS)

        async with manager._scale_lock:
            manager.cleanup_dead_workers()
            current = len(manager.workers)
            rps     = manager.get_rps()

            logger.info(
                f"📊 RPS={rps:.2f} | Workers={current} | Ports={manager.active_ports}"
            )

            if rps > SCALE_UP_RPS and current < MAX_WORKERS:
                new_port = BASE_WORKER_PORT + current
                logger.info(f"⬆️  Scale UP  → {current + 1} workers  (RPS={rps:.2f} > {SCALE_UP_RPS})")
                await manager.start_worker(new_port)

            elif rps < SCALE_DOWN_RPS and current > MIN_WORKERS:
                port_to_stop = manager.active_ports[-1]
                logger.info(f"⬇️  Scale DOWN → {current - 1} workers  (RPS={rps:.2f} < {SCALE_DOWN_RPS})")
                manager.stop_worker(port_to_stop)


# ─── Status endpoint ──────────────────────────────────────────────────────────

async def lb_status(request: web.Request) -> web.Response:
    import json
    data = {
        "load_balancer": "Vedra AI V6.2",
        "entry_port": LB_ENTRY_PORT,
        "active_workers": manager.active_ports,
        "worker_count": len(manager.workers),
        "current_rps": round(manager.get_rps(), 2),
        "scale_up_threshold_rps": SCALE_UP_RPS,
        "scale_down_threshold_rps": SCALE_DOWN_RPS,
        "min_workers": MIN_WORKERS,
        "max_workers": MAX_WORKERS,
    }
    return web.Response(
        text=json.dumps(data, indent=2),
        content_type="application/json",
    )


# ─── Main ─────────────────────────────────────────────────────────────────────

async def main():
    logger.info("=" * 60)
    logger.info("  Vedra AI V6.2 — Auto-Scaling Load Balancer")
    logger.info("=" * 60)
    logger.info(f"  Entry port  : {LB_ENTRY_PORT}")
    logger.info(f"  Worker ports: {BASE_WORKER_PORT}–{BASE_WORKER_PORT + MAX_WORKERS - 1}")
    logger.info(f"  Scale UP  @ >{SCALE_UP_RPS} RPS  |  Scale DOWN @ <{SCALE_DOWN_RPS} RPS")
    logger.info(f"  Min workers : {MIN_WORKERS}  |  Max workers: {MAX_WORKERS}")
    logger.info("=" * 60)

    async with manager._scale_lock:
        for i in range(MIN_WORKERS):
            port = BASE_WORKER_PORT + i
            await manager.start_worker(port)

    asyncio.create_task(auto_scaler())

    app = web.Application()
    app.router.add_route("GET",    "/__lb_status", lb_status)
    app.router.add_route("*", "/{path_info:.*}", proxy_handler)

    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", LB_ENTRY_PORT)
    await site.start()

    logger.info(f"✅ Load Balancer ready → http://0.0.0.0:{LB_ENTRY_PORT}")
    logger.info(f"   Worker(s) active: {manager.active_ports}")
    logger.info(f"   Status page: http://0.0.0.0:{LB_ENTRY_PORT}/__lb_status")

    try:
        await asyncio.Event().wait()
    finally:
        logger.info("🛑 Shutting down — terminating all workers …")
        manager.shutdown_all()
        await runner.cleanup()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Interrupted by user — goodbye.")
