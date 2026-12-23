"""Multi-Port Server Runner for FastAPI.

Starts uvicorn listeners across multiple ports simultaneously using multiprocessing.
Example usage:
    python multi_port.py --ports 2010,8000,8080
    python multi_port.py --ports 2010 8000
    PORTS=2010,8000 python multi_port.py
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import signal
import sys
import time

import uvicorn

from app.config import settings


def _run_server_instance(host: str, port: int, reload: bool = False):
    print(f"🚀 [MultiPort] Starting server on http://{host}:{port} (docs: http://{host}:{port}/docs)")
    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )


def parse_ports(raw: Any) -> list[int]:
    if not raw:
        return settings.get_ports()
    if isinstance(raw, int):
        return [raw]
    if isinstance(raw, (list, tuple)):
        raw = " ".join(str(x) for x in raw)
    parts = str(raw).replace(",", " ").split()
    ports: list[int] = []
    for p in parts:
        p = p.strip()
        if p.isdigit():
            val = int(p)
            if val not in ports:
                ports.append(val)
    return ports or settings.get_ports()


def main():
    parser = argparse.ArgumentParser(description="Run FastAPI on multiple ports simultaneously")
    parser.add_argument("--host", default=settings.host, help="Host to bind (default: 0.0.0.0)")
    parser.add_argument(
        "--ports",
        nargs="*",
        default=None,
        help="Ports to listen on, e.g. --ports 2010 8000 8080 or --ports 2010,8000",
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload (development)")
    args = parser.parse_args()

    env_ports = os.environ.get("PORTS") or os.environ.get("PORT")
    target_ports = parse_ports(args.ports or env_ports)

    host = args.host
    reload = args.reload

    print("=" * 65)
    print(f"  {settings.app_name}")
    print(f"  Multi-Port Server: Listening on ports: {target_ports}")
    for p in target_ports:
        print(f"  - http://{host}:{p} (Docs: http://{host}:{p}/docs)")
    print("=" * 65)

    if len(target_ports) == 1:
        # Run directly in main process
        _run_server_instance(host, target_ports[0], reload=reload)
        return

    # Multiprocessing for multiple ports
    processes: list[multiprocessing.Process] = []

    def handle_exit(sig, frame):
        print("\n🛑 [MultiPort] Shutting down all port listeners...")
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
        for proc in processes:
            proc.join(timeout=2)
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_exit)
    signal.signal(signal.SIGTERM, handle_exit)

    for port in target_ports:
        proc = multiprocessing.Process(
            target=_run_server_instance,
            args=(host, port, reload),
            name=f"server-port-{port}",
        )
        proc.daemon = True
        proc.start()
        processes.append(proc)
        time.sleep(0.1)

    try:
        while True:
            time.sleep(1)
            # Check if any process died
            for proc in processes:
                if not proc.is_alive():
                    print(f"⚠️ Process {proc.name} stopped.")
    except KeyboardInterrupt:
        handle_exit(None, None)


if __name__ == "__main__":
    main()
