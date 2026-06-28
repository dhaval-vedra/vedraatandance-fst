"""
Vedra AI V6.2 - Universal Startup Script (start.py)

Usage:
    python start.py                  # Auto-scaling load balancer (recommended)
    python start.py --direct         # Single server on port 8000 (no load balancer)
    python start.py --port 9000      # Load balancer on custom port
"""

import sys
import os
import subprocess

def main():
    args = sys.argv[1:]

    if "--direct" in args:
        # Direct single-server mode (no load balancer)
        port = 8000
        for i, a in enumerate(args):
            if a == "--port" and i + 1 < len(args):
                port = int(args[i + 1])
        print(f"🚀 Starting Vedra AI V6.2 directly on port {port} …")
        env = os.environ.copy()
        env["VEDRA_WORKER_PORT"] = str(port)
        os.execve(sys.executable, [sys.executable, "v6_2_fapi_secure.py"], env)
    else:
        # Load-balancer mode (default)
        port = 8000
        for i, a in enumerate(args):
            if a == "--port" and i + 1 < len(args):
                port = int(args[i + 1])
        print(f"🚀 Starting Vedra AI V6.2 with Auto-Scaling Load Balancer on port {port} …")
        env = os.environ.copy()
        env["LB_PORT"] = str(port)
        os.execve(sys.executable, [sys.executable, "load_balancer.py"], env)


if __name__ == "__main__":
    main()
