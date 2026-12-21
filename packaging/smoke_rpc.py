"""Drive a segx-rpc sidecar over stdio and print its replies.

Usage::

    python packaging/smoke_rpc.py <path-to-segx-rpc.exe> [request.json ...]
    python packaging/smoke_rpc.py --dev [request.json ...]

The frozen binary runs with PATH reduced to System32, so a missing uv / Python
cannot hide behind the developer's environment. ``--dev`` runs the unfrozen
engine (``python -m segx.rpc``) with the same requests, as a baseline. Each
extra argument is a JSON file holding one request; ``ping`` and ``describe``
always run first and ``shutdown`` last.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_KEEP_ENV = ("SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "HOME")


def _command(target: str) -> tuple[list[str], dict[str, str]]:
    if target == "--dev":
        return [sys.executable, "-m", "segx.rpc"], dict(os.environ)
    env = {k: v for k, v in os.environ.items() if k.upper() in _KEEP_ENV}
    if sys.platform == "win32":
        env["PATH"] = os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"), "System32")
    else:  # macOS / Linux: system tools only, no Homebrew, uv or Python
        env["PATH"] = "/usr/bin:/bin"
    return [str(Path(target).resolve())], env


def main() -> int:
    cmd, env = _command(sys.argv[1])
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    def read_reply() -> dict[str, Any]:
        while True:
            line = proc.stdout.readline()
            if not line:
                print("EOF; stderr tail:\n", proc.stderr.read()[-3000:])
                sys.exit(1)
            msg = json.loads(line)
            event = msg.get("event")
            if event == "progress":
                print(f"  [{time.time() - t0:7.1f}s] progress {msg.get('stage')} {msg.get('fraction')}", flush=True)
            elif event == "log":
                if msg.get("level") in ("WARNING", "ERROR"):
                    print(f"  log {msg['level']}: {msg['message'][:300]}", flush=True)
            else:
                return msg

    def send(request: dict[str, Any]) -> None:
        proc.stdin.write(json.dumps(request) + "\n")
        proc.stdin.flush()

    ready = read_reply()
    print(f"ready after {time.time() - t0:.1f}s:", ready)
    requests: list[dict[str, Any]] = [{"id": "p1", "method": "ping"}, {"id": "d1", "method": "describe"}]
    requests += [json.loads(Path(f).read_text(encoding="utf-8")) for f in sys.argv[2:]]
    for request in requests:
        t1 = time.time()
        send(request)
        text = json.dumps(read_reply())
        tail = "..." if len(text) > 600 else ""
        print(f"{request['method']} ({time.time() - t1:.1f}s): {text[:600]}{tail}", flush=True)
    send({"id": "x", "method": "shutdown"})
    print("shutdown:", read_reply())
    proc.wait(10)
    print("exit code", proc.returncode)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
