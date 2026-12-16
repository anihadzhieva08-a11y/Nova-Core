"""Live smoke test against a RUNNING Nova-Core (nova-core serve) and a real model
(Ollama, or llama.cpp with NOVA_CORE_RUNTIME=llamacpp).

    python scripts/smoke_live.py --models qwen3:4b,qwen3:1.7b --out smoke-report.json

Prints and writes a JSON report with pass/fail per check, response times,
and hardware info (OS, CPU, RAM, GPU/VRAM via nvidia-smi when present).
The report contains no chat text and no token.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nova_core.auth import load_or_create_token  # noqa: E402
from nova_core.config import Settings  # noqa: E402

BASE = "http://127.0.0.1:8765"


def total_ram_gb() -> float | None:
    try:
        if os.name == "nt":
            class MEMSTAT(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MEMSTAT()
            st.dwLength = ctypes.sizeof(MEMSTAT)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))  # type: ignore[attr-defined]
            return round(st.ullTotalPhys / 2**30, 1)
        with open("/proc/meminfo") as fh:
            kb = int(fh.readline().split()[1])
        return round(kb / 2**20, 1)
    except Exception:
        return None


def gpu_info() -> list[dict] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.used,memory.total,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return None
    gpus = []
    for line in out.strip().splitlines():
        name, used, total, driver = [p.strip() for p in line.split(",")]
        gpus.append({"name": name, "vram_used_mb": int(used), "vram_total_mb": int(total), "driver": driver})
    return gpus


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen3:4b")
    ap.add_argument("--out", default="smoke-report.json")
    ap.add_argument("--timeout", type=float, default=300)
    args = ap.parse_args()
    token = load_or_create_token(Settings.from_env().token_path)
    c = httpx.Client(base_url=BASE, headers={"Authorization": f"Bearer {token}"}, trust_env=False, timeout=args.timeout)
    report: dict = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hardware": {"os": platform.platform(), "cpu": platform.processor() or platform.machine(),
                     "ram_gb": total_ram_gb(), "gpus": gpu_info()},
        "checks": [],
    }
    if report["hardware"]["gpus"] is None:
        report["hardware"]["note"] = "No NVIDIA GPU info (nvidia-smi not found): GPU/VRAM not measured."

    def check(name: str, fn):
        t0 = time.monotonic()
        try:
            detail = fn()
            ok = True
        except Exception as exc:  # report and continue
            detail, ok = f"{type(exc).__name__}: {exc}", False
        report["checks"].append({"name": name, "ok": ok, "ms": round((time.monotonic() - t0) * 1000), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name, flush=True)

    def status():
        s = c.get("/v1/status").json()
        report["status"] = {k: s.get(k) for k in ("core_version", "api_version", "state", "runtime", "models")}
        assert s["ready"], f"not ready: {s['state']}"
        return s["state"]

    check("status ready", status)
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        cid = "smoke-" + uuid.uuid4().hex[:8]

        def chat_en(model=model, cid=cid):
            r = c.post("/v1/chat", json={"mode": "work", "conversation_id": cid, "model": model,
                                         "message": "In one sentence, what is 2 + 3?"})
            assert r.status_code == 200, r.json()["error"]["code"]
            return {"model_ms": r.json()["timings"]["model_ms"], "language": r.json()["language"]}

        def chat_warm(model=model, cid=cid):
            r = c.post("/v1/chat", json={"mode": "work", "conversation_id": cid, "model": model,
                                         "message": "And 3 + 4? One sentence."})
            assert r.status_code == 200, r.json()["error"]["code"]
            return {"model_ms": r.json()["timings"]["model_ms"]}

        def chat_nl(model=model, cid=cid):
            r = c.post("/v1/chat", json={"mode": "personal", "conversation_id": cid, "model": model,
                                         "message": "Hoi Nova, hoe gaat het vandaag? Antwoord kort."})
            assert r.status_code == 200, r.json()["error"]["code"]
            assert r.json()["language"] == "nl"
            return {"model_ms": r.json()["timings"]["model_ms"]}

        def isolation(cid=cid):
            w = c.get(f"/v1/conversations/work/{cid}").json()["messages"]
            p = c.get(f"/v1/conversations/personal/{cid}").json()["messages"]
            assert len(w) == 4 and len(p) == 2, (len(w), len(p))
            return "same id, separate histories"

        def tools(model=model):
            tcid = "smoke-tool-" + uuid.uuid4().hex[:6]
            r = c.post("/v1/chat", json={"mode": "work", "conversation_id": tcid, "model": model,
                                         "message": "Use the get_current_time tool and tell me the time."}).json()
            if r.get("status") != "tool_calls_required":
                return "model answered without a tool call (not a failure, but no round trip)"
            res = [{"tool_call_id": x["id"], "ok": True, "output": {"time": "14:05"}} for x in r["tool_calls"]]
            r2 = c.post("/v1/chat", json={"mode": "work", "conversation_id": tcid, "model": model, "tool_results": res})
            assert r2.status_code == 200, r2.json()["error"]["code"]
            return {"status": r2.json()["status"]}

        def reset(cid=cid):
            c.post(f"/v1/conversations/work/{cid}/reset")
            assert c.get(f"/v1/conversations/work/{cid}").json()["messages"] == []
            for mode in ("work", "personal"):
                c.delete(f"/v1/conversations/{mode}/{cid}")
            return "ok"

        def chat_bg(model=model):
            # Bulgarian in its own conversation, so the isolation counts above stay the same.
            # The question needs a sentence in words (a bare "2 + 3 = 5" has no letters at all).
            # Only letter counts go into the report, never the answer itself.
            bcid = "smoke-bg-" + uuid.uuid4().hex[:6]
            r = c.post("/v1/chat", json={"mode": "work", "conversation_id": bcid, "model": model,
                                         "message": "Здравей, Нова! Какво можеш да правиш? Отговори с едно кратко изречение."})
            assert r.status_code == 200, r.json()["error"]["code"]
            text = (r.json().get("message") or {}).get("content") or ""
            cyr = sum(1 for ch in text if "\u0400" <= ch <= "\u04ff")
            lat = sum(1 for ch in text if ch.isascii() and ch.isalpha())
            for mode in ("work", "personal"):
                c.delete(f"/v1/conversations/{mode}/{bcid}")
            detail = {"model_ms": r.json()["timings"]["model_ms"], "language": r.json()["language"],
                      "cyrillic_letters": cyr, "latin_letters": lat}
            assert r.json()["language"] == "bg" and cyr > lat, detail
            return detail

        def cancel(model=model):
            # Start a long answer in the background, cancel it, and check that it ends with
            # 409 "cancelled", that nothing was saved, and that the next chat still works.
            ccid = "smoke-cancel-" + uuid.uuid4().hex[:6]
            rid = "smoke-rid-" + uuid.uuid4().hex[:8]
            box: dict = {}

            def long_chat():
                with httpx.Client(base_url=BASE, headers=c.headers, trust_env=False, timeout=args.timeout) as c2:
                    box["r"] = c2.post("/v1/chat", json={
                        "mode": "work", "conversation_id": ccid, "model": model, "request_id": rid,
                        "message": "Write a long story of about 400 words about a robot learning to paint."})

            t = threading.Thread(target=long_chat)
            t.start()
            cancelled_after = None
            t0 = time.monotonic()
            while time.monotonic() - t0 < 30 and t.is_alive():
                time.sleep(0.5)  # give the request time to reach the model
                if c.post("/v1/chat/cancel", json={"request_id": rid}).json().get("cancelled"):
                    cancelled_after = round(time.monotonic() - t0, 1)
                    break
            t.join(args.timeout)
            assert cancelled_after is not None, "the request was never running (or finished before the cancel)"
            r = box["r"]
            assert r.status_code == 409 and r.json()["error"]["code"] == "cancelled", r.status_code
            assert c.get(f"/v1/conversations/work/{ccid}").json()["messages"] == [], "something was saved"
            r2 = c.post("/v1/chat", json={"mode": "work", "conversation_id": ccid, "model": model,
                                          "message": "Say OK."})
            assert r2.status_code == 200, r2.json()["error"]["code"]
            c.delete(f"/v1/conversations/work/{ccid}")
            return {"cancelled_after_s": cancelled_after, "next_chat_model_ms": r2.json()["timings"]["model_ms"]}

        check(f"{model}: chat en (cold)", chat_en)
        check(f"{model}: chat en (warm)", chat_warm)
        check(f"{model}: chat nl", chat_nl)
        check(f"{model}: mode isolation", isolation)
        check(f"{model}: tool round trip", tools)
        check(f"{model}: start fresh", reset)
        check(f"{model}: chat bg", chat_bg)
        check(f"{model}: cancel", cancel)
        report.setdefault("gpu_after", {})[model] = gpu_info()

    report["passed"] = sum(1 for x in report["checks"] if x["ok"])
    report["failed"] = sum(1 for x in report["checks"] if not x["ok"])
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "failed": report["failed"], "report": args.out}))
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
