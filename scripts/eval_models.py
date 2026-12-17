"""Compare local models on the held-out questions (evals/heldout.json), against a RUNNING
Nova-Core (nova-core serve, NOVA_CORE_RUNTIME=llamacpp). Used by .github/workflows/model-eval.yml.

    python scripts/eval_models.py --models qwen3:4b,qwen3:1.7b --repeats 3 --out eval-report.json

Every question is asked `repeats` times per model, each time in a NEW one-time chat (no history),
with the question's language sent to Core (like the app does). Per model and language it measures:
  - accuracy: the answer contains one of the expected whole words
  - language, with THREE outcomes (see language_check):
      confirmed  the reply itself shows the asked language (its everyday words, or an expected answer
                 word that only this language uses, like "zeven" or "groen")
      ambiguous  nothing tells (a bare "Rome." or "7." is the same in English and Dutch)
      wrong      the reply is clearly another language, a Bulgarian reply has no Cyrillic at all,
                 or it has Russian/Ukrainian-only letters (ё ы э і ї є ґ)
  - latency: the model time of each answer (median and slowest), and the first answer (model load)
  - peak RAM of llama-server while that model runs (needs psutil; else "not measured")
The report shows the misses with their (synthetic, made-up) question id and answer, never a token.
It never fails on model quality: it is a measurement, not a gate.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import threading
import time
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nova_core.auth import load_or_create_token  # noqa: E402
from nova_core.config import Settings  # noqa: E402
from nova_core.persona import detect_language  # noqa: E402

BASE = "http://127.0.0.1:8765"
NOT_BULGARIAN = re.compile("[ёыэіїєґЁЫЭІЇЄҐ]")
CYRILLIC = re.compile("[\u0400-\u04ff]")
LANGS = ("en", "nl", "bg")


def has_word(text: str, words: list[str]) -> bool:
    """True when one of the words is in the text as a whole word (letters/digits around don't count)."""
    for word in words:
        if re.search(r"(?<![\w])" + re.escape(word) + r"(?![\w])", text, re.IGNORECASE):
            return True
    return False


def language_check(text: str, lang: str, fact: dict) -> str:
    """Is the reply in the asked language? Returns "confirmed", "ambiguous" or "wrong"."""
    others = {a.lower() for other in LANGS if other != lang for a in fact[other]["answers"]}
    # A reply that is ONLY an answer every language writes the same way ("Au", "7", "Rome.") can't
    # show a language, not even Bulgarian: it is ambiguous, not wrong (run 3: "Au" counted as wrong).
    words = re.findall(r"\w+", text)
    shared = {a.lower() for a in fact[lang]["answers"]} & others
    if words and " ".join(words).lower() in shared:
        return "ambiguous"
    if lang == "bg" and (NOT_BULGARIAN.search(text) or not CYRILLIC.search(text)):
        return "wrong"  # Russian/Ukrainian letters, or no Bulgarian (Cyrillic) letters at all
    # Ask Core's language check twice, with two different fallbacks. If both answers are the same,
    # the text itself decided (its words), not the fallback: that is a real signal.
    seen = detect_language(text, fallback="en")
    if seen == detect_language(text, fallback="nl"):
        return "confirmed" if seen == lang else "wrong"
    # No signal from everyday words. An expected answer word that ONLY this language uses for this
    # question ("zeven", not "7" or "Rome") still shows the language.
    own = [a for a in fact[lang]["answers"] if a.lower() not in others]
    return "confirmed" if has_word(text, own) else "ambiguous"


class PeakMemory:
    """Samples the working set of llama-server every second (the highest value counts)."""

    def __init__(self) -> None:
        self.peak_mb = 0.0
        self.measured = False
        self._stop = threading.Event()
        try:
            import psutil  # noqa: F401
            self.psutil = psutil
        except ImportError:
            self.psutil = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            for p in self.psutil.process_iter(["name", "memory_info"]):
                if (p.info["name"] or "").lower().startswith("llama-server") and p.info["memory_info"]:
                    self.measured = True
                    self.peak_mb = max(self.peak_mb, p.info["memory_info"].rss / 2**20)
            self._stop.wait(1.0)

    def __enter__(self) -> "PeakMemory":
        if self.psutil:
            self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self.psutil:
            self.thread.join(5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen3:4b,qwen3:1.7b")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--questions", default=str(ROOT / "evals" / "heldout.json"))
    ap.add_argument("--out", default="eval-report.json")
    ap.add_argument("--timeout", type=float, default=900)
    args = ap.parse_args()
    # Windows consoles default to a code page without Cyrillic: print UTF-8 so "Жълт" can be shown.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    facts = json.loads(Path(args.questions).read_text(encoding="utf-8"))["facts"]
    token = load_or_create_token(Settings.from_env().token_path)
    c = httpx.Client(base_url=BASE, headers={"Authorization": f"Bearer {token}"}, trust_env=False, timeout=args.timeout)
    report: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "repeats": args.repeats,
                    "questions_per_language": len(facts), "models": {}}

    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        result: dict = {"languages": {}, "errors": 0}
        with PeakMemory() as memory:
            first = True
            for lang in LANGS:
                stats = {"asked": 0, "right": 0, "confirmed": 0, "ambiguous": 0, "wrong_language": 0,
                         "model_ms": [], "misses": []}
                for fact in facts:
                    item = fact[lang]
                    for _ in range(args.repeats):
                        t0 = time.monotonic()
                        r = c.post("/v1/chat", json={
                            "mode": "work", "conversation_id": "eval-" + uuid.uuid4().hex[:12], "model": model,
                            "language": lang, "message": item["q"]})
                        if first:  # the first answer also loads the model
                            result["first_answer_s"] = round(time.monotonic() - t0, 1)
                            first = False
                        stats["asked"] += 1
                        body = r.json()
                        if r.status_code != 200 or body.get("status") != "completed":
                            result["errors"] += 1
                            stats["misses"].append({"id": fact["id"], "kind": "error",
                                                    "answer": (body.get("error") or {}).get("code", body.get("status"))})
                            continue
                        text = body["message"]["content"]
                        stats["model_ms"].append(body["timings"]["model_ms"])
                        right = has_word(text, item["answers"])
                        language = language_check(text, lang, fact)
                        stats["right"] += right
                        stats["wrong_language" if language == "wrong" else language] += 1
                        if not right or language == "wrong":
                            stats["misses"].append({"id": fact["id"], "kind": "wrong language" if right else "fact",
                                                    "answer": text[:100]})  # made-up public question
                ms = stats.pop("model_ms")
                stats["median_s"] = round(statistics.median(ms) / 1000, 1) if ms else None
                stats["slowest_s"] = round(max(ms) / 1000, 1) if ms else None
                result["languages"][lang] = stats
                print(f"{model} {lang}: right {stats['right']}/{stats['asked']}, language confirmed "
                      f"{stats['confirmed']} / ambiguous {stats['ambiguous']} / wrong {stats['wrong_language']}, "
                      f"median {stats['median_s']} s", flush=True)
                for miss in stats["misses"]:  # made-up public questions, so the answers may be shown
                    print(f"  miss ({miss['kind']}) {miss['id']}: {miss['answer']}", flush=True)
        result["peak_ram_mb"] = round(memory.peak_mb) if memory.measured else "not measured"
        report["models"][model] = result

    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["## Model comparison (held-out questions, this CI runner)", "",
             f"{len(facts)} questions per language, each asked {args.repeats} times in a new chat.", "",
             "Language: confirmed = the reply shows the asked language, ambiguous = nothing tells "
             "(\"Rome.\", \"Au\"), wrong = clearly another language.", "",
             "| model | lang | right | lang confirmed | ambiguous | wrong lang | median | slowest | first answer | peak RAM |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for model, res in report["models"].items():
        for lang, s in res["languages"].items():
            lines.append(f"| {model} | {lang} | {s['right']}/{s['asked']} | {s['confirmed']} | {s['ambiguous']} | "
                         f"{s['wrong_language']} | "
                         f"{s['median_s']} s | {s['slowest_s']} s | {res.get('first_answer_s')} s | {res['peak_ram_mb']}"
                         + (" MB |" if isinstance(res["peak_ram_mb"], int) else " |"))
    print("\n".join(lines))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
