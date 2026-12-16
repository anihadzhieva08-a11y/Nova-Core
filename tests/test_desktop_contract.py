"""The desktop tool adapter contract (contract/desktop-tools.json).

The Nova desktop app maps Core tool calls to its own tools with this table,
and its own test reads the same file. Here we check that:
- every Core call in the file is valid for Core (so Core really can send it),
- every Core tool is covered,
- the expected desktop values are right (a small reference adapter recomputes them).
"""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest

from nova_core.tools import ToolRegistry

CONTRACT = json.loads((Path(__file__).resolve().parents[1] / "contract" / "desktop-tools.json").read_text("utf-8"))
CASES = CONTRACT["cases"]
LOCAL = ZoneInfo(CONTRACT["timezone"])
NOW = datetime.fromisoformat(CONTRACT["now"])

APPS = {"word": "word", "microsoft word": "word", "excel": "excel", "microsoft excel": "excel",
        "powerpoint": "powerpoint", "power point": "powerpoint", "microsoft powerpoint": "powerpoint",
        "outlook": "outlook", "microsoft outlook": "outlook", "teams": "teams", "microsoft teams": "teams",
        "onedrive": "onedrive", "one drive": "onedrive"}


def reference_adapter(name, args):
    """Python twin of the desktop adapter, only for checking the expected values."""
    if name == "open_application":
        app = APPS.get(" ".join(args["name"].lower().split()))
        if not app:
            return None, {"ok": False, "error": "I can only open Word, Excel, PowerPoint, Outlook, Teams or OneDrive."}
        return {"tool": "open_app", "input": {"app": app}}, None
    if name == "create_reminder":
        due = args["due"]
        if len(due) == 10:  # date only: 9:00 local, like a typed reminder
            when = due + "T09:00"
        else:
            at = datetime.fromisoformat(due.replace("Z", "+00:00"))
            if at.tzinfo is not None:
                at = at.astimezone(LOCAL)
            when = at.strftime("%Y-%m-%dT%H:%M")
        return {"tool": "add_reminder", "input": {"text": args["text"], "when": when}}, None
    if name == "get_current_time":
        zone_name = args.get("timezone") or CONTRACT["timezone"]
        try:
            zone = ZoneInfo(zone_name)
        except (ZoneInfoNotFoundError, ValueError):
            return None, {"ok": False, "error": f"unknown time zone '{zone_name}'"}
        t = NOW.astimezone(zone)
        return None, {"ok": True, "output": {"local_time": t.strftime("%Y-%m-%dT%H:%M"), "timezone": zone_name,
                                             "weekday": t.strftime("%A")}}
    raise AssertionError(f"no adapter for {name}")


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_core_call_is_valid_for_core(case):
    ToolRegistry().validate_call(case["core"]["name"], case["core"]["arguments"])


def test_every_core_tool_is_covered():
    covered = {c["core"]["name"] for c in CASES}
    assert covered == {t["name"] for t in ToolRegistry().public()}


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_expected_desktop_values(case):
    desktop, result = reference_adapter(case["core"]["name"], case["core"]["arguments"])
    assert desktop == case["desktop"]
    expected = case.get("result")
    if expected is None:
        assert result is None
        return
    assert result["ok"] is expected["ok"]
    if "error_contains" in expected:
        assert expected["error_contains"] in result["error"]
    if "output" in expected:
        assert result["output"] == expected["output"]


def test_outcome_examples_follow_the_rule():
    for ex in CONTRACT["outcomes"]["examples"]:
        text = ex["desktop_result"]
        want = {"ok": False, "error": text} if text.startswith("Error") else {"ok": True, "output": {"result": text}}
        assert ex["core_result"] == want
