"""Tool registry and validation.

Core never runs tools. When the model asks for one, Core validates the call
and returns it to the desktop app, which asks the user for permission, runs
it and sends back a result. These definitions are the mock set used until
desktop integration; the desktop app is the source of truth for what a tool
actually does.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]

    def to_ollama(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }

    def to_public(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


DEFAULT_TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="get_current_time",
        description="Get the current local date and time on the user's computer.",
        parameters={
            "type": "object",
            "properties": {
                "timezone": {"type": "string", "maxLength": 64, "description": "IANA time zone, optional"}
            },
            "required": [],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="open_application",
        description=(
            "Open an application on the user's computer. Nova can open Word, Excel, PowerPoint, Outlook, "
            "Teams or OneDrive; anything else is refused by the desktop app."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1, "maxLength": 64, "description": "Application name"}
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="create_reminder",
        description="Create a reminder for the user. The user must approve it first.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "minLength": 1, "maxLength": 200},
                "due": {"type": "string", "format": "date-time", "description": "ISO 8601 date and time"},
            },
            "required": ["text", "due"],
            "additionalProperties": False,
        },
    ),
)


class ToolValidationError(ValueError):
    pass


def _validate_value(name: str, value: Any, schema: dict[str, Any]) -> None:
    expected = schema.get("type")
    if expected:
        py = _TYPES[expected]
        if isinstance(value, bool) and expected in ("integer", "number"):
            raise ToolValidationError(f"'{name}' must be {expected}")
        if not isinstance(value, py):
            raise ToolValidationError(f"'{name}' must be {expected}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise ToolValidationError(f"'{name}' is too short")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ToolValidationError(f"'{name}' is too long")
        if schema.get("format") == "date-time":
            try:
                datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ToolValidationError(f"'{name}' must be an ISO 8601 date-time") from exc
    if "enum" in schema and value not in schema["enum"]:
        raise ToolValidationError(f"'{name}' must be one of {schema['enum']}")


def validate_arguments(spec: ToolSpec, args: Any) -> dict[str, Any]:
    if not isinstance(args, dict):
        raise ToolValidationError("arguments must be an object")
    params = spec.parameters
    props: dict[str, Any] = params.get("properties", {})
    for req in params.get("required", []):
        if req not in args:
            raise ToolValidationError(f"missing required argument '{req}'")
    if params.get("additionalProperties") is False:
        extra = sorted(set(args) - set(props))
        if extra:
            raise ToolValidationError(f"unexpected argument(s): {', '.join(extra)}")
    for key, value in args.items():
        if key in props:
            _validate_value(key, value, props[key])
    return args


class ToolRegistry:
    def __init__(self, tools: tuple[ToolSpec, ...] = DEFAULT_TOOLS) -> None:
        self._tools = {t.name: t for t in tools}

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def ollama_tools(self) -> list[dict[str, Any]]:
        return [t.to_ollama() for t in self._tools.values()]

    def public(self) -> list[dict[str, Any]]:
        return [t.to_public() for t in self._tools.values()]

    def validate_call(self, name: str, args: Any) -> dict[str, Any]:
        spec = self.get(name)
        if spec is None:
            raise ToolValidationError(f"unknown tool '{name}'")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError as exc:
                raise ToolValidationError("arguments are not valid JSON") from exc
        return validate_arguments(spec, args)


def new_call_id() -> str:
    return "call_" + uuid.uuid4().hex[:24]
