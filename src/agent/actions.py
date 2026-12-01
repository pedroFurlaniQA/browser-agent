"""The action vocabulary the LLM may emit, and strict parsing of its JSON output."""
import json
from dataclasses import dataclass

# kind -> required fields
SCHEMA: dict[str, tuple[str, ...]] = {
    "navigate": ("url",),
    "click": ("ref",),
    "type": ("ref", "text"),
    "select": ("ref", "option"),
    "press": ("key",),
    "scroll": ("direction",),
    "back": (),
    "done": ("success", "reason"),
}


class InvalidAction(ValueError):
    pass


@dataclass(frozen=True)
class Action:
    kind: str
    args: tuple[tuple[str, object], ...]

    def __getitem__(self, key: str):
        return dict(self.args)[key]

    def as_dict(self) -> dict:
        return {"action": self.kind, **dict(self.args)}


def parse_action(raw: str) -> Action:
    """Parse one JSON action from the model. Raises InvalidAction on anything unexpected.

    Code fences and prose around the object are tolerated; a wrong shape is not.
    """
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        raise InvalidAction("no JSON object found")
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as exc:
        raise InvalidAction(f"not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise InvalidAction("action must be a JSON object")
    kind = data.get("action")
    if kind not in SCHEMA:
        raise InvalidAction(f"unknown action {kind!r}, expected one of {sorted(SCHEMA)}")
    missing = [f for f in SCHEMA[kind] if f not in data]
    if missing:
        raise InvalidAction(f"{kind} is missing fields: {missing}")
    return Action(kind=kind, args=tuple((f, data[f]) for f in SCHEMA[kind]))
