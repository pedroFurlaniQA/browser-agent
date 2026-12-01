"""Task files and the verification that decides whether a run really succeeded."""
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEMO_PLACEHOLDER = "{demo}"
EXPECTATIONS = ("url_contains", "text_visible", "text_absent", "answer_contains")
REQUIRED = ("name", "start_url", "goal")


@dataclass(frozen=True)
class Task:
    name: str
    start_url: str
    goal: str
    expect: dict[str, list[str]] = field(default_factory=dict)  # each value: one or more strings
    script: list[dict] | None = None
    max_steps: int | None = None  # overrides MAX_STEPS for this task

    @property
    def uses_demo_site(self) -> bool:
        return DEMO_PLACEHOLDER in self.start_url


def _as_list(value) -> list[str]:
    return [str(v) for v in value] if isinstance(value, list) else [str(value)]


def load_task(path: Path) -> Task:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    missing = [key for key in REQUIRED if not data.get(key)]
    if missing:
        raise ValueError(f"{path}: missing required fields {missing}")
    expect = data.get("expect") or {}
    unknown = set(expect) - set(EXPECTATIONS)
    if unknown:
        raise ValueError(f"{path}: unknown expectations {sorted(unknown)}, expected {EXPECTATIONS}")
    if not expect:
        raise ValueError(f"{path}: a task needs at least one expectation, or a PASS would prove nothing")
    return Task(
        name=data["name"],
        start_url=data["start_url"],
        goal=data["goal"],
        expect={key: _as_list(value) for key, value in expect.items()},
        script=data.get("script"),
        max_steps=data.get("max_steps"),
    )


def check_expectations(expect: dict, *, url: str, text: str, answer: str) -> list[str]:
    """Compare the real end state with the task's expectations. Returns the failures;
    an empty list means the run is verified. Values may be a string or a list of strings;
    every string in a list must hold."""
    failures = []
    for wanted in _as_list(expect.get("url_contains", [])):
        if wanted not in url:
            failures.append(f"URL {url!r} does not contain {wanted!r}")
    for wanted in _as_list(expect.get("text_visible", [])):
        if wanted not in text:
            failures.append(f"page does not show {wanted!r}")
    for unwanted in _as_list(expect.get("text_absent", [])):
        if unwanted in text:
            failures.append(f"page shows {unwanted!r}, which should be absent")
    for wanted in _as_list(expect.get("answer_contains", [])):
        if wanted.lower() not in answer.lower():
            failures.append(f"the agent's answer does not contain {wanted!r}")
    return failures
