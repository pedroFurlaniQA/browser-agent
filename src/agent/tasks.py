"""Task files and the verification that decides whether a run really succeeded."""
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEMO_PLACEHOLDER = "{demo}"
EXPECTATIONS = ("url_contains", "text_visible", "text_absent", "answer_contains")


@dataclass(frozen=True)
class Task:
    name: str
    start_url: str
    goal: str
    expect: dict[str, str] = field(default_factory=dict)
    script: list[dict] | None = None

    @property
    def uses_demo_site(self) -> bool:
        return DEMO_PLACEHOLDER in self.start_url


def load_task(path: Path) -> Task:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    unknown = set(data.get("expect", {})) - set(EXPECTATIONS)
    if unknown:
        raise ValueError(f"{path}: unknown expectations {sorted(unknown)}, expected {EXPECTATIONS}")
    return Task(
        name=data["name"],
        start_url=data["start_url"],
        goal=data["goal"],
        expect={k: str(v) for k, v in data.get("expect", {}).items()},
        script=data.get("script"),
    )


def check_expectations(expect: dict[str, str], *, url: str, text: str, answer: str) -> list[str]:
    """Compare the real end state with the task's expectations. Returns the failures;
    an empty list means the run is verified."""
    failures = []
    if "url_contains" in expect and expect["url_contains"] not in url:
        failures.append(f"URL {url!r} does not contain {expect['url_contains']!r}")
    if "text_visible" in expect and expect["text_visible"] not in text:
        failures.append(f"page does not show {expect['text_visible']!r}")
    if "text_absent" in expect and expect["text_absent"] in text:
        failures.append(f"page shows {expect['text_absent']!r}, which should be absent")
    if "answer_contains" in expect and expect["answer_contains"] not in answer:
        failures.append(f"the agent's answer does not contain {expect['answer_contains']!r}")
    return failures
