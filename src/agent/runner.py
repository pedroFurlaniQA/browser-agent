"""Runs one task end to end: serve the site if needed, drive the browser, verify the outcome."""
import json
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from .browser import Browser
from .config import Settings
from .loop import Policy, RunResult, Step, run
from .site import serve
from .tasks import DEMO_PLACEHOLDER, Task, check_expectations


@dataclass
class Outcome:
    task: Task
    run: RunResult
    failures: list[str]  # unmet expectations; empty means verified
    seconds: float = 0.0
    final_url: str = ""

    @property
    def passed(self) -> bool:
        return not self.failures

    @property
    def note(self) -> str:
        if self.run.claimed_success and not self.passed:
            return "agent claimed success, but verification failed"
        if not self.run.claimed_success and self.passed:
            return "agent did not claim success, but the goal state was reached"
        return ""

    def as_dict(self) -> dict:
        return {
            "task": self.task.name,
            "goal": self.task.goal,
            "passed": self.passed,
            "stop": self.run.stop,
            "claimed_success": self.run.claimed_success,
            "agent_reason": self.run.reason,
            "unmet_expectations": self.failures,
            "note": self.note,
            "final_url": self.final_url,
            "seconds": round(self.seconds, 2),
            "steps": [step.as_dict() for step in self.run.steps],
        }


def run_task(
    task: Task,
    policy: Policy,
    settings: Settings,
    shots_dir: Path | None = None,
    on_step: Callable[[int, Step], None] | None = None,
) -> Outcome:
    """Run `task` once. With `shots_dir`, a screenshot per step and a `report.json` are saved there."""
    started = time.perf_counter()
    with ExitStack() as stack:
        start_url = task.start_url
        allowed = settings.allowed_domains
        if task.uses_demo_site:
            start_url = start_url.replace(DEMO_PLACEHOLDER, stack.enter_context(serve()))
            allowed = (*allowed, "127.0.0.1")
        browser = stack.enter_context(
            Browser(allowed, headless=settings.headless, text_limit=settings.page_text_chars)
        )
        browser.goto(start_url)
        max_steps = task.max_steps or settings.max_steps
        result = run(task.goal, browser, policy, max_steps=max_steps, shots_dir=shots_dir, on_step=on_step)
        failures = check_expectations(task.expect, url=browser.url, text=browser.text(), answer=result.reason)
        outcome = Outcome(task, result, failures, time.perf_counter() - started, browser.url)
    if shots_dir is not None:
        shots_dir.mkdir(parents=True, exist_ok=True)
        (shots_dir / "report.json").write_text(json.dumps(outcome.as_dict(), indent=2), encoding="utf-8")
    return outcome
