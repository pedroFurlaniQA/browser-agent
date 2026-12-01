"""Runs one task end to end: serve the site if needed, drive the browser, verify the outcome."""
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from .browser import Browser
from .config import Settings
from .loop import Policy, RunResult, run
from .site import serve
from .tasks import DEMO_PLACEHOLDER, Task, check_expectations


@dataclass
class Outcome:
    task: Task
    run: RunResult
    failures: list[str]  # unmet expectations; empty means verified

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


def run_task(task: Task, policy: Policy, settings: Settings, shots_dir: Path | None = None) -> Outcome:
    with ExitStack() as stack:
        start_url = task.start_url
        allowed = settings.allowed_domains
        if task.uses_demo_site:
            start_url = start_url.replace(DEMO_PLACEHOLDER, stack.enter_context(serve()))
            allowed = (*allowed, "127.0.0.1")
        browser = stack.enter_context(Browser(allowed, headless=settings.headless))
        browser.goto(start_url)
        result = run(task.goal, browser, policy, max_steps=settings.max_steps, shots_dir=shots_dir)
        failures = check_expectations(task.expect, url=browser.url, text=browser.text(), answer=result.reason)
        return Outcome(task, result, failures)
