"""The agent loop: observe -> decide -> act, until done or out of budget."""
import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from .actions import Action, InvalidAction, parse_action
from .guards import is_stuck

Stop = Literal["done", "max_steps", "stuck", "invalid_output", "policy_error"]
MAX_INVALID_IN_A_ROW = 2
STUCK_WINDOW = 3


@dataclass(frozen=True)
class Step:
    raw: str  # exactly what the policy returned
    action: Action | None  # None when the output could not be parsed
    result: str
    page: str = ""  # fingerprint of the observation the action was chosen from

    def as_dict(self) -> dict:
        return {
            "action": self.action.as_dict() if self.action else None,
            "raw": None if self.action else self.raw,
            "result": self.result,
        }


@dataclass
class RunResult:
    stop: Stop
    claimed_success: bool  # what the agent says; verification decides whether it is true
    reason: str
    steps: list[Step] = field(default_factory=list)


class BrowserLike(Protocol):
    def observe(self) -> str: ...
    def execute(self, action: Action) -> str: ...
    def screenshot(self, path: Path) -> None: ...


# (goal, observation, steps so far) -> the raw text of the next action
Policy = Callable[[str, str, list[Step]], str]


def fingerprint(observation: str) -> str:
    return hashlib.sha1(observation.encode("utf-8")).hexdigest()[:12]


def run(
    goal: str,
    browser: BrowserLike,
    policy: Policy,
    max_steps: int = 15,
    shots_dir: Path | None = None,
    on_step: Callable[[int, Step], None] | None = None,
) -> RunResult:
    """Drive the browser until the policy emits `done`, the step budget runs out, the
    agent repeats itself on an unchanged page, or its output is unusable.

    `on_step` is called after every step, e.g. to print progress while the run is going.
    """
    steps: list[Step] = []
    invalid_in_a_row = 0

    def record(step: Step) -> None:
        steps.append(step)
        if on_step is not None:
            on_step(len(steps), step)

    if shots_dir is not None:
        browser.screenshot(shots_dir / "step-00-start.png")

    for number in range(1, max_steps + 1):
        observation = browser.observe()
        page = fingerprint(observation)
        try:
            raw = policy(goal, observation, steps)
        except Exception as exc:  # noqa: BLE001 - provider outage, timeout, ... must not crash the run
            return RunResult("policy_error", False, f"policy failed: {type(exc).__name__}: {exc}", steps)

        try:
            action = parse_action(raw)
        except InvalidAction as exc:
            invalid_in_a_row += 1
            record(Step(raw, None, f"invalid action: {exc}", page))
            if invalid_in_a_row >= MAX_INVALID_IN_A_ROW:
                return RunResult("invalid_output", False, "the policy produced invalid actions twice in a row", steps)
            continue
        invalid_in_a_row = 0

        if action.kind == "done":
            record(Step(raw, action, "finished", page))
            return RunResult("done", action["success"] is True, str(action["reason"]), steps)

        result = browser.execute(action)
        record(Step(raw, action, result, page))
        if shots_dir is not None:
            browser.screenshot(shots_dir / f"step-{number:02d}.png")

        if is_stuck([(s.page, s.action) for s in steps if s.action is not None], STUCK_WINDOW):
            return RunResult(
                "stuck", False, f"repeated the same action {STUCK_WINDOW} times on an unchanged page", steps
            )

    return RunResult("max_steps", False, f"step budget of {max_steps} exhausted", steps)
