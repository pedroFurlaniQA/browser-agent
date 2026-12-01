"""The agent loop: observe -> decide -> act, until done or out of budget."""
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from .actions import Action, InvalidAction, parse_action
from .guards import is_stuck

Stop = Literal["done", "max_steps", "stuck", "invalid_output", "policy_error"]
MAX_INVALID_IN_A_ROW = 2


@dataclass(frozen=True)
class Step:
    raw: str  # exactly what the policy returned
    action: Action | None  # None when the output could not be parsed
    result: str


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


def run(
    goal: str,
    browser: BrowserLike,
    policy: Policy,
    max_steps: int = 15,
    shots_dir: Path | None = None,
) -> RunResult:
    """Drive the browser until the policy emits `done`, the step budget runs out, the
    agent repeats itself, or its output is unusable."""
    steps: list[Step] = []
    invalid_in_a_row = 0

    for number in range(1, max_steps + 1):
        observation = browser.observe()
        try:
            raw = policy(goal, observation, steps)
        except Exception as exc:  # provider outage, timeout, ...
            return RunResult("policy_error", False, f"policy failed: {type(exc).__name__}: {exc}", steps)

        try:
            action = parse_action(raw)
        except InvalidAction as exc:
            invalid_in_a_row += 1
            steps.append(Step(raw, None, f"invalid action: {exc}"))
            if invalid_in_a_row >= MAX_INVALID_IN_A_ROW:
                return RunResult("invalid_output", False, "the policy produced invalid actions twice in a row", steps)
            continue
        invalid_in_a_row = 0

        if action.kind == "done":
            steps.append(Step(raw, action, "finished"))
            return RunResult("done", action["success"] is True, str(action["reason"]), steps)

        result = browser.execute(action)
        steps.append(Step(raw, action, result))
        if shots_dir is not None:
            browser.screenshot(shots_dir / f"step-{number:02d}.png")

        if is_stuck([s.action for s in steps if s.action is not None]):
            return RunResult("stuck", False, "repeated the same action 3 times in a row", steps)

    return RunResult("max_steps", False, f"step budget of {max_steps} exhausted", steps)
