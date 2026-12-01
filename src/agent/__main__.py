"""Command line entry point: python -m agent tasks/local-login.yaml [--scripted] [--runs N]"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .config import Settings
from .policies import LLMPolicy, ScriptedPolicy
from .runner import Outcome, run_task
from .tasks import load_task


def _print_outcome(outcome: Outcome) -> None:
    for number, step in enumerate(outcome.run.steps, start=1):
        shown = json.dumps(step.action.as_dict()) if step.action else step.raw.strip()[:80]
        print(f"  {number:>2}. {shown}  ->  {step.result}")
    print(f"  stop: {outcome.run.stop} | agent says: {outcome.run.reason}")
    for failure in outcome.failures:
        print(f"  unmet: {failure}")
    if outcome.note:
        print(f"  note: {outcome.note}")
    print(f"  => {'PASS' if outcome.passed else 'FAIL'}\n")


def main() -> None:
    parser = argparse.ArgumentParser(prog="agent")
    parser.add_argument("tasks", nargs="+", type=Path, help="task YAML files")
    parser.add_argument("--scripted", action="store_true", help="replay each task's script instead of asking an LLM")
    parser.add_argument("--runs", type=int, default=1, help="repetitions per task, for a success rate")
    parser.add_argument("--headed", action="store_true", help="show the browser window")
    parser.add_argument("--shots", type=Path, default=Path("runs"), help="directory for per-step screenshots")
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.headed:
        settings = replace(settings, headless=False)

    summary = []
    for path in args.tasks:
        task = load_task(path)
        outcomes = []
        for attempt in range(1, args.runs + 1):
            if args.scripted:
                if not task.script:
                    sys.exit(f"{path} has no script to replay; run it without --scripted")
                policy = ScriptedPolicy(task.script)
            else:
                from .llm import chat

                policy = LLMPolicy(chat, settings.llm_model, settings.call_timeout)
            print(f"{task.name} (run {attempt}/{args.runs})")
            outcome = run_task(task, policy, settings, shots_dir=args.shots / task.name / f"run-{attempt}")
            _print_outcome(outcome)
            outcomes.append(outcome)
        passed = sum(o.passed for o in outcomes)
        steps = sum(len(o.run.steps) for o in outcomes) / len(outcomes)
        summary.append((task.name, passed, len(outcomes), steps))

    print("| Task | Success rate | Avg steps |")
    print("|---|---|---|")
    for name, passed, total, steps in summary:
        print(f"| {name} | {passed}/{total} | {steps:.1f} |")
    if any(passed < total for _, passed, total, _ in summary):
        sys.exit(1)


if __name__ == "__main__":
    main()
