"""Command line entry point: python -m agent tasks/ [--scripted] [--runs N] [--model M]"""
import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .config import Settings
from .loop import Step
from .policies import LLMPolicy, ScriptedPolicy
from .runner import Outcome, run_task
from .tasks import load_task


def _task_files(paths: list[Path]) -> list[Path]:
    """Expand directories into the YAML files they contain."""
    files = []
    for path in paths:
        if path.is_dir():
            files += sorted([*path.glob("*.yaml"), *path.glob("*.yml")])
        elif path.exists():
            files.append(path)
        else:
            sys.exit(f"no such task file or directory: {path}")
    if not files:
        sys.exit("no task files found")
    return files


def _print_step(number: int, step: Step) -> None:
    shown = json.dumps(step.action.as_dict()) if step.action else step.raw.strip()[:80]
    print(f"  {number:>2}. {shown}  ->  {step.result}", flush=True)


def _print_outcome(outcome: Outcome) -> None:
    print(f"  stop: {outcome.run.stop} | agent says: {outcome.run.reason}")
    for failure in outcome.failures:
        print(f"  unmet: {failure}")
    if outcome.note:
        print(f"  note: {outcome.note}")
    print(f"  => {'PASS' if outcome.passed else 'FAIL'} in {outcome.seconds:.1f}s\n")


def _summary_table(rows: list[tuple[str, int, int, float]]) -> str:
    lines = ["| Task | Success rate | Avg steps |", "|---|---|---|"]
    lines += [f"| {name} | {passed}/{total} | {steps:.1f} |" for name, passed, total, steps in rows]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(prog="agent", description="Goal-driven browser agent with verified outcomes.")
    parser.add_argument("tasks", nargs="+", type=Path, help="task YAML files or directories of them")
    parser.add_argument("--scripted", action="store_true", help="replay each task's script instead of asking an LLM")
    parser.add_argument("--runs", type=int, default=1, help="repetitions per task, for a success rate")
    parser.add_argument("--model", help="LiteLLM model string; overrides LLM_MODEL")
    parser.add_argument("--max-steps", type=int, help="step budget per run; overrides MAX_STEPS")
    parser.add_argument("--headed", action="store_true", help="show the browser window")
    parser.add_argument("--out", type=Path, default=Path("runs"), help="directory for screenshots and reports")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    settings = Settings.from_env()
    if args.headed:
        settings = replace(settings, headless=False)
    if args.model:
        settings = replace(settings, llm_model=args.model)
    if args.max_steps:
        settings = replace(settings, max_steps=args.max_steps)

    tasks = [load_task(path) for path in _task_files(args.tasks)]  # fail fast on a broken file
    if args.scripted:
        unscripted = [task.name for task in tasks if not task.script]
        tasks = [task for task in tasks if task.script]
        if unscripted:
            print(f"skipping {unscripted}: no script to replay (run without --scripted)\n")
        if not tasks:
            sys.exit("none of the tasks has a script to replay")
    else:
        print(f"model: {settings.llm_model}\n")

    out_dir = args.out / datetime.now().strftime("%Y%m%d-%H%M%S")
    summary = []
    for task in tasks:
        outcomes = []
        for attempt in range(1, args.runs + 1):
            if args.scripted:
                policy = ScriptedPolicy(task.script)
            else:
                from .llm import chat

                policy = LLMPolicy(chat, settings.llm_model, settings.call_timeout)
            print(f"{task.name} (run {attempt}/{args.runs})")
            shots = out_dir / task.name / f"run-{attempt}"
            outcome = run_task(task, policy, settings, shots_dir=shots, on_step=_print_step)
            _print_outcome(outcome)
            outcomes.append(outcome)
        passed = sum(o.passed for o in outcomes)
        steps = sum(len(o.run.steps) for o in outcomes) / len(outcomes)
        summary.append((task.name, passed, len(outcomes), steps))

    table = _summary_table(summary)
    print(table)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(f"\nscreenshots and reports: {out_dir}")
    if any(passed < total for _, passed, total, _ in summary):
        sys.exit(1)


if __name__ == "__main__":
    main()
