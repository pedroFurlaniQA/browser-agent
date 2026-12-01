"""The loop's stop conditions, against a fake browser so no real one is needed."""
import json
from pathlib import Path

import pytest

from agent.loop import run
from agent.policies import LLMPolicy, ScriptedPolicy, ref_of
from agent.tasks import check_expectations, load_task

TASKS = sorted((Path(__file__).parent.parent / "tasks").glob("*.yaml"))
OBSERVATION = 'URL: http://x/\nTitle: t\nElements:\n[1] a "Log in"\n[2] input:text "Username" value=""\n[3] button "Log in now"\nPage text:\nhi'


class FakeBrowser:
    def __init__(self):
        self.executed = []

    def observe(self) -> str:
        return OBSERVATION

    def execute(self, action) -> str:
        self.executed.append(action)
        return "ok"

    def screenshot(self, path) -> None:
        pass


def replay(*outputs):
    """A policy that returns the given raw outputs in order, repeating the last one."""
    def policy(goal, observation, steps):
        return outputs[min(len(steps), len(outputs) - 1)]
    return policy


def act(**fields) -> str:
    return json.dumps(fields)


def test_done_ends_the_run_with_the_agents_claim():
    browser = FakeBrowser()
    result = run("g", browser, replay(act(action="click", ref=1), act(action="done", success=True, reason="yes")))
    assert (result.stop, result.claimed_success, result.reason) == ("done", True, "yes")
    assert len(browser.executed) == 1


def test_done_with_a_non_boolean_success_is_not_a_success():
    result = run("g", FakeBrowser(), replay(act(action="done", success="true", reason="yes")))
    assert result.claimed_success is False


def test_repeating_the_same_action_stops_the_run():
    browser = FakeBrowser()
    result = run("g", browser, replay(act(action="click", ref=1)), max_steps=10)
    assert result.stop == "stuck"
    assert len(browser.executed) == 3


def test_step_budget_stops_an_agent_that_never_finishes():
    def policy(goal, observation, steps):
        return act(action="scroll", direction="down" if len(steps) % 2 == 0 else "up")

    result = run("g", FakeBrowser(), policy, max_steps=4)
    assert result.stop == "max_steps"
    assert len(result.steps) == 4


def test_two_invalid_outputs_in_a_row_stop_the_run():
    browser = FakeBrowser()
    result = run("g", browser, replay("I think I should click the button"))
    assert result.stop == "invalid_output"
    assert browser.executed == []


def test_one_invalid_output_is_recoverable():
    result = run("g", FakeBrowser(), replay("oops", act(action="done", success=True, reason="ok")))
    assert result.stop == "done"
    assert result.steps[0].action is None


def test_policy_exception_does_not_crash_the_run():
    def policy(goal, observation, steps):
        raise TimeoutError("provider timed out")

    result = run("g", FakeBrowser(), policy)
    assert result.stop == "policy_error"
    assert "provider timed out" in result.reason


def test_ref_of_prefers_exact_match():
    assert ref_of(OBSERVATION, "Log in") == 1
    assert ref_of(OBSERVATION, "log in now") == 3
    assert ref_of(OBSERVATION, "user") == 2
    assert ref_of(OBSERVATION, "Checkout") is None


def test_scripted_policy_resolves_names_to_refs():
    policy = ScriptedPolicy([{"type": {"field": "Username", "text": "demo"}}, {"click": "Missing"}])
    assert json.loads(policy("g", OBSERVATION, [])) == {"action": "type", "ref": 2, "text": "demo"}
    gave_up = json.loads(policy("g", OBSERVATION, [object()]))
    assert gave_up["action"] == "done" and gave_up["success"] is False


def test_llm_policy_sends_goal_history_and_page_and_marks_the_page_untrusted():
    seen = {}

    def chat(messages, *, model, timeout=None):
        seen.update(messages=messages, model=model)
        return act(action="click", ref=1)

    browser = FakeBrowser()
    run("buy a keyboard", browser, LLMPolicy(chat, "some-model"), max_steps=1)
    system, user = (m["content"] for m in seen["messages"])
    assert seen["model"] == "some-model"
    assert "untrusted" in system
    assert "Goal: buy a keyboard" in user and OBSERVATION in user


def test_check_expectations():
    expect = {"url_contains": "/secure", "text_visible": "Welcome", "text_absent": "Error", "answer_contains": "12"}
    assert check_expectations(expect, url="http://x/secure", text="Welcome back", answer="costs 12") == []
    failures = check_expectations(expect, url="http://x/login", text="Error", answer="unknown")
    assert len(failures) == 4


@pytest.mark.parametrize("path", TASKS, ids=[p.stem for p in TASKS])
def test_shipped_tasks_are_well_formed(path):
    task = load_task(path)
    assert task.name == path.stem and task.goal and task.expect
