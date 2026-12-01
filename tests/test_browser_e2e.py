"""End-to-end tests in a real Chromium against the bundled demo site (no internet needed)."""
import json
from pathlib import Path

import pytest

from agent.actions import parse_action
from agent.browser import Browser
from agent.config import Settings
from agent.policies import ScriptedPolicy, ref_of
from agent.runner import run_task
from agent.site import serve
from agent.tasks import load_task

TASKS_DIR = Path(__file__).parent.parent / "tasks"
LOCAL_TASKS = sorted(TASKS_DIR.glob("local-*.yaml"))
SETTINGS = Settings(max_steps=10, headless=True, allowed_domains=())


def action(**fields):
    return parse_action(json.dumps(fields))


@pytest.fixture(scope="module")
def demo():
    with serve() as base_url:
        yield base_url


@pytest.fixture
def browser(demo):
    try:
        opened = Browser(("127.0.0.1",)).__enter__()
    except Exception as exc:  # Chromium not installed
        pytest.skip(f"could not launch Chromium (run `playwright install chromium`): {exc}")
    try:
        yield opened
    finally:
        opened.__exit__(None, None, None)


@pytest.mark.parametrize("path", LOCAL_TASKS, ids=[p.stem for p in LOCAL_TASKS])
def test_scripted_path_passes_verification(path):
    task = load_task(path)
    outcome = run_task(task, ScriptedPolicy(task.script), SETTINGS)
    assert outcome.failures == []
    assert outcome.run.stop == "done" and outcome.run.claimed_success


def test_false_success_claim_is_caught_by_verification():
    task = load_task(TASKS_DIR / "local-login.yaml")
    liar = ScriptedPolicy([{"done": "Logged in successfully."}])
    outcome = run_task(task, liar, SETTINGS)
    assert outcome.run.claimed_success
    assert not outcome.passed
    assert outcome.note == "agent claimed success, but verification failed"


def test_wrong_password_fails_verification():
    task = load_task(TASKS_DIR / "local-login.yaml")
    script = [
        {"click": "Log in"},
        {"type": {"field": "Username", "text": "demo"}},
        {"type": {"field": "Password", "text": "wrong"}},
        {"click": "Log in"},
        {"done": "Submitted the form."},
    ]
    outcome = run_task(task, ScriptedPolicy(script), SETTINGS)
    assert len(outcome.failures) == 2


def test_observation_lists_elements_and_hides_password_values(browser, demo):
    browser.goto(f"{demo}/login.html")
    observation = browser.observe()
    password_ref = ref_of(observation, "Password")
    browser.execute(action(action="type", ref=ref_of(observation, "Username"), text="demo"))
    browser.execute(action(action="type", ref=password_ref, text="top-secret-value"))
    observation = browser.observe()
    assert 'input:text "Username" value="demo"' in observation
    assert f'[{password_ref}] input:password "Password"' in observation
    assert "top-secret-value" not in observation


def test_navigating_outside_the_allowlist_is_refused(browser, demo):
    browser.goto(f"{demo}/index.html")
    result = browser.execute(action(action="navigate", url="https://example.com/"))
    assert result.startswith("blocked: example.com")
    assert browser.url == f"{demo}/index.html"


def test_clicking_a_link_that_leaves_the_allowlist_is_blocked(browser, demo):
    browser.goto(f"{demo}/index.html")
    result = browser.execute(action(action="click", ref=ref_of(browser.observe(), "Partner site")))
    assert result.startswith("blocked: example.com")
    assert browser.url == f"{demo}/index.html"
    assert "Tessera Store" in browser.text()


def test_stale_ref_is_an_error_not_a_crash(browser, demo):
    browser.goto(f"{demo}/index.html")
    browser.observe()
    assert browser.execute(action(action="click", ref=99)).startswith("error: no element with ref 99")
