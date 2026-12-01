import pytest

from agent.actions import InvalidAction, parse_action
from agent.guards import is_allowed, is_stuck


def test_parse_valid_actions():
    click = parse_action('{"action": "click", "ref": 7}')
    assert click.kind == "click" and click["ref"] == 7
    assert click.as_dict() == {"action": "click", "ref": 7}
    done = parse_action('{"action": "done", "success": true, "reason": "logged in"}')
    assert done["success"] is True


def test_parse_tolerates_code_fences_and_prose():
    assert parse_action('Next step:\n```json\n{"action": "click", "ref": 2}\n```').kind == "click"


@pytest.mark.parametrize(
    "raw",
    ["not json", "[1, 2]", '{"action": "fly"}', '{"action": "type", "ref": 1}', "{}", "{broken}"],
)
def test_parse_rejects_bad_output(raw):
    with pytest.raises(InvalidAction):
        parse_action(raw)


def test_is_allowed():
    allowed = ["demoqa.com"]
    assert is_allowed("https://demoqa.com/login", allowed)
    assert is_allowed("https://www.demoqa.com/", allowed)
    assert is_allowed("http://127.0.0.1:8123/index.html", ["127.0.0.1"])
    assert not is_allowed("https://evildemoqa.com/", allowed)
    assert not is_allowed("https://demoqa.com.evil.io/", allowed)
    assert not is_allowed("file:///c:/secrets.txt", allowed)
    assert not is_allowed("https://demoqa.com/", [])


def test_is_stuck():
    click = parse_action('{"action": "click", "ref": 7}')
    other = parse_action('{"action": "click", "ref": 8}')
    assert is_stuck([click, click, click])
    assert not is_stuck([click, other, click])
    assert not is_stuck([click, click])
