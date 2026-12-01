"""Thin Playwright wrapper: turn the page into text the LLM can read, and execute actions."""
import json
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from .actions import Action
from .guards import is_allowed

# Numbers every visible interactive element and tags it with data-agent-ref, so an action
# can point at "ref 3" instead of a selector the model would have to invent.
OBSERVE_JS = """
(textLimit) => {
  document.querySelectorAll('[data-agent-ref]').forEach((el) => el.removeAttribute('data-agent-ref'));
  const selector = 'a[href], button, input, select, textarea, [role="button"], [role="link"], [role="checkbox"], [role="tab"]';
  const elements = [];
  for (const el of document.querySelectorAll(selector)) {
    const box = el.getBoundingClientRect();
    const style = getComputedStyle(el);
    const hidden = box.width === 0 || box.height === 0 || style.visibility === 'hidden' || style.display === 'none';
    if (hidden || el.disabled || el.type === 'hidden') continue;
    const ref = elements.length + 1;
    el.setAttribute('data-agent-ref', String(ref));
    const tag = el.tagName.toLowerCase();
    const label = el.labels && el.labels.length ? el.labels[0].innerText : '';
    const text = tag === 'select' ? '' : el.innerText;
    const name = (el.getAttribute('aria-label') || label || text || el.placeholder || el.name || '')
      .trim().replace(/\\s+/g, ' ').slice(0, 80);
    // never echo what was typed into a password field back into the prompt
    let value = (tag === 'input' || tag === 'textarea') && el.type !== 'password' ? el.value : null;
    let options = null;
    if (tag === 'select') {
      const chosen = el.selectedOptions[0];
      value = chosen ? chosen.text.trim() : '';
      options = Array.from(el.options).map((o) => o.text.trim()).slice(0, 20);
    }
    if (el.type === 'checkbox' || el.type === 'radio') value = el.checked ? 'checked' : 'unchecked';
    elements.push({ ref, kind: tag === 'input' ? 'input:' + el.type : tag, name, value, options });
  }
  const text = document.body.innerText.replace(/\\n\\s*\\n/g, '\\n');
  return { elements, text: text.slice(0, textLimit), truncated: text.length > textLimit };
}
"""

_PASSTHROUGH = ("data:", "blob:", "about:")


class Browser:
    """Use as a context manager. Every request outside `allowed_domains` is aborted."""

    def __init__(
        self,
        allowed_domains: Sequence[str],
        headless: bool = True,
        timeout_ms: int = 5000,
        text_limit: int = 2000,
    ):
        self.allowed_domains = tuple(allowed_domains)
        self.headless = headless
        self.timeout_ms = timeout_ms
        self.text_limit = text_limit
        self._blocked: list[str] = []

    def __enter__(self) -> "Browser":  # noqa: PYI034
        self._playwright = sync_playwright().start()
        try:
            self._browser = self._playwright.chromium.launch(headless=self.headless)
        except Exception:
            self._playwright.stop()
            raise
        context = self._browser.new_context()
        context.route("**/*", self._guard)
        self.page = context.new_page()
        self.page.set_default_timeout(self.timeout_ms)
        return self

    def __exit__(self, *exc) -> None:
        self._browser.close()
        self._playwright.stop()

    def _guard(self, route) -> None:
        url = route.request.url
        if url.startswith(_PASSTHROUGH) or is_allowed(url, self.allowed_domains):
            route.continue_()
        else:
            self._blocked.append(urlparse(url).hostname or url)
            route.abort()

    @property
    def url(self) -> str:
        return self.page.url

    def text(self) -> str:
        return self.page.inner_text("body")

    def goto(self, url: str) -> None:
        if not is_allowed(url, self.allowed_domains):
            raise ValueError(f"{url} is outside the allowed domains {self.allowed_domains}")
        self.page.goto(url, wait_until="domcontentloaded")

    def observe(self) -> str:
        """The URL, title, a numbered list of interactive elements and the visible text."""
        snapshot = self.page.evaluate(OBSERVE_JS, self.text_limit)
        lines = [f"URL: {self.page.url}", f"Title: {self.page.title()}", "Elements:"]
        for el in snapshot["elements"]:
            value = "" if el["value"] is None else f' value="{el["value"]}"'
            options = "" if el["options"] is None else " options=" + json.dumps(el["options"], ensure_ascii=False)
            lines.append(f'[{el["ref"]}] {el["kind"]} "{el["name"]}"{value}{options}')
        if not snapshot["elements"]:
            lines.append("(none)")
        lines += ["Page text:", snapshot["text"]]
        if snapshot["truncated"]:
            lines.append("(page text truncated; scroll or follow a link to read more)")
        return "\n".join(lines)

    def execute(self, action: Action) -> str:
        """Run one action and return a short result string for the next prompt. Never raises
        for a failed action: the model gets the error and can try something else."""
        self._blocked.clear()
        before = self.page.url
        try:
            result = self._dispatch(action)
        except PlaywrightError as exc:
            return f"error: {str(exc).splitlines()[0]}"
        self.page.wait_for_timeout(150)  # let a navigation triggered by the action start
        try:
            self.page.wait_for_load_state("domcontentloaded")
        except PlaywrightError:
            pass
        if self._blocked or not self._on_allowed_page():
            host = self._blocked[0] if self._blocked else urlparse(self.page.url).hostname
            if not self._on_allowed_page():
                self.page.goto(before, wait_until="domcontentloaded")
            return f"blocked: {host} is outside the allowed domains; stayed on {self.page.url}"
        return result

    def _on_allowed_page(self) -> bool:
        return self.page.url == "about:blank" or is_allowed(self.page.url, self.allowed_domains)

    def _target(self, ref):
        target = self.page.locator(f'[data-agent-ref="{ref}"]')
        return target if target.count() == 1 else None

    def _dispatch(self, action: Action) -> str:
        kind = action.kind
        if kind == "navigate":
            url = str(action["url"])
            if not is_allowed(url, self.allowed_domains):
                return f"blocked: {urlparse(url).hostname or url} is outside the allowed domains"
            self.page.goto(url, wait_until="domcontentloaded")
            return f"navigated to {self.page.url}"
        if kind == "back":
            if self.page.go_back(wait_until="domcontentloaded") is None:
                return "error: there is no previous page"
            return f"went back to {self.page.url}"
        if kind == "scroll":
            direction = action["direction"]
            if direction not in ("up", "down"):
                return f"error: scroll direction must be 'up' or 'down', got {direction!r}"
            self.page.mouse.wheel(0, 600 if direction == "down" else -600)
            return f"scrolled {direction}"
        if kind == "press":
            self.page.keyboard.press(str(action["key"]))
            return f"pressed {action['key']}"
        if kind in ("click", "type", "select"):
            ref = action["ref"]
            target = self._target(ref)
            if target is None:
                return f"error: no element with ref {ref} on the current page"
            if kind == "click":
                target.click()
                return f"clicked ref {ref}"
            if kind == "type":
                target.fill(str(action["text"]))
                return f"typed into ref {ref}"
            labels = target.evaluate(
                "el => el.tagName === 'SELECT' ? Array.from(el.options).map((o) => o.text.trim()) : null"
            )
            if labels is None:
                return f"error: ref {ref} is not a dropdown"
            wanted = str(action["option"]).strip().lower()
            match = next((label for label in labels if label.lower() == wanted), None)
            if match is None:
                return f"error: ref {ref} has no option {action['option']!r}; options are {labels}"
            target.select_option(label=match)
            return f"selected {match!r} in ref {ref}"
        return f"error: {kind} cannot be executed"

    def screenshot(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(path))
