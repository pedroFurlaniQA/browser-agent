"""Safety rails that do not depend on the browser or the LLM."""
from collections.abc import Sequence
from urllib.parse import urlparse

from .actions import Action


def is_allowed(url: str, allowed_domains: Sequence[str]) -> bool:
    """True if url is http(s) and its host is an allowed domain or a subdomain of one."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or not host:
        return False
    return any(host == d or host.endswith("." + d) for d in allowed_domains)


def is_stuck(history: Sequence[Action], window: int = 3) -> bool:
    """True if the last `window` actions are identical, i.e. the agent is looping."""
    if window < 2 or len(history) < window:
        return False
    tail = history[-window:]
    return all(a == tail[0] for a in tail)
