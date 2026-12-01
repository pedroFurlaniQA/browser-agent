"""Safety rails that do not depend on the browser or the LLM."""
from collections.abc import Hashable, Sequence
from urllib.parse import urlparse


def is_allowed(url: str, allowed_domains: Sequence[str]) -> bool:
    """True if url is http(s) and its host is an allowed domain or a subdomain of one."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or not host:
        return False
    return any(host == d or host.endswith("." + d) for d in allowed_domains)


def is_stuck(history: Sequence[Hashable], window: int = 3) -> bool:
    """True if the last `window` entries are identical, i.e. the agent is looping.

    The loop passes (page fingerprint, action) pairs, so repeating an action only counts
    when the page also looked the same each time: clicking "Add to cart" three times while
    the cart changes is progress, clicking a dead button three times is not.
    """
    if window < 2 or len(history) < window:
        return False
    tail = history[-window:]
    return all(entry == tail[0] for entry in tail)
