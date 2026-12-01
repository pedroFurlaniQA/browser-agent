import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

_TRUE = ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        raise SystemExit(f"{name} must be a whole number, got {value!r}") from None


@dataclass(frozen=True)
class Settings:
    llm_model: str = "anthropic/claude-sonnet-5-5"
    max_steps: int = 15
    headless: bool = True
    allowed_domains: tuple[str, ...] = ()
    call_timeout: float = 60.0
    page_text_chars: int = 2000  # how much visible page text goes into each observation

    @classmethod
    def from_env(cls) -> "Settings":
        domains = os.getenv("ALLOWED_DOMAINS", "")
        return cls(
            llm_model=os.getenv("LLM_MODEL", "").strip() or cls.llm_model,
            max_steps=_int("MAX_STEPS", cls.max_steps),
            headless=os.getenv("HEADLESS", "true").strip().lower() in _TRUE,
            allowed_domains=tuple(d.strip().lower() for d in domains.split(",") if d.strip()),
            call_timeout=float(_int("CALL_TIMEOUT", int(cls.call_timeout))),
            page_text_chars=_int("PAGE_TEXT_CHARS", cls.page_text_chars),
        )
