import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_model: str = "anthropic/claude-sonnet-5-5"
    max_steps: int = 15
    headless: bool = True
    allowed_domains: tuple[str, ...] = ()
    call_timeout: float = 60.0

    @classmethod
    def from_env(cls) -> "Settings":
        domains = os.getenv("ALLOWED_DOMAINS", "")
        return cls(
            llm_model=os.getenv("LLM_MODEL", cls.llm_model),
            max_steps=int(os.getenv("MAX_STEPS", cls.max_steps)),
            headless=os.getenv("HEADLESS", "true").lower() == "true",
            allowed_domains=tuple(d.strip().lower() for d in domains.split(",") if d.strip()),
            call_timeout=float(os.getenv("CALL_TIMEOUT", cls.call_timeout)),
        )
