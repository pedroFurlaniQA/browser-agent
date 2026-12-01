"""Provider-agnostic LLM access through LiteLLM."""
from collections.abc import Callable

ChatFn = Callable[..., str]


def chat(messages: list[dict], *, model: str, timeout: float | None = None) -> str:
    """One completion. Deterministic where the provider allows it, with retries for
    transient errors (rate limits, 5xx); parameters a provider does not support are dropped."""
    from litellm import completion

    response = completion(
        model=model,
        messages=messages,
        timeout=timeout,
        temperature=0,
        num_retries=2,
        drop_params=True,
    )
    return response.choices[0].message.content or ""
