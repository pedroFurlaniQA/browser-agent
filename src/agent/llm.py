"""Provider-agnostic LLM access through LiteLLM."""
from collections.abc import Callable

ChatFn = Callable[..., str]


def chat(messages: list[dict], *, model: str, timeout: float | None = None) -> str:
    from litellm import completion

    response = completion(model=model, messages=messages, timeout=timeout)
    return response.choices[0].message.content
