"""Character-oriented chat over user-supplied series context."""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _generator(model_path: str):
    try:
        import torch
        from transformers import pipeline
        return pipeline("text-generation", model=model_path, device=0 if torch.cuda.is_available() else -1)
    except Exception as exc:
        raise RuntimeError(f"Could not load the chat model: {exc}") from exc


def respond(message: str, history: list[dict], character: str, context: str,
            model_path: str = "HuggingFaceTB/SmolLM2-360M-Instruct") -> str:
    """Generate an in-character reply using bounded context and recent history.

    History entries use Hugging Face chat roles (``user`` or ``assistant``)
    and a string ``content``. Models are loaded only on the first call.
    """
    if not message.strip():
        raise ValueError("message must not be empty")
    if not character.strip():
        raise ValueError("character must not be empty")
    if not model_path.strip():
        raise ValueError("model path must not be empty")
    if len(message) > 4000:
        raise ValueError("message must be at most 4000 characters")
    messages = [{"role": "system", "content": (
        f"You are roleplaying as {character.strip()[:200]}. Respond in character, "
        "using the following user-provided context as background. Do not invent "
        "facts when the context is insufficient.\n\nContext:\n" + context[:6000]
    )}]
    recent = []
    budget = 6000
    for entry in reversed(history):
        if not isinstance(entry, dict) or entry.get("role") not in {"user", "assistant"} or not isinstance(entry.get("content"), str):
            raise ValueError("Each history entry must have a user or assistant role and string content")
        content = entry["content"]
        if not content.strip():
            continue
        if budget <= 0 or len(recent) >= 20:
            break
        content = content[-budget:]
        recent.append({"role": entry["role"], "content": content})
        budget -= len(content)
    messages.extend(reversed(recent))
    messages.append({"role": "user", "content": message})
    try:
        output = _generator(model_path.strip())(messages, max_new_tokens=256, do_sample=True,
                                               temperature=0.6, top_p=0.9, return_full_text=False)
        generated = output[0]["generated_text"]
        if isinstance(generated, list):
            generated = generated[-1]["content"]
        return generated.strip()
    except Exception as exc:
        raise RuntimeError(f"Chat response generation failed: {exc}") from exc
