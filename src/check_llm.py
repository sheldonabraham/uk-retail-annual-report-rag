"""Quick check that the LLM provider works before a long evaluation run.

Makes two tiny test calls (plain, then JSON mode) and prints the provider's full error
message if anything fails. Run:  python -m src.check_llm
"""
import sys

from src import config


def describe(exc: Exception) -> str:
    parts = [f"{type(exc).__name__}: {exc}"]
    for attr in ("status_code", "body"):
        if getattr(exc, attr, None) is not None:
            parts.append(f"{attr}: {getattr(exc, attr)}")
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            parts.append(f"response: {resp.text[:1000]}")
        except Exception:
            pass
    return "\n  ".join(parts)


def main() -> int:
    print(f"Model: {config.LLM_MODEL}")
    import groq
    print(f"groq package version: {groq.__version__}")
    client = groq.Groq()

    try:
        ids = sorted(m.id for m in client.models.list().data)
        print("Models your key can use:", ", ".join(ids))
        if config.LLM_MODEL not in ids:
            print(f"WARNING: {config.LLM_MODEL} is not in that list.")
    except Exception as exc:
        print("Could not list models:\n  " + describe(exc))

    ok = True
    tests = [
        ("plain call", {}),
        ("JSON mode call", {"response_format": {"type": "json_object"}}),
    ]
    for name, extra in tests:
        try:
            r = client.chat.completions.create(
                model=config.LLM_MODEL,
                max_tokens=config.LLM_MAX_TOKENS,
                messages=[{"role": "user", "content": 'Reply with JSON only: {"ok": true}'}],
                **extra, extra_body={"reasoning_effort": "low"} if "gpt-oss" in config.LLM_MODEL else {},
            )
            content = r.choices[0].message.content
            if not content:
                raise RuntimeError("Model returned an empty answer (it may have run out of tokens while thinking)")
            print(f"{name}: OK -> {content!r}  (tokens in/out: {r.usage.prompt_tokens}/{r.usage.completion_tokens})")
        except Exception as exc:
            ok = False
            print(f"{name}: FAILED\n  " + describe(exc))
    print("CHECK PASSED" if ok else "CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
