"""LLM chat client supporting the offline mock endpoint and live API mode."""

import os
import time

import requests
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
NO_RETRY_CODES = {400, 401, 404}


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send chat messages to mock_llm or a live endpoint and return the reply text."""
    is_live = os.getenv("LLM_MODE", "").strip().lower() == "live"

    if is_live:
        url = os.getenv("LLM_API_URL", "https://api.openai.com/v1/chat/completions")
        api_key = os.getenv("OPENAI_API_KEY", "")
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    else:
        url = mock_llm.URL
        api_key = os.getenv("OPENAI_API_KEY", "mock-key")
        model = "openai/gpt-4o-mini"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        if is_live:
            resp = requests.post(url, headers=headers, json=payload, timeout=30)
        else:
            resp = mock_llm.post(url, headers=headers, json=payload)

        if resp.status_code == 200:
            body = resp.json()
            choice = body["choices"][0]
            if choice.get("finish_reason") == "length":
                print("Warning: response stopped because max_tokens was reached (finish_reason='length').")
            return choice["message"]["content"]

        if resp.status_code in NO_RETRY_CODES or resp.status_code != 429:
            raise RuntimeError(f"LLM call failed with status {resp.status_code}: {resp.text}")

        if attempt == MAX_RETRIES:
            raise RuntimeError(f"Rate limit (429) persisted after {MAX_RETRIES} retries.")

        time.sleep(BASE_DELAY * (2**attempt))


if __name__ == "__main__":
    mock_llm.reset()
    r_no_auth = mock_llm.post(
        mock_llm.URL,
        headers={"Content-Type": "application/json"},
        json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
    )
    r_bad_url = mock_llm.post(
        mock_llm.URL + "/invalid",
        headers={"Authorization": "Bearer mock-key", "Content-Type": "application/json"},
        json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
    )
    print("(a) No auth status:", r_no_auth.status_code, "| Bad URL status:", r_bad_url.status_code)

    short_reply = call_llm([{"role": "user", "content": "Tell me a long story about television"}], max_tokens=3)
    print("(b) max_tokens=3 reply:", repr(short_reply))

    alone_reply = call_llm([{"role": "user", "content": "What is my name?"}])
    with_history_reply = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Hello Asha."},
        {"role": "user", "content": "What is my name?"},
    ])
    print("(c) Without history:", repr(alone_reply), "| With history:", repr(with_history_reply))

    mock_llm.reset()
    successes = [call_llm([{"role": "user", "content": "ping"}]) for _ in range(30)]
    print("(d) Completed 30 calls successfully:", len(successes))
    