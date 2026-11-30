"""Tiny Ollama client. The LLM only writes words; code owns every fact."""
import json

import requests

from . import config


class LLMError(RuntimeError):
    pass


def available() -> bool:
    try:
        return requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=3).ok
    except requests.RequestException:
        return False


def chat(prompt: str, system: str | None = None, json_mode: bool = False,
         temperature: float = 0.3, timeout: int = 120) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}]
    body = {"model": config.OLLAMA_MODEL, "messages": messages, "stream": False,
            "options": {"temperature": temperature}}
    if json_mode:
        body["format"] = "json"
    try:
        r = requests.post(f"{config.OLLAMA_URL}/api/chat", json=body, timeout=timeout)
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
    except (requests.RequestException, KeyError, ValueError) as e:
        raise LLMError(f"Ollama call failed: {e}") from e


def chat_json(prompt: str, system: str | None = None, retries: int = 2) -> dict | list:
    """Ask for JSON; retry on unparseable output; raise LLMError if all attempts fail."""
    last = ""
    for _ in range(retries + 1):
        last = chat(prompt, system=system, json_mode=True)
        try:
            return json.loads(last)
        except json.JSONDecodeError:
            continue
    raise LLMError(f"LLM did not return valid JSON: {last[:200]}")
