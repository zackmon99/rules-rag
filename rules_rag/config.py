"""Settings, stored as JSON beside the library so the CLI and the web page agree."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path


def home() -> Path:
    path = Path(os.environ.get("RULES_RAG_HOME", Path.home() / ".rules-rag"))
    path.mkdir(parents=True, exist_ok=True)
    return path


CHOICES = {
    "provider": ("ollama", "claude"),
    "second_look": ("auto", "on", "off"),
    "ollama_think": ("off", "short", "on"),
    "claude_effort": ("low", "medium", "high", "xhigh", "max"),
}


@dataclass
class Settings:
    provider: str = "ollama"  # "ollama" or "claude"
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = ""  # empty: use the first chat model that is installed
    ollama_num_ctx: int = 16384
    # How much rulebook text to send, in characters. A laptop takes a while to
    # read a prompt, and the best passages come first.
    ollama_passages: int = 16000
    # Reasoning models can write thousands of words to themselves before they
    # answer, which takes minutes on a laptop. "short" stops them at a limit and
    # has them answer from what they have, "on" never stops them.
    ollama_think: str = "off"
    ollama_think_tokens: int = 1500  # the limit for "short"
    embed_model: str = "embeddinggemma"  # served by Ollama, used with either provider
    claude_model: str = "claude-haiku-5-5"  # writes the ruling
    # Plans the lookups and checks for missing rules. Those steps read as much
    # text as the ruling does, so an expensive model here doubles the cost.
    claude_helper_model: str = "claude-haiku-5-5"
    claude_passages: int = 60_000  # like ollama_passages; Claude is billed for all of it
    claude_effort: str = "medium"
    # "auto" double-checks for missing rules with Claude but not with local
    # models, where the extra pass is slow. "on" and "off" force it.
    second_look: str = "auto"

    @classmethod
    def load(cls) -> "Settings":
        path = home() / "settings.json"
        saved = json.loads(path.read_text()) if path.exists() else {}
        known = {f.name for f in fields(cls)}
        settings = cls(**{k: v for k, v in saved.items() if k in known})
        for key, allowed in CHOICES.items():  # a choice an older version had
            if getattr(settings, key) not in allowed:
                setattr(settings, key, getattr(cls, key))
        if host := os.environ.get("OLLAMA_HOST"):
            # OLLAMA_HOST is also the server's bind address, which may be 0.0.0.0.
            host = host.replace("0.0.0.0", "localhost")
            settings.ollama_host = host if "://" in host else f"http://{host}"
        return settings

    def save(self) -> None:
        (home() / "settings.json").write_text(json.dumps(asdict(self), indent=2))

    def set(self, key: str, value: str) -> None:
        types = {f.name: type(getattr(self, f.name)) for f in fields(self)}
        if key not in types:
            raise ValueError(f"Unknown setting {key!r}. Choose from: {', '.join(types)}")
        allowed = CHOICES.get(key)
        if allowed and value not in allowed:
            raise ValueError(f"{key} must be one of: {', '.join(allowed)}")
        setattr(self, key, types[key](value))
