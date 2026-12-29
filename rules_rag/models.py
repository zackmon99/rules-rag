"""The two ways to answer: a local Ollama model, or Claude."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Protocol, TypeVar

import anthropic
import numpy as np
import ollama
from pydantic import BaseModel, ValidationError

from .config import Settings

T = TypeVar("T", bound=BaseModel)
Messages = list[dict[str, str]]
Status = Callable[[str], None]


@dataclass
class Timing:
    """What one reply cost, as the model reported it."""

    read: int  # tokens
    read_seconds: float
    wrote: int  # tokens, including any thinking
    write_seconds: float
    gpu: float | None  # share of the model held in graphics memory

    def __str__(self) -> str:
        speed = lambda n, s: f"{n / s:.0f} tokens/s" if s > 0 else "from cache"
        text = (
            f"Read {self.read:,} tokens ({speed(self.read, self.read_seconds)}), "
            f"wrote {self.wrote:,} ({speed(self.wrote, self.write_seconds)})"
        )
        return text if self.gpu is None else f"{text}, {self.gpu:.0%} on the graphics card by Ollama's count"


def ignore(message: str) -> None:
    pass


# Dollars per million tokens, read and written, as of December 2026. For an
# estimate only: the Console has the real bill.
CLAUDE_PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-opus-5-6": (4.00, 20.00),
}


class ModelError(Exception):
    """The model can't answer, with a message meant for the person."""


class ChatModel(Protocol):
    name: str
    context_chars: int  # how much rulebook text to send with a question
    second_look: bool
    thinks: bool  # whether it reasons before it writes
    timing: Timing | None  # of the latest streamed reply
    spent: float | None  # dollars since it was last set to 0, None if free or unknown

    def structured(self, system: str, messages: Messages, schema: type[T]) -> T | None:
        """Fill in the schema, or return None if the model could not."""

    def stream(
        self, system: str, messages: Messages, status: Status = ignore
    ) -> Iterator[str]: ...


# --- Ollama ----------------------------------------------------------------


def _ollama_error(exc: Exception, host: str, model: str) -> ModelError:
    if isinstance(exc, ollama.ResponseError):
        if exc.status_code == 404:
            return ModelError(f"Ollama doesn't have {model}. Get it with: ollama pull {model}")
        return ModelError(f"Ollama reported a problem with {model}: {exc.error}")
    return ModelError(f"Could not reach Ollama at {host}. Is it running? Start it with: ollama serve")


OLLAMA_ERRORS = (ollama.ResponseError, ConnectionError, OSError)


class OllamaChat:
    spent = None

    def __init__(self, settings: Settings):
        self.host = settings.ollama_host
        self.client = ollama.Client(host=self.host)
        self.name = settings.ollama_model or self._first_installed()
        self.num_ctx = settings.ollama_num_ctx
        # Leave room for the instructions, the conversation and the answer.
        # Rulebook text runs at about 3.5 characters a token.
        self.context_chars = max(6000, min(settings.ollama_passages, (self.num_ctx - 5000) * 3))
        self.timing = None
        self.second_look = settings.second_look == "on"
        self.thinks = settings.ollama_think in ("short", "on") and self._can_think()
        self.think_limit = settings.ollama_think_tokens if settings.ollama_think == "short" else None

    def _first_installed(self) -> str:
        if chat := chat_models(self.host):
            return chat[0]
        raise ModelError(
            "Ollama has no chat model yet. Get one with, for example: ollama pull qwen3.5:9b"
        )

    def _can_think(self) -> bool:
        try:
            return "thinking" in (self.client.show(self.name).capabilities or [])
        except OLLAMA_ERRORS as exc:
            raise _ollama_error(exc, self.host, self.name) from exc

    def _options(self, **extra) -> dict:
        # Without num_ctx, Ollama may use a small window and silently drop the
        # start of the prompt.
        return {"num_ctx": self.num_ctx, **extra}

    def structured(self, system, messages, schema):
        try:
            text, thought = "", 0
            for part in self.client.chat(
                model=self.name,
                messages=[{"role": "system", "content": system}, *messages],
                stream=True,
                format=schema.model_json_schema(),
                think=False,
                options=self._options(temperature=0, num_predict=1000),
            ):
                text += part.message.content or ""
                thought += len(part.message.thinking or "")
                if thought > 1500:
                    return None  # it thinks even when told not to: not worth the wait
        except OLLAMA_ERRORS as exc:
            raise _ollama_error(exc, self.host, self.name) from exc
        try:
            return schema.model_validate_json(text)
        except ValidationError:
            return None

    def stream(self, system, messages, status=ignore):
        self.timing = None
        thoughts: list[str] = []  # one piece is about one token
        started = 0.0
        messages = [{"role": "system", "content": system}, *messages]
        try:
            for part in self._chat(messages, think=self.thinks):
                if part.message.thinking:
                    started = started or time.monotonic()
                    thoughts.append(part.message.thinking)
                    words = len("".join(thoughts).split()) // 50 * 50
                    status(f"{self.name} is thinking it through ({words} words so far)")
                    if self.think_limit and len(thoughts) >= self.think_limit:
                        break
                yield from self._text(part)
            else:
                return
            # It reached the limit. Have it answer from its unfinished notes.
            thought_for = time.monotonic() - started
            status(f"{self.name} is writing the ruling")
            notes = f"{messages[-1]['content']}\n\n{NOTES}\n<notes>\n{''.join(thoughts)}\n</notes>"
            for part in self._chat([*messages[:-1], {"role": "user", "content": notes}], think=False):
                yield from self._text(part)
            if self.timing:
                self.timing.wrote += len(thoughts)
                self.timing.write_seconds += thought_for
        except OLLAMA_ERRORS as exc:
            raise _ollama_error(exc, self.host, self.name) from exc

    def _chat(self, messages, think: bool):
        return self.client.chat(
            model=self.name, messages=messages, stream=True, think=think,
            options=self._options(temperature=0.2),
        )

    def _text(self, part) -> Iterator[str]:
        if part.message.content:
            yield part.message.content
        if part.done:
            self.timing = Timing(
                part.prompt_eval_count or 0, (part.prompt_eval_duration or 0) / 1e9,
                part.eval_count or 0, (part.eval_duration or 0) / 1e9,
                gpu_share(self.client, self.name),
            )
            if part.done_reason == "length":
                yield "\n\n*(The answer was cut off. Raise `ollama_num_ctx` in the settings.)*"


NOTES = """\
Below are your own working notes on this question. They were cut off, so they may be \
unfinished. Check them against the passages, finish the reasoning, and write the answer \
now. Don't mention the notes."""


def gpu_share(client: ollama.Client, model: str) -> float | None:
    """How much of a loaded model Ollama says is in graphics memory.

    On some Intel servers with no graphics card it reports a share anyway,
    because it counts a special processor buffer.
    """
    try:
        for m in client.ps().models:
            if m.model in (model, f"{model}:latest") and m.size:
                return (m.size_vram or 0) / m.size
    except OLLAMA_ERRORS:
        pass
    return None


def installed_models(host: str) -> list[str]:
    try:
        return [m.model for m in ollama.Client(host=host).list().models if m.model]
    except OLLAMA_ERRORS as exc:
        raise _ollama_error(exc, host, "") from exc


def chat_models(host: str) -> list[str]:
    return [m for m in installed_models(host) if not any(k in m for k in ("embed", "bge", "minilm"))]


class Embedder:
    """Search by meaning. Runs in Ollama whichever model writes the answers."""

    def __init__(self, settings: Settings):
        self.model = settings.embed_model
        self.host = settings.ollama_host
        self.client = ollama.Client(host=self.host)

    def _embed(self, texts: list[str]) -> np.ndarray:
        try:
            reply = self.client.embed(model=self.model, input=texts)
        except OLLAMA_ERRORS as exc:
            raise _ollama_error(exc, self.host, self.model) from exc
        vectors = np.array(reply.embeddings, dtype=np.float32)
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)

    # Some embedding models are trained with a prefix that says what the text is.
    def passages(self, texts: list[str]) -> np.ndarray:
        if "nomic" in self.model:
            texts = [f"search_document: {t}" for t in texts]
        elif "embeddinggemma" in self.model:
            texts = [f"title: none | text: {t}" for t in texts]
        return self._embed(texts)

    def queries(self, texts: list[str]) -> np.ndarray:
        if "nomic" in self.model:
            texts = [f"search_query: {t}" for t in texts]
        elif "embeddinggemma" in self.model:
            texts = [f"task: search result | query: {t}" for t in texts]
        return self._embed(texts)


# --- Claude ----------------------------------------------------------------


def _claude_error(exc: Exception, model: str) -> ModelError:
    if isinstance(exc, anthropic.AuthenticationError):
        return ModelError("Claude rejected the sign-in. Check ANTHROPIC_API_KEY.")
    if isinstance(exc, anthropic.PermissionDeniedError):
        return ModelError(f"This Claude account may not use {model}.")
    if isinstance(exc, anthropic.NotFoundError):
        return ModelError(f"Claude has no model called {model}.")
    if isinstance(exc, anthropic.RateLimitError):
        return ModelError("Claude is rate limiting this account. Wait a minute and ask again.")
    if isinstance(exc, anthropic.APIStatusError):
        return ModelError(f"Claude returned an error ({exc.status_code}): {exc.message}")
    if isinstance(exc, anthropic.APIConnectionError):
        return ModelError("Could not reach Claude. Check the internet connection.")
    return ModelError(
        "No Claude sign-in was found. Set ANTHROPIC_API_KEY, or run: ant auth login"
    )


class ClaudeChat:
    def __init__(self, settings: Settings):
        self.name = settings.claude_model
        self.helper = settings.claude_helper_model
        self.spent = 0.0
        self.effort = settings.claude_effort
        self.thinks = True
        self.timing = None
        self.context_chars = max(6000, settings.claude_passages)
        self.second_look = settings.second_look != "off"
        self.client = anthropic.Anthropic()

    def _bill(self, model: str, usage) -> None:
        if model not in CLAUDE_PRICES:
            self.spent = None
        if self.spent is not None:
            read, wrote = CLAUDE_PRICES[model]
            self.spent += (usage.input_tokens * read + usage.output_tokens * wrote) / 1e6

    def structured(self, system, messages, schema):
        try:
            reply = self.client.messages.parse(
                model=self.helper,
                max_tokens=8000,
                system=system,
                messages=messages,
                output_config={"effort": "low"},
                output_format=schema,
            )
        except ValidationError:
            return None
        except (anthropic.AnthropicError, TypeError) as exc:
            raise _claude_error(exc, self.helper) from exc
        self._bill(self.helper, reply.usage)
        return reply.parsed_output if reply.stop_reason == "end_turn" else None

    def stream(self, system, messages, status=ignore):
        # If a safety check wrongly declines a question about combat, let the API
        # retry it on another Claude model. Haiku has no such retry.
        retry = {} if "haiku" in self.name else {
            "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default",
        }
        try:
            with self.client.beta.messages.stream(
                model=self.name,
                max_tokens=32000,
                system=system,
                messages=messages,
                output_config={"effort": self.effort},
                **retry,
            ) as stream:
                yield from stream.text_stream
                final = stream.get_final_message()
        except (anthropic.AnthropicError, TypeError) as exc:
            raise _claude_error(exc, self.name) from exc
        self._bill(self.name, final.usage)
        if final.stop_reason == "refusal":
            raise ModelError(
                "Claude declined to answer this question. Try rewording it, or another Claude model."
            )
        if final.stop_reason == "max_tokens":
            yield "\n\n*(The answer was cut off at the length limit.)*"


def chat_model(settings: Settings) -> ChatModel:
    return ClaudeChat(settings) if settings.provider == "claude" else OllamaChat(settings)
