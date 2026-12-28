"""The `rules` command."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Settings, home
from .engine import Answer, Engine, Finder, Turn
from .library import Library
from .models import Embedder, ModelError, OllamaChat, chat_model, chat_models, installed_models
from .pdf import PdfError


def say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def index(library: Library, settings: Settings) -> None:
    embedder = Embedder(settings)
    if not library.missing_vectors(embedder.model):
        return

    def progress(done: int, total: int) -> None:
        print(f"\rIndexing by meaning: {done}/{total}", end="", file=sys.stderr, flush=True)

    try:
        library.embed_missing(embedder.model, embedder.passages, progress)
        say("")
    except ModelError as exc:
        say(f"Search will use words only for now. {exc}")
        say("Run `rules index` once that is fixed.")


def pick_game(library: Library, name: str | None) -> str:
    games = library.games()
    if not games:
        raise ValueError("The library is empty. Add a book with: rules add --game NAME FILE.pdf")
    if name:
        for game in games:
            if game.lower() == name.lower():
                return game
        raise ValueError(f"No game called {name}. You have: {', '.join(games)}")
    if len(games) == 1:
        return games[0]
    raise ValueError(f"Say which game with --game. You have: {', '.join(games)}")


def ask(engine: Engine, question: str, game: str, books, history: list[Turn]) -> Answer:
    shown = set()

    def status(message: str) -> None:
        kind = message.split(" (")[0]  # one line, however often a count changes
        if kind not in shown:
            shown.add(kind)
            say(f"... {message}")

    answer = engine.prepare(question, game, books, history, status)
    for note in answer.notes:
        say(f"Note: {note}")
    for piece in engine.write(answer, game, history, status):
        print(piece, end="", flush=True)
    print("\n")
    for number in sorted(answer.cited):
        if 1 <= number <= len(answer.sources):
            hit = answer.sources[number - 1]
            print(f"  [{number}] {hit.book}, {hit.pages}: {hit.path}")
    for problem in answer.problems():
        print(f"  Warning: {problem}")
    say(answer.timing)
    return answer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rules", description="Ask your RPG rulebooks.")
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("add", help="add rulebook PDFs to a game")
    add.add_argument("files", nargs="+", type=Path)
    add.add_argument("--game", required=True)
    add.add_argument("--supplement", action="store_true", help="these are not core rulebooks")
    add.add_argument("--title", help="name for the book (one file only)")

    commands.add_parser("books", help="list your books")
    remove = commands.add_parser("remove", help="remove a book")
    remove.add_argument("book", type=int, help="its number from `rules books`")
    commands.add_parser("index", help="finish indexing, or index with a new embedding model")

    asking = argparse.ArgumentParser(add_help=False)
    asking.add_argument("--game")
    asking.add_argument("--books", type=int, nargs="+", help="only use these book numbers")
    asking.add_argument("--provider", choices=["ollama", "claude"])
    asking.add_argument("--model", help="model name for the provider")
    one = commands.add_parser("ask", parents=[asking], help="ask one question")
    one.add_argument("question", nargs="+")
    commands.add_parser("chat", parents=[asking], help="ask, with follow-up questions")
    search = commands.add_parser("search", parents=[asking], help="show what a search finds")
    search.add_argument("question", nargs="+")

    change = commands.add_parser("set", help="show or change settings")
    change.add_argument("key", nargs="?")
    change.add_argument("value", nargs="?")
    commands.add_parser("check", help="check the models and how fast they run")
    commands.add_parser("ui", help="open the web page")

    args = parser.parse_args(argv)
    try:
        return run(args)
    except (ValueError, PdfError, ModelError, FileNotFoundError) as exc:
        say(f"Error: {exc}")
        return 1
    except KeyboardInterrupt:
        return 130


def run(args: argparse.Namespace) -> int:
    settings = Settings.load()
    if args.command == "set":
        if args.key and args.value is not None:
            settings.set(args.key, args.value)
            settings.save()
        for key, value in vars(settings).items():
            print(f"{key} = {value}")
        return 0
    if args.command == "ui":
        return open_page()
    if args.command == "check":
        return check(settings)

    library = Library()
    if library.outdated and args.command not in ("books", "remove"):
        say("This version reads PDFs better, so your books are being read again.")
        library.reread(lambda title: say(f"Reading {title}"))
        index(library, settings)
    if args.command == "add":
        if args.title and len(args.files) > 1:
            raise ValueError("--title only works with one file.")
        failed = 0
        kind = "supplement" if args.supplement else "core"
        for file in args.files:
            say(f"Reading {file.name}")
            try:
                book = library.add_book(file, args.game, args.title, kind)
                print(f"Added {book.title} to {book.game}: {book.pages} pages, {book.passages} passages")
            except (ValueError, PdfError, FileNotFoundError) as exc:
                failed += 1
                say(f"Skipped. {exc}")
        index(library, settings)
        return 1 if failed else 0
    if args.command == "books":
        for game in library.games():
            print(game)
            for b in library.books(game):
                print(f"  {b.id}. {b.title} ({b.kind}, {b.pages} pages, {b.passages} passages)")
        return 0
    if args.command == "remove":
        library.remove_book(args.book)
        return 0
    if args.command == "index":
        index(library, settings)
        return 0

    game = pick_game(library, args.game)
    if args.provider:
        settings.provider = args.provider
    if args.model:
        setattr(settings, f"{settings.provider}_model", args.model)
    if args.command == "search":
        books = args.books or [b.id for b in library.books(game)]
        finder = Finder(library, Embedder(settings), books)
        for hit in finder.find([], [" ".join(args.question)], 20_000):
            print(f"\n## {hit.path} ({hit.book}, {hit.pages})\n{hit.text}")
        for note in finder.notes:
            say(f"Note: {note}")
        return 0

    engine = Engine(library, chat_model(settings), Embedder(settings))
    say(f"{game}, answered by {engine.model.name}")
    if args.command == "ask":
        ask(engine, " ".join(args.question), game, args.books, [])
        return 0
    history: list[Turn] = []
    while True:
        try:
            question = input("\n> ").strip()
        except EOFError:
            return 0
        if question in ("quit", "exit"):
            return 0
        if question:
            answer = ask(engine, question, game, args.books, history)
            history.append(Turn(answer.question, answer.text))


def check(settings: Settings) -> int:
    ok = True
    try:
        models = installed_models(settings.ollama_host)
        chat = chat_models(settings.ollama_host)
        print(f"Ollama: running, chat models: {', '.join(chat) or 'none'}")
        if not any(m.split(":")[0] == settings.embed_model or m == settings.embed_model for m in models):
            print(f"Search by meaning: missing. Run: ollama pull {settings.embed_model}")
            ok = False
        else:
            print(f"Search by meaning: ready ({settings.embed_model})")
        if chat and settings.provider == "ollama":
            ok = speed_test(settings) and ok
    except ModelError as exc:
        print(f"Ollama: {exc}")
        ok = False
    if settings.provider == "claude":
        import anthropic

        from .models import _claude_error

        try:
            anthropic.Anthropic().models.retrieve(settings.claude_model)
            print(f"Claude: ready ({settings.claude_model})")
        except (anthropic.AnthropicError, TypeError) as exc:
            print(f"Claude: {_claude_error(exc, settings.claude_model)}")
            ok = False
    print(f"Library: {home()}")
    return 0 if ok else 1


def speed_test(settings: Settings) -> bool:
    model = OllamaChat(settings)
    print(f"Testing {model.name}, which can take a minute if it has to load ...", flush=True)
    question = "Rule: a flanked creature is easier to hit. " * 100 + "Describe flanking in 60 words."
    "".join(model.stream("You are brief.", [{"role": "user", "content": question}]))
    print(f"Speed: {model.timing}")
    if model.timing and model.timing.gpu is not None and model.timing.gpu < 0.99:
        print(
            "  Part of the model is running on the processor, which is much slower. Use a smaller"
            " model, close other apps, or lower the window: rules set ollama_num_ctx 8192"
        )
        return False
    return True


def open_page() -> int:
    from streamlit.web import cli as streamlit

    page = Path(__file__).with_name("page.py")
    sys.argv = [
        "streamlit", "run", str(page),
        "--server.address", "localhost",
        "--server.maxUploadSize", "2000",
        "--browser.gatherUsageStats", "false",
        "--client.toolbarMode", "minimal",
    ]
    return streamlit.main()


if __name__ == "__main__":
    sys.exit(main())
