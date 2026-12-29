"""The web page. Start it with `rules ui`."""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import streamlit as st

from rules_rag.config import Settings
from rules_rag.engine import Answer, Engine, Turn
from rules_rag.library import Library, title_from_file
from rules_rag.models import CLAUDE_PRICES, Embedder, ModelError, chat_model, chat_models
from rules_rag.pdf import PdfError

NEW_GAME = "Add a new game"

st.set_page_config(page_title="Rules referee", page_icon="🎲", layout="centered")
library = Library()
settings = Settings.load()


def show_sources(answer: Answer, key: str) -> None:
    for problem in answer.problems():
        st.warning(problem)
    if answer.timing:
        st.caption(answer.timing)
    cited = [n for n in sorted(answer.cited) if 1 <= n <= len(answer.sources)]
    for number in cited:
        hit = answer.sources[number - 1]
        with st.expander(f"[{number}] {hit.book}, {hit.pages}: {hit.title}"):
            st.caption(hit.path)
            st.text(hit.text)
            if st.toggle("Show the page", key=f"{key}-{number}"):
                for page in range(hit.page_start, hit.page_end + 1):
                    st.image(library.page_image(hit, page))
    others = [h for n, h in enumerate(answer.sources, 1) if n not in cited]
    if others:
        with st.expander(f"{len(others)} more passages it was given but didn't cite"):
            for hit in others:
                st.markdown(f"**{hit.title or hit.book}** ({hit.book}, {hit.pages})")
                st.text(hit.text)


def index_books() -> None:
    embedder = Embedder(settings)
    bar = st.progress(0.0, "Indexing")
    try:
        library.embed_missing(
            embedder.model,
            embedder.passages,
            lambda done, total: bar.progress(done / total, f"Indexing {done} of {total} passages"),
        )
    except ModelError as exc:
        st.session_state.notice = f"Books are searchable by words only for now. {exc}"
    bar.empty()


def add_books(game: str, files, kind: str) -> None:
    problems = []
    for file in files:
        with st.spinner(f"Reading {file.name}"), tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "upload.pdf"
            path.write_bytes(file.getbuffer())
            try:
                library.add_book(path, game, title_from_file(file.name), kind)
            except (ValueError, PdfError) as exc:
                problems.append(str(exc).replace("upload.pdf", file.name))
    index_books()
    if problems:
        st.session_state.notice = " ".join(problems)


if library.outdated:
    with st.spinner("This version reads PDFs better, so your books are being read again."):
        library.reread()
    index_books()

with st.sidebar:
    games = library.games()
    # A widget's value can only be set before it is drawn, hence next_game.
    if (upcoming := st.session_state.pop("next_game", None)) in [*games, NEW_GAME]:
        st.session_state.game = upcoming
    choice = st.selectbox("Game", [*games, NEW_GAME], key="game")
    adding = choice == NEW_GAME
    book_ids: list[int] = []
    if not adding:
        st.subheader("Books in play")
        for book in library.books(choice):
            label = book.title if book.kind == "core" else f"{book.title} (supplement)"
            if st.checkbox(label, value=True, key=f"book-{book.id}"):
                book_ids.append(book.id)

    with st.expander("Add books", expanded=adding):
        with st.form("add", clear_on_submit=True, border=False):
            name = st.text_input("Game name") if adding else choice
            files = st.file_uploader("Rulebook PDFs", type="pdf", accept_multiple_files=True)
            kind = st.radio(
                "These are", ["core", "supplement"], horizontal=True,
                help="Core books hold the base rules. Supplements add or change options.",
            )
            if st.form_submit_button("Add"):
                if name.strip() and files:
                    add_books(name, files, kind)
                    if added := library.books(name.strip()):
                        st.session_state.next_game = added[0].game
                    st.rerun()
                st.error("Give a game name and at least one PDF.")

    if not adding:
        with st.expander("Remove a book"):
            titles = {b.id: b.title for b in library.books(choice)}
            gone = st.selectbox("Book", titles, format_func=titles.get)
            if st.button("Remove"):
                library.remove_book(gone)
                st.session_state.next_game = choice if library.books(choice) else NEW_GAME
                st.rerun()

    st.subheader("Answered by")
    before = replace(settings)
    providers = {"ollama": "Ollama (local)", "claude": "Claude"}
    settings.provider = st.radio(
        "Model", list(providers), format_func=providers.get, label_visibility="collapsed",
        index=list(providers).index(settings.provider),
    )
    if settings.provider == "ollama":
        try:
            options = chat_models(settings.ollama_host)
            current = settings.ollama_model
            settings.ollama_model = st.selectbox(
                "Ollama model", options, index=options.index(current) if current in options else 0
            ) or ""
            modes = {"off": "Off", "short": "Short", "on": "Unlimited"}
            settings.ollama_think = st.radio(
                "Thinking first", list(modes), format_func=modes.get, horizontal=True,
                index=list(modes).index(settings.ollama_think),
                help="More thinking is slower but better when several rules interact."
                " Unlimited can take many minutes.",
            )
        except ModelError as exc:
            st.error(str(exc))
    else:
        options = list(dict.fromkeys([*CLAUDE_PRICES, settings.claude_model]))
        settings.claude_model = st.selectbox(
            "Claude model", options, index=options.index(settings.claude_model),
            help="Haiku is by far the cheapest and Opus the strongest."
            " Each answer shows about what it cost.",
        )
        st.caption("The matching rulebook passages are sent to Anthropic with each question.")
    if before != settings:
        settings.save()

    if library.missing_vectors(settings.embed_model) and st.button("Finish indexing"):
        index_books()
        st.rerun()

st.title("Rules referee")
if notice := st.session_state.pop("notice", None):
    st.warning(notice)
if adding:
    st.write("Add a game and its rulebook PDFs in the sidebar to start.")
    st.stop()

chats = st.session_state.setdefault("chats", {})
chat: list[tuple[str, Answer]] = chats.setdefault(choice, [])
if chat and st.button("New conversation"):
    chat.clear()
    st.rerun()
for i, (asked, answer) in enumerate(chat):
    st.chat_message("user").write(asked)
    with st.chat_message("assistant"):
        st.markdown(answer.text)
        show_sources(answer, f"{choice}-{i}")

if question := st.chat_input(f"Ask about combat in {choice}", disabled=not book_ids):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        history = [Turn(a.question, a.text) for _, a in chat]
        try:
            engine = Engine(library, chat_model(settings), Embedder(settings))
            progress = st.status("Looking up the rules")
            status = lambda message: progress.update(label=message)
            answer = engine.prepare(question, choice, book_ids, history, status)
            for note in answer.notes:
                st.info(note)
            st.write_stream(engine.write(answer, choice, history, status))
        except (ModelError, ValueError) as exc:
            st.error(str(exc))
            st.stop()
    chat.append((question, answer))
    st.rerun()
