import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from rules_rag.config import Settings
from rules_rag.engine import Answer, Engine, Finder, Lookups, MissingRules, Turn
from rules_rag.library import Library, normalize
from rules_rag.models import ClaudeChat, Embedder, ModelError, chat_model
from rules_rag.pdf import Book, Passage


@pytest.fixture
def library(pdfs):
    lib = Library()
    for key, path in pdfs.items():
        lib.add_book(path, "Emberfall", kind="supplement" if key == "supplement" else "core")
    return lib


class FakeModel:
    name = "fake"
    context_chars = 20_000
    second_look = False
    thinks = False
    timing = None
    spent = None

    def __init__(self, plan=None, missing=None):
        self.replies = {Lookups: plan, MissingRules: missing}
        self.asked = None

    def structured(self, system, messages, schema):
        return self.replies[schema]

    def stream(self, system, messages, status=None):
        self.asked = messages
        yield "You can't stand up "
        yield "[1]."


def test_one_question_draws_on_several_books(library):
    plan = Lookups(question="q", names=["Toppled", "Cinder Troll", "Trip Fighter"], searches=[])
    engine = Engine(library, FakeModel(plan), None)
    answer = engine.prepare("Can I stand up?", "Emberfall")
    assert "".join(engine.write(answer, "Emberfall")) == answer.text
    assert {"Emberfall Players Guide", "Emberfall Monsters", "Embers and Edges"} <= {
        h.book for h in answer.sources
    }
    assert answer.cited == [1] and answer.problems() == []


def test_the_player_is_answered_in_their_own_words(library):
    plan = Lookups(question="Can a toppled creature stand?", names=["Toppled"], searches=[])
    model = FakeModel(plan)
    engine = Engine(library, model, None)
    list(engine.write(engine.prepare("I'm not toppled. Can I stand?", "Emberfall"), "Emberfall"))
    assert model.asked[-1]["content"].endswith("Question: I'm not toppled. Can I stand?")
    past = [Turn("What is toppled?", "On the ground.")]
    answer = engine.prepare("Can it stand?", "Emberfall", history=past)
    list(engine.write(answer, "Emberfall", past))
    asked = model.asked[-1]["content"]
    assert "Question: Can it stand?" in asked and "Can a toppled creature stand?" in asked


def test_books_out_of_play_are_not_used(library):
    core = [b.id for b in library.books() if b.kind == "core"]
    answer = Engine(library, FakeModel(), None).prepare("rolling stance toppled", "Emberfall", core)
    assert answer.sources and all(h.book_id in core for h in answer.sources)


def test_games_are_kept_apart(library, pdfs):
    library.add_book(pdfs["guide"], "Other Game")
    answer = Engine(library, FakeModel(), None).prepare("cinder troll grip", "Other Game")
    assert all(h.text != "" and "Grip" not in h.text for h in answer.sources)


def test_many_supplements_do_not_crowd_out_the_core_rule(tmp_path):
    from sample_books import _write

    lib = Library()
    filler = " It is described at length and mentions other matters of war and weather." * 6
    lib.add_book(
        _write(tmp_path / "core.pdf", [("h1", "Core"), ("h2", "Seized"), ("p", "Core seized rule." + filler)], 1, 10, "C", 1), "G")
    for i in range(12):
        lib.add_book(
            _write(tmp_path / f"s{i}.pdf", [("h1", f"S{i}"), ("h2", f"Seized Seized {i}"), ("p", f"Seized seized option {i}.")], 1, 10, "S", 1),
            "G", kind="supplement")
    ids = [b.id for b in lib.books()]
    found = Finder(lib, None, ids).find([], ["seized"], 5000)
    assert any("Core seized rule" in h.text for h in found[:2])


def test_second_look_adds_what_was_missing(library):
    model = FakeModel(
        Lookups(question="q", names=["Cinder Troll"], searches=[]),
        MissingRules(names=["Falling"], searches=[]),
    )
    model.second_look = True
    model.context_chars = 6000
    answer = Engine(library, model, None).prepare("zzz", "Emberfall")
    assert "Falling" in [h.title for h in answer.sources]
    assert len({h.id for h in answer.sources}) == len(answer.sources)


def test_follow_ups_include_the_conversation(library):
    model = FakeModel()
    engine = Engine(library, model, None)
    history = [Turn("Am I toppled?", "Yes [3].")]
    answer = engine.prepare("And if I'm seized?", "Emberfall", history=history)
    list(engine.write(answer, "Emberfall", history))
    assert model.asked[0]["content"] == "Am I toppled?"
    assert model.asked[1]["content"] == "Yes."


def test_invented_quotes_and_citations_are_flagged(library):
    source = library.hits(library.by_heading("Deep Water", [b.id for b in library.books()]))
    good = Answer("q", source, 'It says "Fire damage is halved, and a scorched creature" [1].')
    bad = Answer("q", source, 'It says "Fire damage is doubled in all deep water" [7].')
    names = Answer("q", source, 'There is no "Shield" spell in any of these passages, so "Shield" is out [1].')
    assert good.problems() == [] and names.problems() == []
    assert len(bad.problems()) == 2


def test_removing_a_book_removes_everything(library):
    for book in library.books():
        library.remove_book(book.id)
    for table in ("passages", "headings", "vectors", "search"):
        assert library.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
    assert list((library.folder / "pdfs").iterdir()) == []


def test_same_book_twice_is_refused(library, pdfs):
    with pytest.raises(ValueError, match="already"):
        library.add_book(pdfs["guide"], "EMBERFALL")


def test_search_by_meaning(library):
    ids = [b.id for b in library.books()]
    embed = lambda texts: np.array(
        [[1, 0] if "deep water" in t.lower() else [0, 1] for t in texts], dtype=np.float32
    )
    library.embed_missing("m", embed)
    assert library.missing_vectors("m") == 0
    best = library.hits(library.by_meaning(np.array([1, 0], dtype=np.float32), "m", ids))[0]
    assert "deep water" in best.text.lower()


def test_without_ollama_search_uses_words(library):
    finder = Finder(library, Embedder(Settings.load()), [b.id for b in library.books()])
    assert finder.find([], ["parting blow"], 5000)
    assert "words only" in finder.notes[-1]
    with pytest.raises(ModelError, match="ollama serve"):
        chat_model(Settings.load())


def test_names_match_plurals_and_punctuation():
    assert normalize("Opportunity Attacks") == normalize("opportunity attack")
    assert normalize("Hunter’s Mark") == normalize("Hunter's Mark")


@pytest.fixture
def claude_server(monkeypatch):
    """Speaks Claude's wire format, so the real client library is exercised."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        status, stop = 200, "end_turn"

        def log_message(self, *args): ...

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append((dict(self.headers), body))
            usage = {"input_tokens": 20_000, "output_tokens": 1000}
            message = {"id": "m", "type": "message", "role": "assistant", "model": body["model"],
                       "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}
            if Handler.status != 200:
                self.reply(json.dumps({"type": "error", "error": {"type": "x", "message": "no"}}))
            elif body.get("stream"):
                events = [
                    {"type": "message_start", "message": message},
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Stay down [1]."}},
                    {"type": "content_block_stop", "index": 0},
                    {"type": "message_delta", "delta": {"stop_reason": Handler.stop, "stop_sequence": None}, "usage": usage},
                    {"type": "message_stop"},
                ]
                self.reply("".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events), "text/event-stream")
            else:
                plan = {"question": "q", "names": ["Toppled"], "searches": []}
                message |= {"content": [{"type": "text", "text": json.dumps(plan)}], "stop_reason": "end_turn"}
                self.reply(json.dumps(message))

        def reply(self, text, kind="application/json"):
            self.send_response(Handler.status)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(text.encode())))
            self.end_headers()
            self.wfile.write(text.encode())

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    yield Handler, seen
    server.shutdown()


def test_claude_requests(library, claude_server):
    handler, seen = claude_server
    model = ClaudeChat(Settings(provider="claude", second_look="off", claude_model="claude-opus-5-6"))
    engine = Engine(library, model, None)
    answer = engine.prepare("Can I stand?", "Emberfall")
    assert "".join(engine.write(answer, "Emberfall")) == "Stay down [1]."
    plan, ruling = seen[0][1], seen[1][1]
    assert plan["output_config"]["format"]["type"] == "json_schema"
    assert ruling["fallbacks"] == "default" and "temperature" not in ruling
    # Planning goes to the cheap model: $0.0025 for it, and $0.10 for the ruling.
    assert (plan["model"], ruling["model"]) == ("claude-haiku-5-5", "claude-opus-5-6")
    assert "About $0.103 of Claude usage" in answer.timing
    assert "toppled creature is on the ground" in ruling["messages"][-1]["content"]

    handler.stop = "refusal"
    with pytest.raises(ModelError, match="declined"):
        list(model.stream("s", [{"role": "user", "content": "q"}]))
    handler.status = 401
    with pytest.raises(ModelError, match="ANTHROPIC_API_KEY"):
        list(model.stream("s", [{"role": "user", "content": "q"}]))


def test_haiku_is_asked_without_a_fallback(library, claude_server):
    _, seen = claude_server
    engine = Engine(library, ClaudeChat(Settings(provider="claude")), None)
    for _ in range(2):  # the cost is for one question, not the whole chat
        answer = engine.prepare("Can I stand?", "Emberfall")
        list(engine.write(answer, "Emberfall"))
        assert "About $0.007 of Claude usage" in answer.timing or "$0.008" in answer.timing
    ruling = seen[-1][1]
    assert ruling["model"] == "claude-haiku-5-5" and "fallbacks" not in ruling


def test_action_marks_and_ranks_are_not_part_of_a_name():
    assert normalize("FIREBALL [two-actions] | SPELL 3") == normalize("Fireball")


@pytest.fixture
def ollama_server(monkeypatch):
    """Speaks Ollama's wire format. Set .thinks to imitate a model that always thinks."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        thinks, vram = False, 100

        def log_message(self, *args): ...

        def do_GET(self):
            self.reply([{"models": [{"model": "m:1", "name": "m:1", "size": 100, "size_vram": Handler.vram}]}])

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if self.path == "/api/show":
                return self.reply([{"model_info": {}, "capabilities": ["completion", "thinking"]}])
            seen.append(body)
            parts = [{"message": {"role": "assistant", "thinking": "hmm " * 100}, "done": False}] * (20 if Handler.thinks else 0)
            text = '{"question": "q", "names": ["Toppled"], "searches": []}' if body.get("format") else "No [1]."
            parts += [
                {"message": {"role": "assistant", "content": text}, "done": False},
                {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
                 "prompt_eval_count": 1000, "prompt_eval_duration": 2_000_000_000,
                 "eval_count": 100, "eval_duration": 4_000_000_000},
            ]
            self.reply(parts)

        def reply(self, parts):
            data = "".join(json.dumps(p) + "\n" for p in parts).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{server.server_port}")
    yield Handler, seen
    server.shutdown()


def test_ollama_does_not_think_unless_asked(library, ollama_server):
    handler, seen = ollama_server
    settings = Settings.load()
    settings.ollama_think = "off"
    engine = Engine(library, chat_model(settings), None)
    answer = engine.prepare("Can I stand?", "Emberfall")
    list(engine.write(answer, "Emberfall"))
    assert [body["think"] for body in seen] == [False, False]
    assert "Read 1,000 tokens (500 tokens/s), wrote 100 (25 tokens/s), 100% on the graphics card by" in answer.timing

    settings.ollama_think = "on"
    list(chat_model(settings).stream("s", [{"role": "user", "content": "q"}]))
    assert seen[-1]["think"] is True


def test_short_thinking_is_stopped_and_answered_from(ollama_server):
    handler, seen = ollama_server
    handler.thinks = True
    settings = Settings.load()
    settings.ollama_think = "short"
    settings.ollama_think_tokens = 5
    model = chat_model(settings)
    asked = [{"role": "user", "content": "Can I stand?"}]
    assert "".join(model.stream("s", asked)) == "No [1]."
    assert [body["think"] for body in seen] == [True, False]
    final = seen[1]["messages"][-1]["content"]
    assert final.startswith("Can I stand?") and "hmm hmm" in final
    assert model.timing.wrote == 105

    settings.ollama_think_tokens = 500  # it finishes by itself first
    assert "".join(chat_model(settings).stream("s", asked)) == "No [1]."
    assert len(seen) == 3


def test_a_model_that_always_thinks_does_not_stall_the_search(library, ollama_server):
    handler, _ = ollama_server
    handler.thinks = True
    answer = Engine(library, chat_model(Settings.load()), None).prepare("parting blow", "Emberfall")
    assert answer.sources and "your wording only" in answer.notes[0]


def test_check_says_when_the_processor_is_doing_the_work(ollama_server, capsys):
    from rules_rag.cli import speed_test

    assert speed_test(Settings.load())
    ollama_server[0].vram = 40
    assert not speed_test(Settings.load())
    assert "40% on the graphics card" in capsys.readouterr().out


def test_books_read_by_an_older_version_are_read_again(library):
    before = [(b.title, b.passages) for b in library.books()]
    library.db.execute("DELETE FROM headings")
    library.db.execute("PRAGMA user_version = 0")
    library.db.commit()
    again = Library()
    assert again.outdated
    again.reread()
    assert not again.outdated and not Library().outdated
    assert [(b.title, b.passages) for b in again.books()] == before
    assert again.by_heading("Toppled", [b.id for b in again.books()])


def test_terms_a_passage_relies_on_are_defined(tmp_path):
    """The rule for darkness says 'hidden'. Only the glossary says what that does."""
    from sample_books import _write

    lib = Library()
    entries = ["Blinded", "Concealed", "Exposed", "Hidden", "Slowed"]
    text = {"Hidden": "Attackers need a DC 11 check and are exposed to you.", "Concealed": "Attackers need a DC 5 check."}
    pad = " This entry is written out at length for the sake of the example." * 12
    lib.add_book(
        _write(tmp_path / "b.pdf", [
            ("h1", "Light"), ("h2", "Darkness"), ("p", "A creature in darkness is hidden." + pad),
            ("h2", "Fog"), ("p", "Fog is wet." + pad), ("h2", "Rain"), ("p", "Rain is wetter." + pad),
            ("h1", "Conditions"), *[x for e in entries for x in (("h2", e), ("p", text.get(e, "Something else.") + pad))],
        ], 2, 9, "B", 1), "G")
    found = Finder(lib, None, [1]).find(["Darkness"], [], 8000)
    titles = [h.title for h in found]
    assert titles[0] == "Darkness" and "Hidden" in titles and "Exposed" in titles
    assert "Concealed" not in titles and "Slowed" not in titles


def test_settings_from_an_older_version_still_load():
    from rules_rag.config import home

    (home() / "settings.json").write_text('{"ollama_think": "auto", "gone": 1}')
    assert Settings.load().ollama_think == "off"


def test_a_section_most_passages_came_from_is_completed(library):
    """The rule that settles a question may share no words with it."""
    texts = {"Dark": "You can't see in gloom.", "Hidden": "A gloom target is hidden.",
             "Aim": "Aim at gloom with a check.", "Hearing": "Noise gives away its square."}
    passages = [
        Passage(t, f"Book > SENSING > {t}", [t], text, 0, 0) for t, text in texts.items()
    ]
    library._store(library.books()[0].id, Book(passages, 1, 0, 0))
    finder = Finder(library, None, [b.id for b in library.books()])
    small = finder.find(["Dark", "Hidden", "Aim"], ["gloom"], 16_000)
    large = finder.find(["Dark", "Hidden", "Aim"], ["gloom"], 60_000)
    assert "Hearing" not in [h.title for h in small]
    assert "Hearing" in [h.title for h in large]
    assert len({h.id for h in large}) == len(large)
