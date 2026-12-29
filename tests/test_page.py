from pathlib import Path

from streamlit.testing.v1 import AppTest

import rules_rag.models
from rules_rag.engine import Lookups
from rules_rag.library import Library

PAGE = str(Path(__file__).parents[1] / "rules_rag" / "page.py")


def test_first_visit_asks_for_books():
    page = AppTest.from_file(PAGE, default_timeout=30).run()
    assert not page.exception
    assert "Add a game" in page.markdown[0].value


def test_asking_a_question(pdfs, monkeypatch):
    library = Library()
    library.add_book(pdfs["players"], "Emberfall")

    class Fake:
        name, context_chars, second_look, thinks, timing, spent = "fake", 20_000, False, False, None, None

        def structured(self, system, messages, schema):
            return Lookups(question=messages[-1]["content"], names=["Toppled"], searches=[])

        def stream(self, system, messages, status=None):
            yield "No [1]."

    monkeypatch.setattr(rules_rag.models, "chat_model", lambda settings: Fake())
    page = AppTest.from_file(PAGE, default_timeout=30).run()
    page.chat_input[0].set_value("Can I stand up?").run()
    assert not page.exception
    assert [m.name for m in page.chat_message] == ["user", "assistant"]
    assert any("No [1]." in m.value for m in page.markdown)
    assert any("Players Guide" in e.label for e in page.expander)
    page.toggle[0].set_value(True).run()
    assert not page.exception


def test_removing_the_last_book_returns_to_the_start(pdfs):
    Library().add_book(pdfs["guide"], "Emberfall")
    page = AppTest.from_file(PAGE, default_timeout=30).run()
    next(b for b in page.button if b.label == "Remove").click().run()
    assert not page.exception
    assert page.selectbox(key="game").value == "Add a new game"
