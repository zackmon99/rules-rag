"""Answer a rules question: plan the lookups, find the rules, then rule on it.

A combat question usually needs several rules at once (a condition, an action,
a spell, a monster's trait), often from different books. One search for the
whole question finds whichever rule its wording is closest to, so the question
is first broken into one lookup per rule.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from .library import BookInfo, Hit, Library, normalize
from .models import ChatModel, Embedder, ModelError, Status, ignore


class Lookups(BaseModel):
    """What to look up in the rulebooks."""

    question: str = Field(description="The question rewritten to stand on its own")
    names: list[str] = Field(
        description="Rules terms to find by heading: conditions, actions, spells, feats,"
        " weapons, monsters. Singular, as a rulebook would title them."
    )
    searches: list[str] = Field(
        description="Short searches, one for each separate rule the answer depends on"
    )


class MissingRules(BaseModel):
    """Rules the answer still needs that are not in the passages."""

    names: list[str] = Field(description="Rules terms to find by heading. Empty if none.")
    searches: list[str] = Field(description="Short searches for missing rules. Empty if none.")


PLAN_PROMPT = """\
You prepare lookups in tabletop RPG rulebooks. You do not answer the question.
The game is {game}. The books are:
{books}

Break the player's question into the separate rules needed to settle it: each \
condition, action, spell, weapon property, feat, monster and general combat rule \
involved. Include the state each creature ends up in, such as what it can't see, reach \
or do, and the rule for acting on a creature in that state. If it matters who can \
perceive whom, include the rules for every sense they have, not only sight. Use this game's own terms, \
and leave out the game's name. Give at most 8 names and at most 6 searches. If the question continues the conversation, rewrite it so \
it stands on its own; otherwise repeat it unchanged."""

ANSWER_PROMPT = """\
You are the rules referee for a table playing {game}. Players ask about combat \
situations, and you rule using only the numbered rulebook passages they give you.

How to rule:
- Use only what the passages say. You may remember other editions or games; their \
rules differ, so never fill a gap from memory. If a rule you need is missing, say \
which one and what it would change.
- Take the situation exactly as the player describes it: who is where, what lies \
between them, and what each can see or reach.
- Similar rules have different effects. When a passage gives a creature a named \
condition, use the passage that defines that condition, not one for a similar name.
- When a rule allows two outcomes, such as one condition or another, look for the \
passage that decides between them. Say which one normally applies in this situation \
and rule on that. Then say what would make it the other.
- When one creature can't see another, check what its other senses tell it, and do this \
for both sides. Then apply every effect of the conditions each side ends up with.
- Check that a rule covers what is being done. A rule about casting spells does not \
limit weapon attacks. When one passage says how to attempt something, such as with a \
check, don't rule it impossible because of another.
- Work through the situation in the order it happens at the table. Check every \
condition, modifier and exception that applies to each creature, and how they \
combine or cancel. When numbers are given, do the arithmetic, and say what the dice \
themselves must show once bonuses are added.
- A specific rule beats a general one. A supplement adds to or changes the core \
rules only where it says so. If two books disagree, say so and cite both.
- When the rules are silent or unclear, say that it is the game master's call and \
give the most reasonable reading.
- Passages come from PDFs, so tables may look rough. If a value is unreadable, say so.

"""

RULING_FIRST = """\
How to write it:
- Start with the ruling in one or two sentences.
- Then explain the steps briefly. Cite the passage for every rule, like [2] or [1][4].
- End with any assumption that would change the ruling. Leave this out if there is none."""

# A model that doesn't think first commits to whatever it writes first, so it has
# to reach the ruling through the steps.
RULING_LAST = """\
How to write it:
- Do not state the ruling first. Start with one sentence on where everyone is and what \
is in the way.
- Then work through the steps briefly, one rule each. Cite the passage for every rule, \
like [2] or [1][4].
- Finish with a line that starts with "**Ruling:**" and says in one to three sentences \
what the player must do, with the numbers. It must follow from the steps."""

SECOND_LOOK = """\
Before answering, check whether the passages above contain every rule needed. \
Passages often refer to rules defined elsewhere. List only rules that are needed \
and missing. Leave both lists empty if nothing is missing."""


@dataclass
class Turn:
    question: str
    answer: str


@dataclass
class Answer:
    question: str
    sources: list[Hit]
    text: str = ""
    notes: list[str] = field(default_factory=list)
    seconds: float = 0
    timing: str = ""
    asked: str = ""  # the player's own words, when question is a restatement

    @property
    def cited(self) -> list[int]:
        """The numbers of the passages the answer cites, in order."""
        found = [int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", self.text)
                 for n in group.split(",")]
        return list(dict.fromkeys(found))

    def problems(self) -> list[str]:
        """Things in the answer that don't match its sources."""
        out = []
        if bad := [n for n in self.cited if not 1 <= n <= len(self.sources)]:
            out.append(f"It cites passages that don't exist: {', '.join(map(str, bad))}.")
        if self.text and self.sources and not self.cited:
            out.append("It doesn't cite any passage, so check it against the book.")
        squash = lambda s: re.sub(r"[\W_]+", " ", s.lower()).strip()
        everything = squash(" ".join(f"{h.path} {h.text}" for h in self.sources) + self.question)
        quotes = re.findall(r"“([^”\n]*)”|\"([^\"\n]*)\"", self.text)
        for quote in (q for pair in quotes for q in pair if len(q) >= 25):
            parts = [squash(p) for p in re.split(r"\.\.\.|…|\[[^\]]*\]", quote)]
            if any(p and p not in everything for p in parts):
                out.append(f"This quote isn't word for word in the sources: “{quote}”")
        return out


class Engine:
    def __init__(self, library: Library, model: ChatModel, embedder: Embedder | None):
        self.library = library
        self.model = model
        self.embedder = embedder

    def prepare(
        self,
        question: str,
        game: str,
        book_ids: list[int] | None = None,
        history: list[Turn] = (),
        status: Status = ignore,
    ) -> Answer:
        """Find the passages. Follow with write() to get the ruling."""
        started = time.monotonic()
        if self.model.spent is not None:
            self.model.spent = 0.0
        books = [b for b in self.library.books(game) if book_ids is None or b.id in book_ids]
        if not books:
            raise ValueError(f"No books to search for {game}. Add one first.")
        ids = [b.id for b in books]
        finder = Finder(self.library, self.embedder, ids)

        status("Working out which rules apply")
        plan = self.model.structured(
            PLAN_PROMPT.format(game=game, books=_book_list(books)),
            [*_past(history), {"role": "user", "content": question}],
            Lookups,
        )
        # Only a follow-up needs restating. A restatement can lose a detail, such
        # as who is standing where.
        standalone = (history and plan and plan.question.strip()) or question
        if plan is None:
            finder.notes.append(
                "The model couldn't break the question down, so the search used your wording only."
            )
        names = plan.names[:8] if plan else []
        searches = [question, *(plan.searches[:6] if plan else [])]
        if standalone != question:
            searches.insert(0, standalone)

        status("Searching the books")
        finder.question = standalone
        budget = self.model.context_chars
        extra = budget // 4 if self.model.second_look else 0
        found = finder.find(names, searches, budget - extra)
        answer = Answer(standalone, found, asked=question, notes=finder.notes)

        if self.model.second_look and found:
            status("Checking for missing rules")
            missing = self.model.structured(
                self._instructions(game),
                [{"role": "user", "content": f"{_ask(answer)}\n\n{SECOND_LOOK}"}],
                MissingRules,
            )
            if missing and (missing.names or missing.searches):
                answer.sources += finder.find(
                    missing.names[:8], missing.searches[:6], extra, {h.id for h in found}
                )
        answer.seconds = time.monotonic() - started
        return answer

    def _instructions(self, game: str) -> str:
        style = RULING_FIRST if self.model.thinks else RULING_LAST
        return f"{ANSWER_PROMPT.format(game=game)}\n{style}"

    def write(
        self, answer: Answer, game: str, history: list[Turn] = (), status: Status = ignore
    ) -> Iterator[str]:
        """Stream the ruling, collecting it in answer.text."""
        if not answer.sources:
            answer.text = "I found nothing about this in the selected books."
            yield answer.text
            return
        status(f"Asking {self.model.name} for a ruling on {len(answer.sources)} passages")
        started = time.monotonic()
        messages = [*_past(history), {"role": "user", "content": _ask(answer)}]
        for piece in self.model.stream(self._instructions(game), messages, status):
            answer.text += piece
            yield piece
        total = time.monotonic() - started
        answer.timing = (
            f"{answer.seconds + total:.0f} seconds: {answer.seconds:.0f} finding the rules, "
            f"{total:.0f} on the ruling."
        )
        if self.model.timing:
            answer.timing += f" {self.model.timing}."
        if self.model.spent:
            answer.timing += f" About ${self.model.spent:.3f} of Claude usage."


class Finder:
    """Combines three searches: by heading, by words and by meaning."""

    def __init__(self, library: Library, embedder: Embedder | None, book_ids: list[int]):
        self.library = library
        self.embedder = embedder
        self.book_ids = book_ids
        self.core = {b.id for b in library.books() if b.kind == "core" and b.id in book_ids}
        self.notes: list[str] = []
        self.question = ""
        # Every page belongs to the game, so its name says nothing in a search.
        games = {b.game for b in library.books() if b.id in book_ids}
        self.noise = {w.lower() for g in games for w in re.findall(r"\w+", g)}

    def find(
        self, names: list[str], searches: list[str], budget: int, skip: set[int] = frozenset()
    ) -> list[Hit]:
        names = list(dict.fromkeys(n.strip() for n in names if n.strip()))
        searches = list(dict.fromkeys(s for q in searches if (s := self._clean(q))))
        lists = [self._by_name(name) for name in names]
        vectors = self._vectors(searches)
        for i, search in enumerate(searches):
            lists.append(self._ranked(search, vectors[i] if vectors is not None else None))

        # Take turns between the lookups, so that every rule in the question
        # gets its best passage before any rule gets its second.
        total = budget
        budget, for_terms = budget * 7 // 10, budget * 3 // 10
        # Later passages are weaker matches, and they distract a small model.
        most = max(14, budget // 1000)
        chosen: list[Hit] = []
        seen, texts, used = set(skip), set(), 0
        queue = [self.library.hits(ids) for ids in lists]
        for rank in range(max((len(q) for q in queue), default=0)):
            for hits in queue:
                if len(chosen) >= most or rank >= len(hits) or hits[rank].id in seen:
                    continue
                hit = hits[rank]
                seen.add(hit.id)
                key = normalize(hit.text)
                if key in texts or used + len(hit.text) > budget:
                    continue  # the same text reprinted in another book, or no room
                texts.add(key)
                chosen.append(hit)
                used += len(hit.text)
                for other in self._referenced(hit):
                    if other.id not in seen and used + len(other.text) <= budget:
                        seen.add(other.id)
                        chosen.append(other)
                        used += len(other.text)
        chosen += self._definitions(chosen, seen, for_terms + budget - used)
        if total >= 30_000:  # more text distracts a small model, and slows it down
            chosen += self._sections(chosen, seen, total - sum(len(h.text) for h in chosen))
        return chosen

    def _sections(self, chosen: list[Hit], seen: set[int], budget: int) -> list[Hit]:
        """Complete the sections that most of the passages came from.

        A section's rules lean on each other without saying so. One says what a
        hidden creature is, and the next that you hear where it is.
        """
        counts: dict[tuple[int, str], int] = {}
        for hit in chosen:
            parts = hit.path.split(" > ")
            for depth in range(2, len(parts) + 1):
                key = (hit.book_id, " > ".join(parts[:depth]))
                counts[key] = counts.get(key, 0) + 1
        out: list[Hit] = []
        for (book_id, path), count in sorted(counts.items(), key=lambda c: -c[1]):
            if count < 3:
                break
            section = self.library.hits(self.library.section(book_id, path))
            if sum(len(h.text) for h in section) > 15_000:
                continue  # a whole chapter, not one subject
            for hit in section:
                if hit.id not in seen and len(hit.text) <= budget:
                    seen.add(hit.id)
                    budget -= len(hit.text)
                    out.append(hit)
        return out

    def _definitions(self, chosen: list[Hit], seen: set[int], budget: int) -> list[Hit]:
        """Define the terms the passages rely on.

        One rule says a creature in darkness is hidden, and another says what
        hidden does. Nothing in the question mentions the second one.
        """
        terms = self.library.defined_terms(self.book_ids)
        if not terms:
            return []
        have = {normalize(h.title) for h in chosen}
        out: list[Hit] = []
        queue = list(chosen)
        for hit in queue:  # grows, so that a definition's own terms are defined too
            words = normalize(hit.text).split()
            found = {
                " ".join(words[i : i + n]) for n in (1, 2, 3) for i in range(len(words) - n + 1)
            }
            for name in sorted((found & terms.keys()) - have, key=lambda n: normalize(hit.text).find(n)):
                have.add(name)
                # A condition is often explained twice: for the creature that has it,
                # and in the main rules for whoever is dealing with it.
                ids = dict.fromkeys(terms[name][:1] + self.library.by_heading(name, self.book_ids, 2))
                for entry in self.library.hits(list(ids)[:2]):
                    if entry.id not in seen and len(entry.text) <= min(budget, 1500) and len(out) < 12:
                        seen.add(entry.id)
                        budget -= len(entry.text)
                        out.append(entry)
                        queue.append(entry)
        return out

    def _by_name(self, name: str) -> list[int]:
        exact = self.library.by_heading(name, self.book_ids)
        if len(exact) > 1 and self.question:
            # "Darkness" heads a spell and a rule about light. Put first the ones
            # that share more with the question.
            order = self.library.by_words(self._clean(self.question), self.book_ids, 300)
            place = {pid: i for i, pid in enumerate(order)}
            exact.sort(key=lambda pid: place.get(pid, len(order)))
        return exact or self._ranked(name, None)[:3]

    def _clean(self, search: str) -> str:
        kept = [w for w in search.split() if w.lower().strip(".,?!'\"") not in self.noise]
        return " ".join(kept)

    def _ranked(self, search: str, vector) -> list[int]:
        rankings = [self.library.by_words(search, self.book_ids)]
        if vector is not None:
            rankings.append(self.library.by_meaning(vector, self.embedder.model, self.book_ids))
        scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, pid in enumerate(ranking):
                scores[pid] = scores.get(pid, 0) + 1 / (60 + rank)
        ranked = sorted(scores, key=scores.get, reverse=True)
        top = ranked[:8]
        # With many supplements, options can crowd out the base rule they
        # modify. Always keep the best core passage near the front.
        if self.core and len(self.core) < len(self.book_ids):
            core = [h.id for h in self.library.hits(ranked) if h.book_id in self.core]
            if core and core[0] not in top[:2]:
                top = [i for i in top if i != core[0]]
                top.insert(1, core[0])
        return top

    def _vectors(self, searches: list[str]):
        if self.embedder is None or not searches:
            return None
        try:
            if missing := self.library.missing_vectors(self.embedder.model):
                self.notes.append(
                    f"{missing} passages aren't indexed for search by meaning yet."
                    " Run `rules index` to finish."
                )
            return self.embedder.queries(searches)
        except ModelError as exc:
            self.notes.append(f"Searched by words only. {exc}")
            self.embedder = None
            return None

    def _referenced(self, hit: Hit) -> list[Hit]:
        """Follow 'see Grappling' and 'described in Cover on page 424' in a passage."""
        name = r"[“\"]?((?:[A-Z][\w’'\-]+)(?:[ /](?:of |the |and )?[A-Z][\w’'\-]+){0,3})"
        names = re.findall(rf"\b[Ss]ee (?:also )?(?:the )?{name}", hit.text)
        names += re.findall(rf"\b(?:in|under|with) (?:the )?{name}[”\"]? (?:on |\()pages? \d", hit.text)
        ids = [i for n in dict.fromkeys(names) for i in self.library.by_heading(n, self.book_ids, 1)]
        return self.library.hits(ids[:2])


def _book_list(books: list[BookInfo]) -> str:
    return "\n".join(f"- {b.title} ({b.kind})" for b in books)


def _past(history: list[Turn]) -> list[dict[str, str]]:
    out = []
    for turn in list(history)[-3:]:
        # Old citation numbers point at passages that are no longer shown.
        answer = re.sub(r"\s?\[\d+(?:\s*,\s*\d+)*\]", "", turn.answer)
        out += [{"role": "user", "content": turn.question}, {"role": "assistant", "content": answer}]
    return out


def _label_traits(text: str) -> str:
    """Say what a line like 'CONCENTRATE | FIRE | MANIPULATE' is. Models skip it otherwise."""
    first, _, rest = text.partition("\n")
    if rest and " | " in first and first.isupper():
        return f"Traits: {first.lower().replace(' | ', ', ')}\n{rest}"
    return text


def _ask(answer: Answer) -> str:
    passages = "\n\n".join(
        f'<passage number="{i}" book="{h.book}" type="{h.kind}" page="{h.pages}"'
        f' section="{h.path}">\n{_label_traits(h.text)}\n</passage>'
        for i, h in enumerate(answer.sources, 1)
    )
    asked = answer.asked or answer.question
    restated = "" if asked == answer.question else f"\n(In other words: {answer.question})"
    return f"{passages}\n\nQuestion: {asked}{restated}"
