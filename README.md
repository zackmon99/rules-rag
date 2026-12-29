# rules-rag

Ask combat rules questions about the RPG rulebook PDFs you own. Answers come
from your books only, with the page for each rule. The model that writes them is
either one running locally in Ollama or Claude.

No rules come with it and it never looks any up online.

## Set up

You need Python 3.11 or newer and [Ollama](https://ollama.com/download).

```sh
cd rules-rag
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .

ollama pull embeddinggemma       # search by meaning, used with either model
ollama pull qwen3.5:9b           # to answer locally; any chat model works
rules check
```

To answer with Claude, sign in as well. This is a Claude Console account, which is
billed separately from a claude.ai plan:

```sh
ant auth login                   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
rules set provider claude
```

## Use it in the browser

```sh
rules ui
```

Name a game, upload its PDFs, and ask. Add as many books as you like: mark the base
rules as core and everything else as supplements. Untick any book that isn't in play
at your table. Each cited rule opens to show its text and the page itself.

## Use it in the terminal

```sh
rules add --game "D&D 2024" "Player's Handbook.pdf" "Monster Manual.pdf" "DMG.pdf"
rules add --game "D&D 2024" --supplement "More Options.pdf"
rules books

rules ask --game "D&D 2024" "I'm prone and grappled. Can I stand, and who has advantage?"
rules chat --game "D&D 2024"             # keeps the conversation for follow-ups
rules ask --provider claude "..."        # use the other model once
rules search "opportunity attack"        # see what the search finds, without a model
```

## How it answers

1. **Reads the PDF** by layout: columns in reading order, tables by row, headings by
   font. Each passage keeps its headings and page, and a stat block stays in one piece.
2. **Plans.** The model splits the question into the separate rules it depends on.
3. **Searches** the books in play for each rule by heading, by words and by meaning.
   Every rule gets its best passage before any gets a second, and the core rule stays in
   even when many supplements mention the same thing. Conditions and glossary terms that
   those passages mention are looked up too. With Claude, a section that several
   passages came from is sent whole, because its rules often depend on each other.
4. **Looks again** for rules the passages refer to but don't include. This is on for
   Claude and off for local models, where it is slow (`rules set second_look on`).
5. **Rules on it** from those passages, citing each one. A model that isn't thinking first
   works through the steps and gives the ruling last, which makes it more accurate. You get a warning when an answer
   cites nothing, cites a passage that isn't there, or misquotes the book.

## Settings

`rules set` lists them; `rules set KEY VALUE` changes one.

| Setting | What it does |
| --- | --- |
| `provider` | `ollama` or `claude` |
| `ollama_model` | Empty uses the first chat model installed |
| `ollama_num_ctx` | Context window. Raise it if you have the memory: more rules fit |
| `ollama_passages` | How much rulebook text to send, in characters. Lower is faster, higher helps questions with many rules |
| `ollama_think` | How long a reasoning model may think first: `off`, `short` or `on` (no limit, can take many minutes) |
| `ollama_think_tokens` | Where `short` stops it. Raise it for better rulings, lower it for speed |
| `embed_model` | Run `rules index` after changing it |
| `claude_model` | Writes the ruling. `claude-haiku-5-5` (default) is the cheapest, then `claude-sonnet-5-6`, then `claude-opus-5-6`, the strongest |
| `claude_helper_model` | Plans the lookups and checks for missing rules. Default: `claude-haiku-5-5` |
| `claude_passages` | How much rulebook text to send Claude, in characters. Lower costs less |
| `claude_effort` | How much Claude thinks, `low` to `max`. Default: `medium` |

## Good to know

- **Small local models misjudge complex questions.** The search usually finds the rules, but
  a small model can still combine them wrongly, or mix up similar conditions. In testing on
  Pathfinder 2e, a 9B model gave different rulings to the same question. Open the cited
  passages before you trust a ruling, or use Claude for questions with several rules.
- **Slow answers.** Run `rules check`: it shows the speed and how much of the model
  Ollama counts as on the graphics card. Every answer also shows where its time went. Below 100%, use a
  smaller model or lower `ollama_num_ctx`. If it's at 100% and still slow, lower
  `ollama_think_tokens` or set `ollama_think` to `off`.
- **Scans need OCR first**, for example `ocrmypdf input.pdf output.pdf`.
- **Privacy.** With Ollama nothing leaves your computer. With Claude, the question and the
  matching passages go to Anthropic. `claude-opus-5-6` requires 30-day data
  retention, so an account set to zero retention needs another model.
- **Cost.** Claude is billed per question, and each answer shows about what it cost. Most of
  it is the rulebook text Claude reads, so the model you pick matters most.
- **Your library** is in `~/.rules-rag`, including a copy of each PDF. Set
  `RULES_RAG_HOME` to move it.
- **License.** PDFs are read with PyMuPDF, which is AGPL. That is fine for your own use,
  but check it before you distribute the tool.

## Tests

```sh
pip install -e ".[dev]"
pytest
```

They use PDFs of an invented game and need neither Ollama nor Claude.
