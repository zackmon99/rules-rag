"""Makes PDFs for an invented game, Emberfall, to test with.

Its rules differ from D&D's on purpose: an answer that sounds like D&D came
from the model's memory and not from the books. Each book has its own layout.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    BaseDocTemplate, Frame, FrameBreak, NextPageTemplate, PageBreak, PageTemplate, Paragraph,
    Spacer, Table, TableStyle,
)

FILLER = (
    "The people of the Ashen Reach tell many stories about the first embers. Some say the sky "
    "cracked and rained fire for a year; others hold that the fire was always below, waiting. "
    "Whatever the truth, every town keeps a brazier lit in its square, and no traveler is turned "
    "away from its warmth. Characters who grew up in the Reach know the old songs by heart. "
)

PLAYERS = [
    ("h1", "Chapter 1: Combat"),
    ("p", "Combat is played in rounds of about ten seconds. Each creature takes one turn a round."),
    ("h2", "Your Turn"),
    ("p", "On your turn you have three action points, called sparks. Spend them in any order. Sparks "
          "you do not spend are lost at the end of your turn, except as described under Guard."),
    ("table", [["Action", "Sparks", "Effect"], ["Stride", "1", "Move up to your Speed"],
               ["Strike", "1", "Make one attack"], ["Heavy Strike", "2", "Attack for double damage dice"],
               ["Cast", "2", "Cast a spell"], ["Stand", "1", "End the Toppled condition"],
               ["Guard", "1", "Save one spark for a reaction"]]),
    ("h2", "Making an Attack"),
    ("p", "Roll 2d10 and add your attack bonus. You hit if the total equals or beats the target's "
          "Defense. Each Strike after the first on the same turn takes a cumulative -3 penalty. "
          "If both dice show 10, the hit is a critical and deals maximum damage."),
    ("h3", "Cover"),
    ("p", "A target behind partial cover gains +2 Defense against ranged attacks. A target behind "
          "full cover can't be targeted. Cover never applies to melee attacks."),
    ("h3", "Flanking"),
    ("p", "You flank a creature when you and an ally are on opposite sides of it. A flanked "
          "creature takes a -2 penalty to Defense against melee attacks from the flankers."),
    ("h2", "Reactions"),
    ("p", "You may take one reaction each round, and only if you saved a spark with Guard."),
    ("h3", "Parting Blow"),
    ("p", "When a creature you can see leaves a square next to you, you may use your reaction to make "
          "one Strike against it. A creature that spends 2 sparks on a careful Stride does not "
          "provoke a Parting Blow. Toppled creatures can't make a Parting Blow."),
    ("h1", "Chapter 2: Conditions"),
    ("p", "Conditions change what a creature can do. The same condition doesn't stack with itself. "
          "Penalties from different conditions add together."),
    ("h2", "Toppled"),
    ("p", "A toppled creature is on the ground. It takes a -3 penalty to Defense against melee "
          "attacks and gains +3 Defense against ranged attacks. Its own attacks take a -2 penalty. "
          "It can only crawl, at half Speed. Standing up costs 1 spark and provokes a Parting Blow."),
    ("h2", "Seized"),
    ("p", "A seized creature is held in place. Its Speed is 0 and it takes a -2 penalty to Defense. "
          "It can't cast spells with gestures. It may spend 1 spark to try to break free with a "
          "Might check against the holder's Grip. A seized creature that is also toppled can't "
          "stand up until it breaks free."),
    ("h2", "Dazzled"),
    ("p", "A dazzled creature takes a -4 penalty to attacks and can't use reactions."),
    ("h2", "Scorched"),
    ("p", "A scorched creature takes 1d6 fire damage at the start of each of its turns. Spending "
          "2 sparks to smother the flames ends the condition."),
    ("h1", "Chapter 3: Spells"),
    ("p", "Casting a spell costs 2 sparks. If you are hit while next to an enemy as you cast, make a "
          "Focus check against 10 plus the damage or lose the spell."),
    ("h2", "Cinder Lash"),
    ("p", "Range 6 squares. Gestures. A whip of flame strikes one creature. Make a spell attack. On a "
          "hit it deals 3d6 fire damage and the target is scorched. See Scorched."),
    ("h2", "Ember Ward"),
    ("p", "Self. Words only. Until the end of your next turn you gain +4 Defense, and the first "
          "creature to hit you with a melee attack takes 2d6 fire damage."),
]

MONSTERS = [
    ("h1", "Monsters A to Z"),
    ("p", "Each entry gives the numbers you need to run the creature. See the Player's Guide for "
          "conditions."),
    *[
        x
        for name, size, defense, hp, speed, bonus, damage, trait, trait_text, action, action_text in [
            ("Ash Wolf", "Medium beast", 15, 22, 8, 5, "2d6+3 piercing", "Pack Hunter",
             "The wolf's flanking penalty is -4 instead of -2.", "Drag Down",
             "When the wolf hits with a bite, the target must pass a DC 13 Might check or be toppled."),
            ("Cinder Troll", "Large giant", 17, 84, 6, 9, "3d8+5 slashing", "Rekindle",
             "At the start of its turn the troll regains 10 hit points. If it took cold damage since "
             "its last turn, this trait does not work.", "Crushing Grip",
             "2 sparks. One creature within reach must pass a DC 17 Might check or be seized. The "
             "troll's Grip is 17."),
            ("Glass Wyrm", "Huge dragon", 20, 160, 10, 13, "4d10+7 piercing", "Mirror Scales",
             "Spell attacks that miss the wyrm are reflected and hit the caster on 15 or higher.",
             "Shard Breath", "3 sparks. Each creature in a 6 square cone takes 8d6 slashing damage and "
             "is dazzled for 1 round. A DC 19 Reflex check halves the damage and avoids being dazzled."),
            ("Soot Goblin", "Small fey", 14, 9, 6, 4, "1d6+2 slashing", "Slippery",
             "The goblin's movement never provokes a Parting Blow.", "Pocket Sand",
             "1 spark. One adjacent creature is dazzled until the end of its next turn unless it "
             "passes a DC 12 Reflex check."),
        ]
        for x in [
            ("h2", name), ("p", f"<i>{size}</i>"),
            ("p", f"<b>Defense</b> {defense}  <b>Hit Points</b> {hp}  <b>Speed</b> {speed}"),
            ("p", FILLER),
            ("h3", "Traits"), ("p", f"<b>{trait}.</b> {trait_text}"),
            ("h3", "Actions"),
            ("p", f"<b>Attack.</b> 1 spark. +{bonus} to hit, {damage} damage."),
            ("p", f"<b>{action}.</b> {action_text}"),
        ]
    ],
]

GUIDE = [  # bold headings the same size as the text, one column
    ("b", "Running Combat"),
    ("p", "Keep the pace up. " + FILLER),
    ("b", "Environmental Hazards"),
    ("p", "Hazards act at the end of each round."),
    ("b", "Deep Water"),
    ("p", "Creatures in deep water take a -2 penalty to melee attacks. Fire damage is halved, and a "
          "scorched creature that enters deep water is no longer scorched."),
    ("b", "Falling"),
    ("p", "A creature takes 1d6 damage for each 2 squares fallen, to a maximum of 15d6, and is toppled."),
    ("b", "Rules Not Covered"),
    ("p", "When no rule applies, pick a check and a difficulty: 10 is easy, 15 is hard, 20 is heroic."),
]

SUPPLEMENT = [
    ("h1", "Embers and Edges: New Options"),
    ("p", "Everything in this book is optional. Ask your guide before using it. " + FILLER),
    ("h2", "Trip Fighter"),
    ("p", "Your heavy strikes sweep the legs. When you hit with a Heavy Strike, the target is toppled, "
          "no check needed, if it is no more than one size larger than you."),
    ("h2", "Toppled Variant: Hard Landing"),
    ("p", "Optional rule. A creature that becomes toppled also loses its reaction until its next turn."),
    ("h2", "Rolling Stance"),
    ("p", "You can Stand without spending a spark, and doing so doesn't provoke a Parting Blow."),
]


def _write(path: Path, content, columns: int, body: float, title: str, first_page: int) -> Path:
    width, height = letter
    margin, gutter = 50, 22
    column = (width - 2 * margin - gutter * (columns - 1)) / columns
    fonts = {
        "p": ParagraphStyle("p", fontName="Times-Roman", fontSize=body, leading=body * 1.2,
                            spaceAfter=body * 0.6, hyphenationLang=""),
        "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=22, leading=26, spaceAfter=10),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=14, leading=17, spaceBefore=6,
                             spaceAfter=4, keepWithNext=1),
        "h3": ParagraphStyle("h3", fontName="Helvetica-Bold", fontSize=11.5, leading=14, spaceBefore=4,
                             spaceAfter=3, keepWithNext=1),
        "b": ParagraphStyle("b", fontName="Times-Bold", fontSize=body, leading=body * 1.2,
                            spaceBefore=8, spaceAfter=3, keepWithNext=1),
    }

    def decorate(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.drawString(margin, height - 30, title.upper())
        canvas.drawCentredString(width / 2, 25, str(doc.page + first_page - 1))

    frames = lambda top: [
        Frame(margin + i * (column + gutter), 50, column, height - 100 - top, 0, 0, 0, 0)
        for i in range(columns)
    ]
    banner = Frame(margin, height - 100, width - 2 * margin, 50, 0, 0, 0, 0)
    doc = BaseDocTemplate(str(path), pagesize=letter, title=title)
    doc.addPageTemplates([
        PageTemplate("chapter", [banner, *frames(50)], onPage=decorate),
        PageTemplate("plain", frames(0), onPage=decorate),
    ])
    story, started = [], False
    for kind, value in content:
        if kind == "h1":
            if started:
                story += [NextPageTemplate("chapter"), PageBreak()]
            story += [Paragraph(value, fonts["h1"]), NextPageTemplate("plain"), FrameBreak()]
        elif kind == "table":
            story += [
                Table(value, colWidths=[70, 45, None], hAlign="LEFT", style=TableStyle([
                    ("FONT", (0, 0), (-1, -1), "Times-Roman", body - 0.5),
                    ("FONT", (0, 0), (-1, 0), "Times-Bold", body - 0.5),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                ])),
                Spacer(1, 8),
            ]
        else:
            story.append(Paragraph(value, fonts[kind]))
        started = True
    if content[0][0] != "h1":
        story.insert(0, NextPageTemplate("plain"))
        story.insert(1, PageBreak())
    doc.build(story)
    return path


def make_all(folder: Path) -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    return {
        "players": _write(folder / "Emberfall_Players_Guide.pdf", PLAYERS, 2, 9.5, "Emberfall Player's Guide", 9),
        "monsters": _write(folder / "Emberfall_Monsters.pdf", MONSTERS, 2, 9, "Emberfall Monsters", 1),
        "guide": _write(folder / "Emberfall_Guides_Handbook.pdf", GUIDE, 1, 11, "Emberfall Guide's Handbook", 1),
        "supplement": _write(folder / "Embers_and_Edges.pdf", SUPPLEMENT, 2, 9.5, "Embers and Edges", 1),
    }


if __name__ == "__main__":
    import sys

    for file in make_all(Path(sys.argv[1])).values():
        print(file)
