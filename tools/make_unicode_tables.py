"""Writes src/unicode_tables.inc from Python's own Unicode data: python3 tools/make_unicode_tables.py"""
import unicodedata as u
from pathlib import Path

ALL = [chr(c) for c in range(0x110000) if not 0xD800 <= c < 0xE000]


def ranges(wanted):
    out = []
    for c in map(ord, filter(wanted, ALL)):
        if out and out[-1][1] == c - 1: out[-1][1] = c
        else: out.append([c, c])
    return out


def table(kind, name, rows):
    cells = ["{" + ", ".join(hex(v) for v in r) + "}" for r in rows]
    lines = [", ".join(cells[i:i + 6]) for i in range(0, len(cells), 6)]
    return f"constexpr {kind} {name}[] = {{\n    " + ",\n    ".join(lines) + "};\n"


classes = []
for c in map(ord, filter(u.combining, ALL)):
    k = u.combining(chr(c))
    if classes and classes[-1][1] == c - 1 and classes[-1][2] == k: classes[-1][1] = c
    else: classes.append([c, c, k])
decompositions, compositions = [], []
for c in ALL:
    d = u.decomposition(c)
    if not d or d[0] == "<": continue
    parts = [int(x, 16) for x in d.split()]
    decompositions.append([ord(c), parts[0], parts[1] if len(parts) > 1 else 0])
    # Some are only ever taken apart. Python knows which, so it is asked.
    if len(parts) == 2 and u.normalize("NFC", "".join(map(chr, parts))) == c: compositions.append([*parts, ord(c)])

text = f"// Made by tools/make_unicode_tables.py from Unicode {u.unidata_version}. Do not edit.\n"
text += "struct Range { uint32_t first, last; };\nstruct ClassRange { uint32_t first, last; uint8_t value; };\nstruct Decomposition { uint32_t from, a, b; };\nstruct Composition { uint32_t a, b, to; };\n"
text += table("Range", "kLetters", ranges(lambda c: u.category(c)[0] == "L")) + table("Range", "kNumbers", ranges(lambda c: u.category(c)[0] == "N"))
text += table("ClassRange", "kClasses", classes) + table("Decomposition", "kDecompositions", decompositions) + table("Composition", "kCompositions", sorted(compositions))
(Path(__file__).parent.parent / "src/unicode_tables.inc").write_text(text)
