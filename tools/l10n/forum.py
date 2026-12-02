"""Forum links for a language with `forum: own` (DESIGN.md section 9).

The English book links one discussion topic per page (or per framework tab) as
`[Discussions](https://d2l.discourse.group/t/<id>)`. A language that has its
own topics lists them in `<lang>/forum.json`:

    {"topics": {"<english id>": {"zh": <topic id>, ...provenance...}}}

At build time every such link in the worktree's book files is rewritten to the
mapped topic; links without an entry stay on the English forum.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

LINK = re.compile(r'(https://(?:d2l\.discourse\.group|discuss\.d2l\.ai)/t/)(\d+)')


def load_table(lang) -> dict:
    """English topic id -> language topic id (both ints); {} if no table."""
    path = lang.root / 'forum.json'
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding='utf-8'))
    return {int(k): int(v[lang.code]) for k, v in data['topics'].items()}


def swap(text: str, table: dict) -> tuple:
    """Rewrite mapped links; returns (text, swapped, kept_english)."""
    n = [0, 0]

    def sub(m):
        new = table.get(int(m.group(2)))
        if new is None:
            n[1] += 1
            return m.group(0)
        n[0] += 1
        return f'{m.group(1)}{new}'

    return LINK.sub(sub, text), n[0], n[1]


def apply(lang, wt: Path) -> tuple | None:
    """Swap the links of every book page under `wt`; None unless forum: own."""
    if lang.forum != 'own':
        return None
    table = load_table(lang)
    swapped = kept = 0
    for p in sorted(wt.glob('chapter_*/**/*.md')) + sorted(wt.glob('*.md')):
        old = p.read_text(encoding='utf-8')
        new, s, k = swap(old, table)
        swapped += s
        kept += k
        if new != old:
            p.write_text(new, encoding='utf-8')
    return swapped, kept
