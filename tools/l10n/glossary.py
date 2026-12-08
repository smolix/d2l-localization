"""Glossary lookup: English concepts in a text, and their target terms."""

from __future__ import annotations

import functools
import json
import re
import unicodedata
from dataclasses import dataclass, field

from .config import GLOSSARY_DIR
from .protect import strip_tokens

BINDING = {'verified_d2l', 'verified_external', 'invariant'}


@dataclass
class Concept:
    id: str
    en: str
    aliases: list
    sense: str
    preferred: str | None = None
    alternatives: list = field(default_factory=list)
    status: str | None = None
    notes: str = ''
    check: bool = True       # False: common English word; listed in briefs, not enforced

    @property
    def binding(self) -> bool:
        return self.status in BINDING

    def forms(self) -> list:
        return [f for f in [self.preferred, *self.alternatives] if f]


class Glossary:
    def __init__(self, locale: str | None, base=GLOSSARY_DIR):
        self.locale = locale
        self.concepts: dict = {}
        cpath = base / 'concepts.jsonl'
        if not cpath.exists():
            self.regex = None
            return
        for line in cpath.read_text(encoding='utf-8').splitlines():
            if line.strip():
                c = json.loads(line)
                self.concepts[c['id']] = Concept(c['id'], c['en'], c.get('aliases_en') or [],
                                                 c.get('sense', ''),
                                                 check=c.get('check', True) is not False)
        redirects = {}
        rpath = base / 'concept-redirects.json'
        if rpath.exists():
            redirects = json.loads(rpath.read_text(encoding='utf-8'))
        tpath = base / 'terms' / f'{locale}.jsonl'
        if locale and tpath.exists():
            for line in tpath.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                t = json.loads(line)
                cid = redirects.get(t['concept_id'], t['concept_id'])
                c = self.concepts.get(cid)
                if c:
                    c.preferred = t.get('preferred')
                    c.alternatives = [a if isinstance(a, str) else a.get('term', '')
                                      for a in t.get('alternatives') or []]
                    c.status = t.get('status')
                    c.notes = t.get('notes') or ''
        surfaces: dict = {}
        for c in self.concepts.values():
            for s in [c.en, *c.aliases]:
                if s:
                    surfaces.setdefault(s.lower(), []).append(c.id)
        self.surfaces = surfaces
        self.norm = {' '.join(re.split(r'[\s-]+', k)): k for k in surfaces}
        alts = sorted(surfaces, key=len, reverse=True)
        body = '|'.join(_surface_pattern(s) for s in alts)
        self.regex = re.compile(r'(?<![\w-])(?:' + body + r')(?![\w-])', re.I)

    def find(self, text: str) -> list:
        """[(surface, [concept ids])] for each concept mention, leftmost-longest."""
        if not self.regex:
            return []
        out = []
        for m in self.regex.finditer(strip_tokens(text)):
            key = _canonical(m.group(0), self.norm)
            if key:
                out.append((m.group(0), self.surfaces[key]))
        return out

    def concepts_in(self, text: str) -> list:
        seen, out = set(), []
        for _, ids in self.find(text):
            for cid in ids:
                if cid not in seen:
                    seen.add(cid)
                    out.append(self.concepts[cid])
        return out

    def violations(self, english: str, translation: str) -> list:
        """Binding concepts in the English whose target term is absent."""
        out = []
        low = _fold(translation, self.locale)
        for surface, ids in self.find(english):
            cands = [self.concepts[c] for c in ids]
            if not any(c.binding and c.check for c in cands):
                continue
            forms = [f for c in cands for f in c.forms()]
            if _kept_english(surface, translation):
                continue
            if forms and not any(_present(f, low, self.locale) for f in forms):
                out.append(f'{surface!r} -> {" / ".join(c.preferred for c in cands if c.preferred)}')
        return sorted(set(out))


def _fold(s: str, locale: str | None = None) -> str:
    """NFC-normalized, whitespace-collapsed lower-case text (Turkish İ/I-aware, curly apostrophes unified)."""
    s = unicodedata.normalize('NFC', s).replace('\u2019', "'").replace('\u02bc', "'")
    if locale == 'tr':
        s = s.replace('İ', 'i').replace('I', 'ı')
    return ' '.join(s.lower().split()).replace('i\u0307', 'i')


def _kept_english(surface: str, translation: str) -> bool:
    """The translation keeps the English as written: an acronym the English uses
    ("CNNs" -> "CNN", "SGD") or a capitalised name or title ("Tensor Core",
    "Neural Networks and Deep Learning"). Lower-case English left in the
    translation is still reported."""
    keep = re.sub(r'(?<=[A-Z])s$', '', surface)
    if not ((keep.isupper() and len(keep) > 1) or surface.istitle()):
        return False
    return re.search(rf'(?<![A-Za-z]){re.escape(keep)}(?![a-z])', translation) is not None


def _strip_greek_tonos(s: str) -> str:
    """Strip monotonic Greek tonos (acute) so stress shifts (πίνακας/πινάκων) match."""
    if not re.search(r'[\u0370-\u03ff\u1f00-\u1fff]', s):
        return s
    out = []
    for ch in unicodedata.normalize('NFD', s):
        if ch == '\u0301' and out and ('\u0370' <= out[-1] <= '\u03ff'):
            continue
        out.append(ch)
    return unicodedata.normalize('NFC', ''.join(out))


def _stem_subword(w: str, before_apos: bool = False) -> str:
    """Regex pattern for one alphabetic word or subword (with inflection tail)."""
    if before_apos:
        return re.escape(w)
    if re.match(r'[\u0600-\u06ff]', w):
        # Arabic attaches the article and short particles: و ف ب ل ك + ال
        w = re.sub(r'^(?:ال|لل)', '', w)
        prefix = r'(?:[وفبلك]{0,2}(?:ال|لل)?)'
        w = re.sub(r'ة$', '', w)          # feminine ending: طبقة -> طبقات
        return prefix + re.escape(w[:-1] if len(w) > 4 else w) + r'[^\W\d_]*'
    return re.escape(w[:-2] if len(w) > 4 else w) + r'[^\W\d_]*'


def _present(form: str, low: str, locale: str | None = None) -> bool:
    """Is the target term in the (lower-cased, whitespace-normalised) translation?

    A line break inside the term does not hide it. In scripts with spaces, an
    inflected form also counts: each word (and apostrophe- or hyphen-joined
    subword, such as "jeux d'entraînement", "classes d'hypothèses",
    "écarts-types") may change its last letters (the last two, for words over
    four letters) and take an ending ("champ récepteur" in "champs récepteurs",
    "matriz" in "matrices", "convolução" in "convoluções", "şekil" in "şekli",
    Arabic with its article and prefixes, "الالتفاف" in "وبالالتفاف", "katman" in "katmanları",
    Greek with stress shifts, "πίνακας" in "πινάκων").
    """
    f = _fold(form, locale)
    low = unicodedata.normalize('NFC', low).replace('\u2019', "'").replace('\u02bc', "'")
    if f in low:
        return True
    if re.search(r'[\u0370-\u03ff\u1f00-\u1fff]', f):
        f = _strip_greek_tonos(f)
        low = _strip_greek_tonos(low)
        if f in low:
            return True
    words = f.split()
    if not all(re.fullmatch(r"[^\W\d_]+(?:['-][^\W\d_]+)*", w) for w in words):
        return False
    stems = []
    for w in words:
        parts = re.split(r"(['-])", w)
        w_pat = []
        for idx, part in enumerate(parts):
            if part in ("'", "-"):
                w_pat.append(re.escape(part))
            else:
                before_apos = (idx + 1 < len(parts) and parts[idx + 1] == "'")
                w_pat.append(_stem_subword(part, before_apos=before_apos))
        stems.append(''.join(w_pat))
    return re.search(r'(?<![^\W\d_])' + r'\s+'.join(stems), low) is not None


def _surface_pattern(s: str) -> str:
    """Regex for an English surface form: flexible whitespace/hyphen, plural."""
    words = re.split(r'[\s-]+', s)
    pat = r'[\s-]+'.join(re.escape(w) for w in words)
    if re.search(r'[a-z]$', s, re.I) and not s.isupper():
        pat += r'(?:s|es)?'
    return pat


def _canonical(found: str, norm: dict) -> str | None:
    f = ' '.join(re.split(r'[\s-]+', found.lower()))
    for cand in (f, f[:-1], f[:-2]):
        if cand in norm:
            return norm[cand]
    return None


@functools.lru_cache(maxsize=16)
def load(locale: str | None) -> Glossary:
    return Glossary(locale)
