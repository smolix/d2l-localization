"""Protected tokens (TRANSLATING.md section 4) and per-block checks."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

# Order matters: earlier alternatives win at the same position.
_TOKEN_RE = re.compile(r'''
  (?P<comment><!--.*?-->)
| (?P<ref>:[a-z_]+:`[^`]*`)
| (?P<code>(?P<ticks>`+)(?:.+?)(?P=ticks))
| (?P<dmath>(?<!\\)\$\$.+?(?<!\\)\$\$)
| (?P<esc>\\[$\\`*_\[\](){}#|<>~^])
| (?P<math>(?<!\\)\$(?=\S)(?:\\.|[^$\\])+?(?<=[^\s\\])\$|\\\(.+?\\\))
| (?P<secref>§\{[^}]*\})
| (?P<target>\]\((?:[^()\s]|\([^()\s]*\))*(?:\s+"[^"]*")?\))
| (?P<attr>\{[.#][^{}\n]*\}|\{=\w+\})
| (?P<autolink><https?://[^>\s]+>)
| (?P<filled><span\ class="d2l-(?:build-date|site-url)">[^<]*</span>)
| (?P<tag></?[A-Za-z][\w:-]*(?:\s+[^<>]*?)?/?>)
| (?P<url>https?://[^\s)<>\]]+)
''', re.X | re.S)

CLASSES = ('comment', 'ref', 'code', 'math', 'secref', 'target', 'attr', 'link', 'tag')
_TRANSLATABLE_ATTR_RE = re.compile(r'\b(alt|title|aria-label)="[^"]*"')
# A number is not part of an identifier ("3D", "F1", "x2"): no Latin, Greek or
# Cyrillic letter, digit or underscore next to it. Scripts without spaces attach
# counters and particles to digits ("5개", "3つ", "第2"), so those letters may.
_NUM_WORD = r'0-9A-Za-z_\u00c0-\u024f\u0370-\u03ff\u0400-\u04ff\u1e00-\u1eff'
NUMBER_RE = re.compile(rf'(?<![{_NUM_WORD}.])\d+(?:[.,]\d+)*(?![{_NUM_WORD}])')
BIDI_RE = re.compile('[‎‏‪-‮⁦-⁩؜]')
# An English term gloss with a language label: "(en inglés, padding)",
# "(*relleno*; engl. padding)". The gloss is the bare English, "(padding)",
# in every language (ruled 2026-12-01, TRANSLATING.md section 7).
GLOSS_LABEL_RE = re.compile(
    r'[(;,]\s*(?:en\s+inglés,|em\s+inglês,|engl\.|angl\.|англ\.|англійською|İng\.|tiếng\s+Anh:)\s+[A-Za-z*]')
_APOSTROPHE_CHARS = "'’ʼ´"
_VI_NEW_TONE_RE = re.compile(r'(?<![qQ])(?:o[àáảãạ]|o[èéẻẽẹ]|u[ỳýỷỹỵ])(?![^\W\d_])')


@dataclass
class CheckOptions:
    """Checker switches; a language may override them in languages.yml (`check:`).

    cjk_adjacent: a reference role (:numref:, :eqref:, :cite:, ...) or inline
        math directly touching a CJK letter (kana, kanji, hangul) is an error,
        because pandoc does not recognise the role there (``:numref:`x`で``).
        'letters' (default) flags kana/kanji/hangul only, full-width
        punctuation such as （） and 、 is fine; 'all' flags any adjacent
        non-ASCII, non-space character; 'off' disables the check.
    order: protected tokens of one class in a different order. Multiset
        equality is always an error; the order is 'warning' (default), 'error'
        or 'off'. A NOTE on the block that mentions its anchor acknowledges
        a reorder (see apply).
    numbers: numerals of the English missing from the translation: 'warning'
        (default) or 'off'. `N×` and en-dash ranges count as numbers, not
        protected tokens: only their digits are compared (40–55 -> 40〜55 passes).
    thousands: how the translation groups thousands. 'keep' (default): as in
        the English (10,000). 'space': a space, no-break or narrow no-break
        space (10 000, de); the English comma and the translation's space are
        both removed before numbers are compared, so 10,000 -> 10 000 and
        1,000 -> 1000 pass. 'dot': a dot (10.000, el).
    decimal: how the translation writes the decimal separator in prose. 'keep'
        (default): point as in English (0.5). 'comma': decimal comma (0,5, el);
        normalized to '.' before numbers are compared (2.50 in money also
        passes).
    role_apostrophe: an apostrophe or suffix directly attached to a reference
        role or slide §{...} reference ('error' or 'warning', 'off' default;
        used by Turkish where tr/style.md §2.1 forbids suffixes on references).
    nfc: reject or warn when a translated block contains decomposed (non-NFC)
        Unicode characters ('error', 'warning', or 'off' default).
    vi_tone: warn or error on new-style Vietnamese tone placement (oà, oá, oả,
        oã, oạ, oè, oé, oẻ, oẽ, oẹ, uỳ, uý, uỷ, uỹ, uỵ at syllable end not
        after q; 'warning', 'error', or 'off' default; vi/style.md §2).
    """
    cjk_adjacent: str = 'letters'
    order: str = 'warning'
    numbers: str = 'warning'
    thousands: str = 'keep'
    decimal: str = 'keep'
    role_apostrophe: str = 'off'
    nfc: str = 'off'
    vi_tone: str = 'off'

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        return cls(**{k: str(v) for k, v in d.items() if k in cls.__dataclass_fields__})


_CJK_LETTER_RE = re.compile(
    '[\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff'
    '\uff66-\uff9f\uac00-\ud7af\u1100-\u11ff\u3130-\u318f\u3005\u3006\u30fc]')


def cjk_adjacent(text: str, mode: str = 'letters') -> list:
    """Roles or inline math set directly against a CJK character."""
    if mode == 'off':
        return []
    bad = []
    for t in tokens(text):
        if not (t.cls == 'ref' or (t.cls == 'math' and not t.text.startswith('$$'))):
            continue
        for ch in (text[t.start - 1] if t.start else '', text[t.end] if t.end < len(text) else ''):
            if not ch:
                continue
            hit = (_CJK_LETTER_RE.match(ch) if mode == 'letters'
                   else (ord(ch) > 127 and not ch.isspace()))
            if hit:
                bad.append(t.text)
                break
    return bad


def role_glued(text: str) -> list:
    """Roles (:numref:, :ref:, :eqref:, :cite:, ...) directly followed by a
    letter, digit or underscore. Pandoc reads such a character as part of the
    label (``:numref:`sec_x`WikiText-2`` becomes @sec-xWikiText-2, an undefined
    reference that fails the part PDFs). CJK letters are cjk_adjacent's."""
    bad = []
    for t in tokens(text):
        if t.cls == 'ref' and t.end < len(text):
            ch = text[t.end]
            if (ch.isalnum() or ch == '_') and not _CJK_LETTER_RE.match(ch):
                bad.append(t.text + ch)
    return bad


def role_apostrophe(text: str) -> list:
    """Reference roles or §{...} tokens followed directly by an apostrophe or
    (for §{...}) a glued suffix letter/digit (tr/style.md §2.1)."""
    bad = []
    for t in tokens(text):
        if t.cls in ('ref', 'secref') and t.end < len(text):
            ch = text[t.end]
            if ch in _APOSTROPHE_CHARS or (t.cls == 'secref' and (ch.isalnum() or ch == '_')):
                bad.append(t.text + text[t.end:t.end + 4].split()[0])
    return bad


@dataclass
class Token:
    cls: str
    text: str
    start: int
    end: int


def tokens(text: str) -> list:
    out = []
    for m in _TOKEN_RE.finditer(text):
        g = m.lastgroup
        if g == 'ticks':
            g = 'code'
        if g == 'esc':
            continue
        t = m.group(0)
        if g == 'dmath':
            g = 'math'
        elif g == 'filled':
            g = 'tag'
        elif g in ('autolink', 'url'):
            g = 'link'
        elif g == 'tag':
            t = _TRANSLATABLE_ATTR_RE.sub(lambda a: a.group(1) + '="…"', t)
        out.append(Token(g, t, m.start(), m.end()))
    return out


def strip_tokens(text: str, repl: str = ' ') -> str:
    """The text with every protected token replaced by `repl` (escapes kept)."""
    parts, last = [], 0
    for m in _TOKEN_RE.finditer(text):
        if m.lastgroup == 'esc':
            continue
        parts.append(text[last:m.start()])
        parts.append(repl)
        last = m.end()
    parts.append(text[last:])
    return ''.join(parts)


def closing_dollar_digit(text: str) -> list:
    """Inline-math spans whose closing `$` is directly followed by a digit."""
    bad = []
    for t in tokens(text):
        if t.cls == 'math' and t.text.startswith('$') and not t.text.startswith('$$'):
            if t.end < len(text) and text[t.end].isdigit():
                bad.append(t.text)
    return bad


def _emphasis_counts(s: str):
    s = re.sub(r'(?m)^\s*([-*+]|\d+[.)])\s+', ' ', s)    # list markers
    s = s.replace('\\*', '')
    strong = len(re.findall(r'\*\*', s))
    single = len(re.findall(r'(?<!\*)\*(?!\*)', s))
    return strong, single


def balance_problems(text: str) -> list:
    s = strip_tokens(text, repl='X')
    probs = []
    strong, single = _emphasis_counts(s)
    if strong % 2:
        probs.append('unbalanced ** emphasis')
    if single % 2:
        probs.append('unbalanced * emphasis')
    if s.count('[') != s.count(']'):
        probs.append('unbalanced [ ]')
    return probs


_LIST_PREFIX_RE = re.compile(r'^(\s*)([-*+]|\d{1,3}[.)])(\s+)')
_HEADING_PREFIX_RE = re.compile(r'^(#{1,6}\s+)')


def _prefix(kind: str, s: str) -> str:
    """The structural start of a block that a translation must keep."""
    if kind == 'heading':
        m = _HEADING_PREFIX_RE.match(s)
        return m.group(1).rstrip() + ' ' if m else ''
    m = _LIST_PREFIX_RE.match(s)
    if m:
        return m.group(1) + m.group(2)
    ind = s[:len(s) - len(s.lstrip(' '))]
    rest = s[len(ind):]
    for p, kinds in (('![', None), ('>', None), ('|', None), ('[', ('kicker',)),
                     (':', ('caption',))):
        if rest.startswith(p) and (kinds is None or kind in kinds):
            return ind + p
    return ind


def _cells(s: str) -> int:
    return len(re.findall(r'(?<!\\)\|', strip_tokens(s, 'X')))


def check_block(kind: str, english: str, tr: str, opts: CheckOptions | None = None) -> tuple:
    """Errors and warnings for one translated block against its English."""
    opts = opts or CheckOptions()
    errors, warnings = [], []
    if not tr.strip():
        return ['empty translation'], []
    if kind in ('slide_title', 'div_title'):
        blank = lambda s: re.sub(r'\btitle="[^"]*"', 'title=""', s)
        if blank(english) != blank(tr):
            errors.append('div fence changed outside the title attribute')
        if len(re.findall(r'\btitle="', tr)) != 1 or tr.count('"') % 2:
            errors.append('title attribute quotes broken')
        em = re.search(r'\btitle="([^"]*)"', english)
        tm = re.search(r'\btitle="([^"]*)"', tr)
        english, tr = (em.group(1) if em else ''), (tm.group(1) if tm else '')
    elif kind == 'meta_title':
        if english.split(':', 1)[0] != tr.split(':', 1)[0]:
            errors.append('front-matter key changed')

    et, tt = tokens(english), tokens(tr)
    for cls in CLASSES:
        a = [' '.join(t.text.split()) for t in et if t.cls == cls]
        b = [' '.join(t.text.split()) for t in tt if t.cls == cls]
        if Counter(a) != Counter(b):
            missing = list((Counter(a) - Counter(b)).elements())
            extra = list((Counter(b) - Counter(a)).elements())
            msg = f'{cls} tokens differ'
            if missing:
                msg += ' | missing: ' + ' '.join(_short(x) for x in missing[:4])
            if extra:
                msg += ' | added: ' + ' '.join(_short(x) for x in extra[:4])
            errors.append(msg)
        elif a != b and opts.order != 'off':
            (errors if opts.order == 'error' else warnings).append(f'{cls} tokens reordered')

    if kind not in ('slide_title', 'div_title', 'html'):
        pe, pt = _prefix(kind, english), _prefix(kind, tr)
        if pe != pt:
            errors.append(f'line prefix changed: {pe!r} -> {pt!r}')
    if kind == 'table_row' and _cells(english) != _cells(tr):
        errors.append('table cell count changed')
    if kind == 'list_item' or kind == 'exercise':
        ne = len(re.findall(r'(?m)^\s*([-*+]|\d{1,3}[.)])\s', english))
        nt = len(re.findall(r'(?m)^\s*([-*+]|\d{1,3}[.)])\s', tr))
        if ne != nt:
            warnings.append(f'list markers: {ne} in English, {nt} in translation')

    be = set(balance_problems(english))
    for p in balance_problems(tr):
        if p not in be:
            errors.append(p)

    if BIDI_RE.search(tr):
        errors.append('bidi control character')
    if GLOSS_LABEL_RE.search(tr) and not GLOSS_LABEL_RE.search(english):
        warnings.append('English gloss with a language label (write the bare English: '
                        '"(padding)"): ' + _short(GLOSS_LABEL_RE.search(tr).group(0), 30))
    if closing_dollar_digit(tr) and not closing_dollar_digit(english):
        errors.append('closing $ followed by a digit: ' + _short(closing_dollar_digit(tr)[0]))

    glued = role_glued(tr)
    if glued and not role_glued(english):
        errors.append('role glued to the next word (add a space): '
                      + ' '.join(_short(x, 40) for x in glued[:3]))

    if opts.role_apostrophe != 'off':
        rap = role_apostrophe(tr)
        if rap and not role_apostrophe(english):
            msg = ('suffix or apostrophe attached to reference (use a bare postposition, '
                   'not an ending): ' + ' '.join(_short(x, 40) for x in rap[:3]))
            (errors if opts.role_apostrophe == 'error' else warnings).append(msg)

    if opts.nfc != 'off' and unicodedata.normalize('NFC', tr) != tr:
        if unicodedata.normalize('NFC', english) == english:
            (errors if opts.nfc == 'error' else warnings).append(
                'text is not Unicode NFC normalized (use precomposed characters)')

    if opts.vi_tone != 'off':
        vt = [m.group(0) for m in _VI_NEW_TONE_RE.finditer(strip_tokens(tr))]
        if vt:
            msg = ('new-style Vietnamese tone mark (use old style: hóa, tọa, lũy): '
                   + ' '.join(dict.fromkeys(vt)))
            (errors if opts.vi_tone == 'error' else warnings).append(msg)

    adj = cjk_adjacent(tr, opts.cjk_adjacent)
    if adj:
        errors.append('role or inline math touching a CJK character (add a space): '
                      + ' '.join(_short(x, 30) for x in adj[:3]))

    if opts.numbers == 'off':
        return errors, warnings
    en_text, tr_text = strip_tokens(english), strip_tokens(tr)
    if opts.thousands in ('space', 'dot'):
        en_text = _GROUP_COMMA_RE.sub(r'\1', en_text)
        if opts.thousands == 'space':
            tr_text = _GROUP_SPACE_RE.sub(r'\1', tr_text)
        else:
            tr_text = _GROUP_DOT_RE.sub(lambda m: m.group(1).replace('.', ''), tr_text)
    if opts.decimal == 'comma':
        tr_text = _DECIMAL_COMMA_RE.sub(r'\1.\2', tr_text)
    ne = Counter(NUMBER_RE.findall(en_text))
    nt = Counter(NUMBER_RE.findall(tr_text))
    if ne != nt:
        miss = list((ne - nt).elements())
        if miss:
            warnings.append('numbers not found: ' + ' '.join(miss[:6]))
    return errors, warnings


_NBSP_RULES = [
    # z. B., d. h., u. a., i. d. R., p. ex.: no break inside the abbreviation
    (re.compile(r'(?<![\w.])([A-Za-zÄÖÜäöü]\.|[Pp]\.) (?=[A-Za-zÄÖÜäöü]{1,2}\.)'), '\\1\u00a0'),
    # 10 000: no break inside a grouped number
    (re.compile(r'(\d) (?=\d{3}(?!\d))'), '\\1\u00a0'),
    # 24 GiB, 92.3 %, 92,3 %, 5 ms: no break between a number and its unit
    (re.compile(r'(\d) (?=(?:[kMGTP]i?B|[kMGTP]?FLOPS?|[kMG]?Hz|[mµn]?s|[kM]?W|°C|%|Mio\.|Mrd\.)(?![\w]))'), '\\1\u00a0'),
]

_TABLE_ALIGN_LINE_RE = re.compile(r'^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$')
_FR_GUILLEMET_OPEN_RE = re.compile(r'« +')
_FR_GUILLEMET_CLOSE_RE = re.compile(r'(?<=\S) +(?=»)')
_FR_HIGH_NARROW_RE = re.compile(r'(?<=[^\s«(]) +(?=[;?!])')
_FR_COLON_RE = re.compile(r'(?<=[^\s«(]) +(?=:(?!:|-))')


def _french_punct_line(line: str, at_line_start: bool) -> str:
    """Apply Imprimerie nationale no-break spaces to one plain-text line chunk."""
    if at_line_start and (_TABLE_ALIGN_LINE_RE.match(line)
                          or line.lstrip().startswith(':::')):
        return line
    line = _FR_GUILLEMET_OPEN_RE.sub('«\u00a0', line)
    line = _FR_GUILLEMET_CLOSE_RE.sub('\u00a0', line)
    line = _FR_HIGH_NARROW_RE.sub('\u202f', line)
    if at_line_start and re.match(r'^\s*:\s', line):
        # Quarto caption line `: Caption text : suite` — keep leading `: ` intact
        m = re.match(r'^(\s*:\s+)(.*)$', line)
        if m:
            return m.group(1) + _FR_COLON_RE.sub('\u00a0', m.group(2))
        return line
    return _FR_COLON_RE.sub('\u00a0', line)


def _french_punct_seg(seg: str, after_token: bool, line_start: bool) -> str:
    """Apply French high-punctuation spacing to an unprotected segment."""
    if not seg:
        return seg
    if after_token and seg.startswith(' '):
        rest = seg.lstrip(' ')
        if rest.startswith((';', '?', '!')):
            seg = '\u202f' + rest
        elif rest.startswith('»') or (rest.startswith(':') and not rest.startswith(('::', ':-'))):
            seg = '\u00a0' + rest
    lines = seg.split('\n')
    out = []
    for idx, ln in enumerate(lines):
        out.append(_french_punct_line(ln, line_start if idx == 0 else True))
    return '\n'.join(out)


def nbsp(text: str, punctuation: str | None = None) -> str:
    """Typography for languages with `typography: {nbsp: true}`: no-break
    spaces inside abbreviations (z. B., p. ex.), grouped numbers (10 000) and
    between a number and its unit (24 GiB, 45 %). With `punctuation='french'`,
    also puts U+202F before `;` `?` `!` and U+00A0 before `:` and inside
    `« … »` (Imprimerie nationale), skipping table alignment rows, `:::` div
    fences, and line-initial `:` markers. Protected tokens (code, math, links,
    tags) are left alone, except translatable `title`/`alt`/`aria-label`
    attributes on slide fences and HTML tags. Applied by the build; translators
    type ordinary spaces."""
    parts, last = [], 0
    after_tok = False
    line_start = True

    def fix(seg: str, is_after_tok: bool, is_line_start: bool) -> str:
        for rx, rep in _NBSP_RULES:
            seg = rx.sub(rep, seg)
        if punctuation == 'french':
            seg = _french_punct_seg(seg, is_after_tok, is_line_start)
        return seg

    def fix_attr_tok(tok_text: str) -> str:
        def _repl(m):
            attr_name = m.group(1)
            inner = m.group(0)[len(attr_name) + 2:-1]
            return f'{attr_name}="{fix(inner, False, False)}"'
        return _TRANSLATABLE_ATTR_RE.sub(_repl, tok_text)

    for m in _TOKEN_RE.finditer(text):
        seg = text[last:m.start()]
        parts.append(fix(seg, after_tok, line_start))
        tok = m.group(0)
        if m.lastgroup in ('attr', 'tag') and _TRANSLATABLE_ATTR_RE.search(tok):
            tok = fix_attr_tok(tok)
        parts.append(tok)
        last = m.end()
        after_tok = m.lastgroup not in ('comment',)
        line_start = tok.endswith('\n')
    parts.append(fix(text[last:], after_tok, line_start))
    return ''.join(parts)


_GROUP_COMMA_RE = re.compile(r'(?<![\w.])(\d{1,3}),(?=\d{3}(?:,\d{3})*(?![\d,]))')
_GROUP_SPACE_RE = re.compile(r'(\d)[ \u00a0\u202f](?=\d{3}(?!\d))')
_GROUP_DOT_RE = re.compile(r'(?<![\w.,])([1-9]\d{0,2}(?:\.\d{3})+)(?![\d.])')
_DECIMAL_COMMA_RE = re.compile(r'(?<![\w.,])(\d+),(\d+)(?![\d,])')


def _short(s: str, n: int = 40) -> str:
    s = ' '.join(s.split())
    return s if len(s) <= n else s[:n - 1] + '…'
