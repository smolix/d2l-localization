"""Build and deploy one language; the language menu; the UI strings file.

Contract with d2l-neu (DESIGN.md section 7):
  * a build is a `git worktree add` of d2l-neu at the aligned revision, with
    .venv-*, .env and data symlinked to the main checkout's;
  * every chapter .md with a translation is overwritten by the reconstructed
    translated page (same path);
  * D2L_LANG=<code> and D2L_LOCALE_FILE=<lang>/strings.yml select the UI
    strings; then `make all-quick` (or `make html`);
  * with a translation scope (scope.py, DESIGN.md section 13), the chapters
    outside it become placeholder pages before make, and _book/ is
    post-processed after it.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
import sys
import unicodedata
from pathlib import Path

import yaml

from . import config, forum, labels, landing, rtl, scope as scopes, tfile, xref
from .pseudo import L as PL, R as PR
from .protect import nbsp
from .segment import reconstruct
from .units import english_blocks

STATE = config.REPO / '_state'
BUILD_ROOT = Path(os.environ.get('L10N_BUILD_ROOT', str(config.REPO / '_build')))


# ── overlay ──────────────────────────────────────────────────────────

def translated_pages(lang, rev: str, stale: str = 'english', scope=None) -> dict:
    """english path -> reconstructed translated text, for files with any translation
    (only files inside `scope`, a scope.Scope, when one is given)."""
    out = {}
    if not lang.book.exists():
        return out
    book = set(config.book_files(rev))
    for p in sorted(lang.book.rglob('*.md')):
        rel = str(p.relative_to(lang.book))
        if rel not in book:
            raise config.L10nError(f'{lang.code}/book/{rel}: no such English file at {rev}')
        if scope is not None and not scope.includes(rel):
            continue
        entries = tfile.load(lang.book, rel)
        tr = tfile.translations(entries, stale)
        blocks = english_blocks(rev, rel)
        unknown = [a for a in entries if a not in {b.anchor for b in blocks}]
        if unknown:
            raise config.L10nError(f'{rel}: anchors not in the English file at {rev}: '
                                   + ' '.join(unknown[:5]) + ' (run l10n check)')
        typo = lang.raw.get('typography') or {}
        if typo.get('nbsp'):
            tr = {a: nbsp(t, punctuation=typo.get('punctuation')) for a, t in tr.items()}
        out[rel] = reconstruct(blocks, tr)
        if rel == 'index.md':
            out[rel] = landing.localize(out[rel], scopes.ui_strings(lang))
    return out


def prepare_worktree(lang, rev: str, workdir: Path | None = None) -> Path:
    sha = config.resolve_rev(rev)
    wt = (workdir or BUILD_ROOT / lang.code).resolve()
    if (wt / '.git').exists():
        config.git('checkout', '--detach', '-f', sha, cwd=wt)
        config.git('checkout', '-f', '--', '.', cwd=wt)
    else:
        wt.parent.mkdir(parents=True, exist_ok=True)
        if wt.exists() and any(wt.iterdir()):
            raise config.L10nError(f'{wt} exists and is not a worktree')
        config.git('worktree', 'add', '--detach', str(wt), sha)
    for name in [p.name for p in config.D2L_NEU.glob('.venv-*')] + ['.env', 'data']:
        src, dst = config.D2L_NEU / name, wt / name
        if src.exists() and not dst.exists() and not dst.is_symlink():
            dst.symlink_to(src)
    # The venvs are the main checkout's. A fresh checkout's pyproject.toml/uv.lock
    # are newer than their .synced stamps, so make would `uv sync` the shared
    # venvs to this revision's lock; date the files back so it does not.
    for name in ('pyproject.toml', 'uv.lock', 'tools/check_runtime_deps.py'):
        if (wt / name).exists():
            os.utime(wt / name, (0, 0))
    main_lock = config.D2L_NEU / 'uv.lock'
    if main_lock.exists() and (wt / 'uv.lock').exists() and \
            main_lock.read_bytes() != (wt / 'uv.lock').read_bytes():
        print(f'warning: uv.lock at {rev} differs from {main_lock}; the build uses the main '
              'checkout\'s venvs as they are', file=sys.stderr)
    lfs = subprocess.run(['git', 'lfs', 'ls-files'], cwd=wt, capture_output=True, text=True)
    if lfs.returncode == 0 and any(l.split()[1:2] == ['-'] for l in lfs.stdout.splitlines()):
        print('materializing Git-LFS files (git lfs pull) ...', file=sys.stderr)
        config.git('lfs', 'pull', cwd=wt)
    return wt


# Edits to the tag's tools that every translated build needs (scope.apply_patches
# checks that each anchor occurs once). gen_pdf.py's PDF _quarto.yml gives no
# output-file, so Quarto names the .tex after the (translated) book title and
# build_one_pdf.sh, which looks for Dive-into-Deep-Learning.tex, finds none.
TITLE_ANCHOR = "  title: {_yaml_str(i18n.t('book.title'))}\n"


# build_part_pdfs.py checks the full book's preamble for the 10pt class option
# right after `\documentclass[`; a translated book puts its babel language
# (e.g. `ngerman,`) first, so the check refuses a correct .tex.
DOCCLASS_OLD = "re.search(r'\\\\documentclass\\[\\s*' + PDF_FONTSIZE + ',', preamble)"
DOCCLASS_NEW = "re.search(r'\\\\documentclass\\[[^\\]]*\\b' + PDF_FONTSIZE + ',', preamble)"


# build_date.py writes the PDF's version line as "{\small" + pdf.version; a
# version that starts with a letter of the language (Arabic: "كتاب ...")
# makes one undefined control sequence under LuaTeX ("\smallكتاب"; d2l-neu
# adds the space unless a control sequence follows). Translated, always.
SMALL_OLD = "'\\\\noindent{\\\\small' + version + '}\\\\newpage')"
SMALL_NEW = "'\\\\noindent{\\\\small ' + version + '}\\\\newpage')  # l10n build"


def fix_tag_tools(wt: Path):
    bd = wt / 'tools' / 'build_date.py'
    if bd.exists() and SMALL_OLD in bd.read_text(encoding='utf-8'):
        scopes.apply_patches(wt, [('tools/build_date.py', SMALL_OLD, SMALL_NEW)])
    gen_pdf = wt / 'tools' / 'gen_pdf.py'
    if gen_pdf.exists() and 'output-file' not in gen_pdf.read_text(encoding='utf-8'):
        scopes.apply_patches(wt, [('tools/gen_pdf.py', TITLE_ANCHOR,
                                   TITLE_ANCHOR + '  output-file: Dive-into-Deep-Learning'
                                   '  # l10n build\n')])
    parts = wt / 'tools' / 'build_part_pdfs.py'
    if parts.exists() and DOCCLASS_OLD in parts.read_text(encoding='utf-8'):
        scopes.apply_patches(wt, [('tools/build_part_pdfs.py', DOCCLASS_OLD, DOCCLASS_NEW)])
    en_yml = wt / 'i18n' / 'en.yml'
    if en_yml.exists() and 'fonts.emphasis:' not in en_yml.read_text(encoding='utf-8'):
        _apply_tag_patch(wt, EMPHASIS_PATCH)
    fit = wt / 'tools' / 'pptx_fit.py'
    if fit.exists() and 'LINE_WIDE' not in fit.read_text(encoding='utf-8'):
        _apply_tag_patch(wt, PPTX_PATCH)
    fl = wt / 'tools' / 'fix_latex.py'
    if fl.exists() and 'def heading_re' not in fl.read_text(encoding='utf-8'):
        _apply_tag_patch(wt, HEADING_PATCH)
    if parts.exists() and 'contentsname{Table of contents}' in parts.read_text(encoding='utf-8'):
        _apply_tag_patch(wt, TOC_PATCH)
    i18n = wt / 'tools' / 'i18n.py'
    if i18n.exists():
        text = i18n.read_text(encoding='utf-8')
        if CJK_LINES_OLD in text and 'CJKspace' not in text:
            scopes.apply_patches(wt, [('tools/i18n.py', CJK_LINES_OLD, CJK_LINES_NEW)])
        if LOCALE_LATEX_MARK not in text:
            scopes.apply_patches(wt, [('tools/i18n.py', LOCALE_LATEX_ANCHOR,
                                       LOCALE_LATEX_ANCHOR + locale_latex_line())])
        if HTML_FONT_OLD in text:
            scopes.apply_patches(wt, [('tools/i18n.py', HTML_FONT_OLD, HTML_FONT_NEW)])
    if fit.exists():
        text = fit.read_text(encoding='utf-8')
        if PPTX_CS_MARK not in text and text.count(PPTX_CS_ANCHOR) == 1:
            scopes.apply_patches(wt, [('tools/pptx_fit.py', PPTX_CS_ANCHOR, PPTX_CS_NEW)])


# PowerPoint sets Devanagari in the theme's complex-script (cs) font. The tag
# fills that slot for Arabic only, so a Hindi deck named none and each viewer's
# PowerPoint picked its own. Mangal is the Devanagari font Office's own themes
# name (and Windows ships); the fit keeps measuring with the installed Noto.
PPTX_CS_FONTS = {('cs', 'hi'): 'Mangal'}
PPTX_CS_MARK = '# l10n build: theme script font'
PPTX_CS_ANCHOR = '        name = locale_font(slot)\n'
PPTX_CS_NEW = ('        name = locale_font(slot) or {!r}.get((slot, _i18n().catalog().get("code")))'
               '  {}\n').format(PPTX_CS_FONTS, PPTX_CS_MARK)


# xdvipdfmx writes each glyph's text as the highest code point the font maps to
# it. Source Serif 4 and Source Sans 3 share one glyph between Greek letters and
# look-alike symbols, so Greek text copied or searched in the PDF read ∆
# (increment) for Δ, Ω (ohm) for Ω and, in the sans, ϕ for φ. The Greek build
# drops those symbol aliases from its copies of the text fonts (they never occur
# in the Greek prose; math takes them from the math font).
FONT_CMAP_DROP = {'el': {'SourceSerif4-*.ttf': (0x2206, 0x2126),
                         'SourceSans3-*.ttf': (0x2206, 0x2126, 0x03D5)}}


def fix_font_cmaps(lang, wt: Path) -> int:
    """Drop FONT_CMAP_DROP's aliases from the worktree's fonts; the number of
    fonts changed (the worktree is reset to the tag before every build)."""
    drops = FONT_CMAP_DROP.get(lang.code)
    if not drops:
        return 0
    from fontTools.ttLib import TTFont
    n = 0
    for pattern, cps in drops.items():
        for path in sorted((wt / 'static' / 'fonts').glob(pattern)):
            font = TTFont(path)
            changed = False
            for table in font['cmap'].tables:
                for cp in cps:
                    if cp in table.cmap:
                        del table.cmap[cp]
                        changed = True
            if changed:
                font.save(path)
                n += 1
    return n


# The locale's HTML font stack (fonts.html.sans: Noto Sans JP/SC/KR/Devanagari)
# is a `body` rule in a <style> that Quarto puts before _d2l-style.css, whose
# own `body` rule (the English stack) has the same specificity and wins: the
# CJK and Devanagari text fell back to whatever font the reader's system has
# (and the Hindi danda took a gap from another font). `html body` outranks it.
HTML_FONT_OLD = "css.append(f'body, .d2l-landing {{ font-family:"
HTML_FONT_NEW = "css.append(f'html body, .d2l-landing {{ font-family:"


# LaTeX the tag's latex_locale_preamble() lacks for some languages, added after
# its xeCJK lines (PDF book, part PDFs and Beamer decks alike):
#
# * Greek (el): running heads, the table-of-contents title and the deck kickers
#   go through \MakeUppercase, which takes its case rules from \BCPdata{casing};
#   babel's greek.ldf leaves that `und`, so the capitals kept their accents
#   ("ΠΕΡΙΕΧΟΜΈΝΩΝ"). Greek drops the tonos in all-caps; the kernel's `el`
#   mapping does that (and keeps the dialytika: ΐ -> Ϊ).
# * Devanagari (hi): Source Serif 4, Source Sans 3 and Inconsolata have no
#   Devanagari. The tag's d2l-preamble.tex already sets each Devanagari run in
#   its own font (the \bookdevaclass inter-character class) but with a
#   regular-only subset of Noto Sans Devanagari holding the glyphs of the
#   English book. A Hindi book needs the full fonts: serif in serif text, sans
#   in headings, sans text and code, bold in bold. Beamer decks have no such
#   switch, so the class is allocated here when the preamble has none. Scaled
#   1.1: at the Latin size the Devanagari headline sits barely above Source
#   Serif's x-height and the text reads a size smaller. The leading grows by
#   10% too: the marks above and below (ँ ॉ ृ ु) otherwise touch and TeX
#   pushes such lines apart, unevenly. Running heads upright: book.cls slants
#   them, and only the Latin chapter number leaned.
DEVANAGARI_LATEX = r"""% Devanagari text (d2l-localization l10n build)
\newfontfamily\ltndevarm{Noto Serif Devanagari}[Script=Devanagari, Scale=1.1]
\newfontfamily\ltndevasf{Noto Sans Devanagari}[Script=Devanagari, Scale=1.1]
\makeatletter
\def\ltn@devafont{\edef\ltn@fam{\f@family}\edef\ltn@rm{\rmdefault}%
  \ifx\ltn@fam\ltn@rm\ltndevarm\else\ltndevasf\fi}
\@ifundefined{bookdevaclass}{%
  \newXeTeXintercharclass\bookdevaclass
  \count@="0900 \loop\XeTeXcharclass\count@=\bookdevaclass
    \ifnum\count@<"097F \advance\count@\@ne\repeat
  \count@="A8E0 \loop\XeTeXcharclass\count@=\bookdevaclass
    \ifnum\count@<"A8FF \advance\count@\@ne\repeat
  \XeTeXcharclass"200C=\bookdevaclass
  \XeTeXcharclass"200D=\bookdevaclass
  \count@=\z@
  \loop
    \XeTeXinterchartoks\count@\bookdevaclass={\begingroup\bookdevafont}%
    \XeTeXinterchartoks\bookdevaclass\count@={\endgroup}%
  \ifnum\count@<4095 \advance\count@\@ne\repeat
  \XeTeXinterchartoks\bookdevaclass\bookdevaclass={}%
  \XeTeXinterchartokenstate=1
}{}
\let\bookdevafont\ltn@devafont
\makeatother
\linespread{1.1}
% book.cls sets the running heads slanted; Devanagari has no slant, so the
% chapter number leaned beside upright text ("अध्याय 1.")
\let\slshape\upshape
"""
GREEK_CASE_LATEX = r"""% Greek capitals without accents (d2l-localization l10n build)
\ExplSyntaxOn
\RenewExpandableDocumentCommand \MakeUppercase { O{lang=el} +m }
  { \exp_not:c { MakeUppercase \c_space_tl \c_space_tl \c_space_tl } [#1] {#2} }
\ExplSyntaxOff
"""
LOCALE_LATEX = {'el': GREEK_CASE_LATEX, 'hi': DEVANAGARI_LATEX}
# system fonts each language's LaTeX names (fc-list; Ubuntu fonts-noto-core)
LOCALE_FONTS = {'hi': ('Noto Serif Devanagari', 'Noto Sans Devanagari')}
LOCALE_LATEX_ANCHOR = '    out = latex_cjk_preamble()\n'
LOCALE_LATEX_MARK = '# l10n build: locale LaTeX'


def locale_latex_line() -> str:
    return (f'    out += {LOCALE_LATEX!r}.get(catalog().get("code"), "")  '
            f'{LOCALE_LATEX_MARK}\n')


def check_locale_fonts(lang):
    """Stop before the build when a font the language's LaTeX names is not
    installed (XeTeX would set its text in nothing but "Missing character"
    lines)."""
    missing = [f for f in LOCALE_FONTS.get(lang.code, ())
               if not rtl.resolve(f)]
    if missing:
        raise config.L10nError(f'{lang.code}: font(s) {", ".join(missing)} not installed '
                               '(fc-list; Ubuntu: apt install fonts-noto-core)')


# xeCJK drops the spaces between CJK characters by default, which is right for
# Chinese and Japanese but runs Korean words together in the PDFs and Beamer
# decks ("데이터조작" for "데이터 조작"): Korean separates words with spaces.
# CJKspace=true keeps them. Applied to every tag whose i18n.py lacks it.
CJK_LINES_OLD = "    lines = ['\\\\usepackage{xeCJK}', f'\\\\setCJKmainfont{{{main}}}']\n"
CJK_LINES_NEW = (CJK_LINES_OLD +
                 "    if cat.get('code') == 'ko':  # Korean words are space-separated\n"
                 "        lines.append('\\\\xeCJKsetup{CJKspace=true}')  # l10n build\n")


# smolix/d2l-neu#353 (021c717b9), the build files only: the fonts.emphasis
# setting (bold *…* for ja). Applied to tags that predate it.
EMPHASIS_PATCH = Path(__file__).with_name('tag-patches') / 'fonts-emphasis.patch'


# The PowerPoint fit for CJK and Arabic-script text (tools/pptx_fit.py, the
# d2l-neu change of the same name): measured in the locale's fonts, CJK lines
# broken between characters, exact line pitches, the theme's East Asian font.
# Applied to tags whose pptx_fit.py predates it (en-2026.11.27: Japanese
# slides measured at half width overflowed). On such a tag the Arabic-script
# fonts are no catalog keys: the fit measures with Noto Sans Arabic and
# rtl.py's rtl_pptx names the locale's sans in the theme.
PPTX_PATCH = Path(__file__).with_name('tag-patches') / 'pptx-scripts.patch'


# pandoc wraps a long heading in the .tex ("\\chapter*{Список\nлітератури}"),
# so a localized heading of two or more words is not found by a literal match:
# build_part_pdfs.py's References lookup (bibliography(), the end of the last
# part) crashed for uk, and fix_latex.py's references role and the first
# chapter (arabic page numbers) could miss. The d2l-neu change (PR #357)
# matches any whitespace between the words (fix_latex.heading_re). Applied to
# tags whose fix_latex.py predates it (en-2026.11.27).
HEADING_PATCH = Path(__file__).with_name('tag-patches') / 'heading-wrap.patch'


# build_part_pdfs.py wrote "\\renewcommand*\\contentsname{Table of contents}"
# before each part PDF's table of contents, in every language (de, ar, uk
# parts said "Table of contents"). The d2l-neu change (PR #357, toc_title)
# takes the heading the full book's .tex has before its \\tableofcontents.
# After HEADING_PATCH, whose build_part_pdfs.py it is made against.
TOC_PATCH = Path(__file__).with_name('tag-patches') / 'part-toc-title.patch'


EMPHASIS_ANCHOR = 'fonts.pdf.cjk_mono: null\n'
EMPHASIS_LINES = ('# How *…* (emphasis) is set in the HTML book, the PDFs and the Beamer decks:\n'
                  '# italic, or bold for scripts whose fonts have no italic (Japanese).\n'
                  'fonts.emphasis: italic\n')


# The Arabic-script font settings (rtl.py), as d2l-neu's i18n/en.yml has
# them from the tag that supports them natively.
RTL_LINES = ('# Arabic-script fonts (system fonts, fc-list): set for a right-to-left locale\n'
             '# (ar, fa, ur); its PDFs and Beamer decks then build with LuaLaTeX and babel\n'
             '# (tools/rtl.py). fonts.pdf.arabic sets the body text, fonts.pdf.arabic_sans\n'
             '# headings, decks and code comments; either one alone serves for both.\n'
             'fonts.pdf.arabic: null\n'
             'fonts.pdf.arabic_sans: null\n')


def patched_en_yml(text: str) -> str:
    """The tag's i18n/en.yml as the build sees it after fix_tag_tools, so that
    `l10n strings` writes the settings the patches add (fonts.emphasis) and
    the ones the build handles for older tags (fonts.pdf.arabic*, rtl.py)."""
    if 'fonts.emphasis:' not in text and text.count(EMPHASIS_ANCHOR) == 1:
        text = text.replace(EMPHASIS_ANCHOR, EMPHASIS_ANCHOR + EMPHASIS_LINES)
    if 'fonts.pdf.arabic:' not in text and text.count(EMPHASIS_ANCHOR) == 1:
        text = text.replace(EMPHASIS_ANCHOR, EMPHASIS_ANCHOR + RTL_LINES)
    return text


def _apply_tag_patch(wt: Path, patch: Path):
    for args in (['--check'], []):
        r = subprocess.run(['git', 'apply', *args, str(patch)], cwd=wt,
                           capture_output=True, text=True)
        if r.returncode:
            raise config.L10nError(f'cannot apply {patch.name} to the tag\'s tools: '
                                   f'{r.stderr.strip()}')


# Section/chapter reference wording (xref.py): build_one_pdf.sh runs the
# worktree's .l10n/xref.py on the fix_latex-patched .tex before xelatex, when
# the build has written .l10n/xref.json (a language with xref.* templates).
XREF_TEX_ANCHOR = 'python3 tools/fix_latex.py "_pdf/$fw/Dive-into-Deep-Learning.tex"\n'
XREF_TEX_HOOK = ('[ ! -f .l10n/xref.json ] || python3 .l10n/xref.py tex '
                 '"_pdf/$fw/Dive-into-Deep-Learning.tex" || exit 1  # l10n build: xref wording\n')


def patch_xref_hook(wt: Path):
    """Add the xref hook to the worktree's build_one_pdf.sh (once)."""
    sh = wt / 'tools' / 'build_one_pdf.sh'
    if XREF_TEX_HOOK not in sh.read_text(encoding='utf-8'):
        scopes.apply_patches(wt, [('tools/build_one_pdf.sh', XREF_TEX_ANCHOR,
                                   XREF_TEX_ANCHOR + XREF_TEX_HOOK)])


def setup_xref(lang, wt: Path, env: dict) -> dict | None:
    """Prepare the worktree for the language's xref.* templates: the settings
    .l10n/xref.json (templates and the words to replace: Quarto's for HTML,
    gen_pdf.py's pdf.section/pdf.chapter for LaTeX), the script
    .l10n/xref.py and the hook in build_one_pdf.sh. None (and no settings
    file, so the hook does nothing) for a language without templates."""
    tpls = scopes.xref_templates(lang)
    d = wt / '.l10n'
    if not tpls:
        for name in ('xref.json', 'xref.py'):
            (d / name).unlink(missing_ok=True)
        return None
    patch_xref_hook(wt)
    helper = scopes.run_helper(wt, env, {})
    terms, pdf = helper['terms'], helper.get('pdf_terms') or {}
    cfg = {'templates': tpls,
           'html_words': {'sec': terms['Section'], 'ch': terms['Chapter']},
           'tex_words': {'sec': pdf.get('Section'), 'ch': pdf.get('Chapter')}}
    d.mkdir(exist_ok=True)
    (d / 'xref.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + '\n',
                                 encoding='utf-8')
    shutil.copy2(Path(xref.__file__), d / 'xref.py')
    return cfg


# Right-to-left PDFs and Beamer decks (rtl.py): with fonts.pdf.arabic set,
# the build writes .l10n/rtl.json and .l10n/rtl.py and these hook lines (each
# marked RTL_MARK) make the tag's tools use them: gen_pdf.py rewrites the PDF
# _quarto.yml for LuaLaTeX and babel, build_one_pdf.sh, build_part_pdfs.py and
# slides_to_beamer.py compile with LuaLaTeX, slides_to_beamer.py adds the
# babel preamble to the deck header, slides_to_pptx.py sets the paragraphs
# right to left. Without .l10n/rtl.json they do nothing.
RTL_MARK = '# l10n build: RTL'
RTL_PY = ("L10N_RTL = Path(__file__).resolve().parent.parent / '.l10n' / 'rtl.py'  "
          f"{RTL_MARK}\n"
          "L10N_RTL = (__import__('runpy').run_path(str(L10N_RTL))\n"
          f"            if L10N_RTL.with_name('rtl.json').exists() else None)  {RTL_MARK}\n"
          f"L10N_ENGINE = L10N_RTL['engine']() if L10N_RTL else 'xelatex'  {RTL_MARK}\n")
RTL_SH_ROOT = 'root="$(pwd)"\n'
RTL_SH_ENGINE = ('engine=xelatex; [ ! -f .l10n/rtl.json ] || engine="$(python3 .l10n/rtl.py engine)"'
                 f' || exit 1  {RTL_MARK}\n')
RTL_SH_RUNS = 'xelatex -interaction=nonstopmode Dive-into-Deep-Learning.tex > /dev/null 2>&1\n' * 3
RTL_YML_WRITE = "    (dst / '_quarto.yml').write_text(yml, encoding='utf-8')\n"
RTL_YML_HOOK = (f"    if L10N_RTL:  {RTL_MARK}\n"
                f"        yml = L10N_RTL['quarto_yml'](yml, dst, i18n.quarto_overrides())  {RTL_MARK}\n")
RTL_PARTS_RUN = "        subprocess.run(['xelatex', '-interaction=nonstopmode',\n"
RTL_BEAMER_RUN = "            r = subprocess.run(['xelatex', '-interaction=nonstopmode',\n"
RTL_PPTX_WRITE = "        pptx.write_bytes(tmp_out.read_bytes())\n"
RTL_PPTX_HOOK = (f"        if L10N_RTL:  {RTL_MARK}\n"
                 f"            L10N_RTL['rtl_pptx'](tmp_out)  {RTL_MARK}\n")
RTL_BEAMER_HEADER = "            '\\\\input{d2l-beamer}\\n\\\\InputIfFileExists{sizes}{}{}\\n'\n"


def rtl_edits() -> list:
    """[(path, old, new)]: the RTL hooks in the tag's tools."""
    return [
        ('tools/build_one_pdf.sh', RTL_SH_ROOT, RTL_SH_ROOT + RTL_SH_ENGINE),
        ('tools/build_one_pdf.sh', RTL_SH_RUNS, RTL_SH_RUNS.replace('xelatex ', '"$engine" ')),
        ('tools/gen_pdf.py', 'import i18n\n', 'import i18n\n' + RTL_PY),
        ('tools/gen_pdf.py', RTL_YML_WRITE, RTL_YML_HOOK + RTL_YML_WRITE),
        ('tools/build_part_pdfs.py', 'import i18n  # noqa: E402\n',
         'import i18n  # noqa: E402\n' + RTL_PY),
        ('tools/build_part_pdfs.py', RTL_PARTS_RUN, RTL_PARTS_RUN.replace("'xelatex'", 'L10N_ENGINE')),
        ('tools/slides_to_beamer.py', 'import i18n  # noqa: E402\n',
         'import i18n  # noqa: E402\n' + RTL_PY),
        ('tools/slides_to_beamer.py', RTL_BEAMER_HEADER,
         RTL_BEAMER_HEADER.rstrip('\n')
         + f"\n            + (L10N_RTL['beamer_preamble']() if L10N_RTL else '')  {RTL_MARK}\n"),
        ('tools/slides_to_beamer.py', RTL_BEAMER_RUN, RTL_BEAMER_RUN.replace("'xelatex'", 'L10N_ENGINE')),
        ('tools/slides_to_pptx.py', 'import pptx_fit  # noqa: E402\n',
         'import pptx_fit  # noqa: E402\n' + RTL_PY),
        ('tools/slides_to_pptx.py', RTL_PPTX_WRITE, RTL_PPTX_HOOK + RTL_PPTX_WRITE),
    ]


def patch_rtl_hooks(wt: Path):
    """Add the RTL hooks to the worktree's tools (once: a file that has them
    is left as it is)."""
    edits = [e for e in rtl_edits() if RTL_MARK not in (wt / e[0]).read_text(encoding='utf-8')]
    scopes.apply_patches(wt, edits)


def native_rtl(wt: Path) -> bool:
    """The tag supports the Arabic-script settings itself (d2l-neu i18n)."""
    en = wt / 'i18n' / 'en.yml'
    return en.exists() and 'fonts.pdf.arabic:' in en.read_text(encoding='utf-8')


def setup_rtl(lang, wt: Path) -> dict | None:
    """Prepare the worktree for a right-to-left language's PDFs and Beamer
    decks (rtl.py): .l10n/rtl.json, .l10n/rtl.py and the hooks. None (and
    no settings file, so the hooks do nothing) for a language without
    Arabic-script fonts or a tag that handles them itself."""
    d = wt / '.l10n'
    cfg = scopes.rtl_settings(lang)
    if not cfg or native_rtl(wt):
        for name in ('rtl.json', 'rtl.py'):
            (d / name).unlink(missing_ok=True)
        return None
    if not shutil.which(cfg['engine']):
        raise config.L10nError(f'{lang.code}: the PDFs need {cfg["engine"]} '
                               '(TeX Live: texlive-luatex), which is not on PATH')
    cfg['files'] = {}
    for name in dict.fromkeys((cfg['rm'], cfg['sf'])):
        cfg['files'][name] = rtl.resolve(name)
        if not cfg['files'][name]:
            raise config.L10nError(f'{lang.code}/strings.yml: font {name!r} '
                                   '(fonts.pdf.arabic*) is not installed (fc-list)')
    patch_rtl_hooks(wt)
    d.mkdir(exist_ok=True)
    (d / 'rtl.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + '\n',
                                encoding='utf-8')
    shutil.copy2(Path(rtl.__file__), d / 'rtl.py')
    return cfg


# Right-to-left HTML pages and reveal.js decks (rtl.RTL_HTML_CSS,
# RTL_DECK_CSS; d2l-neu PR #357): for a dir: rtl language whose tag lacks
# them, hook lines marked RTL_HTML_MARK add the CSS to the tag's
# i18n._head_extras (the head include of every page) and
# gen_slides._localized_deck_css. Both check the catalog's dir themselves.
RTL_HTML_MARK = '# l10n build: RTL HTML'
RTL_HEAD_ANCHOR = "    if css:\n        out.append('<style>\\n' + '\\n'.join(css) + '\\n</style>')\n"
RTL_DECK_ANCHOR = "    return '<style>' + ' '.join(rules) + '</style>' if rules else ''\n"


def rtl_html_edits() -> list:
    """[(path, old, new)]: the RTL CSS hooks in the tag's i18n.py and
    gen_slides.py."""
    return [('tools/i18n.py', RTL_HEAD_ANCHOR,
             f"    if cat['dir'] == 'rtl':  {RTL_HTML_MARK}\n"
             f"        css.append({rtl.RTL_HTML_CSS!r})  {RTL_HTML_MARK}\n" + RTL_HEAD_ANCHOR),
            ('tools/gen_slides.py', RTL_DECK_ANCHOR,
             f"    if i18n.setting('dir') == 'rtl':  {RTL_HTML_MARK}\n"
             f"        rules.append({rtl.RTL_DECK_CSS!r})  {RTL_HTML_MARK}\n" + RTL_DECK_ANCHOR)]


def native_rtl_html(wt: Path) -> bool:
    """The tag's i18n.py writes the right-to-left CSS itself, the logo rule
    included (d2l-neu has RTL_HTML_CSS since PR #357, the logo since #359)."""
    i18n_py = wt / 'tools' / 'i18n.py'
    text = i18n_py.read_text(encoding='utf-8') if i18n_py.exists() else ''
    return 'RTL_HTML_CSS' in text and rtl.RTL_LOGO_MARK in text


def setup_rtl_html(lang, wt: Path) -> bool:
    """Add the RTL CSS hooks for a dir: rtl language (once); False for a
    left-to-right language or a tag that has the CSS."""
    if lang.dir != 'rtl' or native_rtl_html(wt):
        return False
    scopes.apply_patches(wt, [e for e in rtl_html_edits()
                              if RTL_HTML_MARK not in (wt / e[0]).read_text(encoding='utf-8')])
    return True


# The HTML references page (references.qmd, tracked) is titled "References" at
# tags before d2l-neu PR #357, whose i18n render writes the title from
# pdf.references; so its sidebar entry and <title> stayed English. For such a
# tag the build writes the language's pdf.references into the worktree's
# copy (prepare_worktree restores the file before each build).
REFS_TITLE = '# References {.unnumbered}\n'


def native_references(wt: Path) -> bool:
    i18n_py = wt / 'tools' / 'i18n.py'
    return i18n_py.exists() and 'def references_page(' in i18n_py.read_text(encoding='utf-8')


def setup_references(lang, wt: Path) -> str | None:
    """Title the worktree's references.qmd with the language's pdf.references;
    the title, or None (English word, no references.qmd, or a tag that does
    it itself)."""
    path, qmd = lang.root / 'strings.yml', wt / 'references.qmd'
    if not path.exists() or not qmd.exists() or native_references(wt):
        return None
    word = scopes._flatten(yaml.safe_load(path.read_text(encoding='utf-8')) or {}).get(
        'pdf.references')
    if not isinstance(word, str) or not word.strip() or word.strip() == 'References':
        return None
    title = f'# {word.strip()} {{.unnumbered}}\n'
    if not qmd.read_text(encoding='utf-8').startswith(title):
        scopes.apply_patches(wt, [('references.qmd', REFS_TITLE, title)])
    return word.strip()


# Quarto's words and the chapter word in the PDFs (labels.py): the build
# writes .l10n/labels.json and .l10n/labels.py, and these hook lines make the
# tag's gen_pdf.py pass the PDF _quarto.yml through labels.quarto_yml (after
# the RTL hook, whose language block of the quarto.* keys it replaces).
# Without .l10n/labels.json they do nothing.
LABELS_MARK = '# l10n build: labels'
LABELS_PY = ("L10N_LABELS = Path(__file__).resolve().parent.parent / '.l10n' / 'labels.py'  "
             f"{LABELS_MARK}\n"
             "L10N_LABELS = (__import__('runpy').run_path(str(L10N_LABELS))\n"
             f"               if L10N_LABELS.with_name('labels.json').exists() else None)  {LABELS_MARK}\n")
LABELS_YML_HOOK = (f"    if L10N_LABELS:  {LABELS_MARK}\n"
                   f"        yml = L10N_LABELS['quarto_yml'](yml, dst)  {LABELS_MARK}\n")


def labels_edits() -> list:
    """[(path, old, new)]: the labels hooks in the tag's gen_pdf.py."""
    return [('tools/gen_pdf.py', 'import i18n\n', 'import i18n\n' + LABELS_PY),
            ('tools/gen_pdf.py', RTL_YML_WRITE, LABELS_YML_HOOK + RTL_YML_WRITE)]


def native_labels(wt: Path) -> bool:
    """The tag's gen_pdf.py writes Quarto's words and the chapter word into
    every localized PDF itself (d2l-neu i18n.quarto_words)."""
    i18n_py = wt / 'tools' / 'i18n.py'
    return i18n_py.exists() and 'def quarto_words(' in i18n_py.read_text(encoding='utf-8')


def setup_labels(lang, wt: Path) -> dict | None:
    """Prepare the worktree for the language's words in the PDFs
    (labels.py): .l10n/labels.json, .l10n/labels.py and the hooks. None
    (and no settings file, so the hooks do nothing) for a language that
    changes no word or a tag that writes them itself."""
    d = wt / '.l10n'
    path = lang.root / 'strings.yml'
    flat = (scopes._flatten(yaml.safe_load(path.read_text(encoding='utf-8')) or {})
            if path.exists() else {})
    flat.setdefault('code', lang.code)
    if flat.get('pdf.lang') == 'es':
        # babel-spanish accents \lim, \max and \min by default. The full and
        # per-part PDFs both inherit this worktree preamble.
        preamble = wt / 'static' / 'd2l-preamble.tex'
        operators = r'\AtBeginDocument{\ifdefined\unaccentedoperators\unaccentedoperators\fi}'
        text = preamble.read_text(encoding='utf-8')
        if operators not in text:
            preamble.write_text(text.rstrip('\n') + '\n\n' + operators + '\n', encoding='utf-8')
    cfg = None if native_labels(wt) else labels.settings(
        flat, labels.quarto_language_dir(wt))
    if not cfg:
        for name in ('labels.json', 'labels.py'):
            (d / name).unlink(missing_ok=True)
        return None
    edits = [e for e in labels_edits()
             if LABELS_MARK not in (wt / e[0]).read_text(encoding='utf-8')]
    scopes.apply_patches(wt, edits)
    d.mkdir(exist_ok=True)
    (d / 'labels.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + '\n',
                                   encoding='utf-8')
    shutil.copy2(Path(labels.__file__), d / 'labels.py')
    return cfg


def overlay(lang, rev: str, wt: Path, stale='english', scope=None) -> list:
    pages = translated_pages(lang, rev, stale, scope)
    for rel, text in pages.items():
        (wt / rel).write_text(text, encoding='utf-8')
    return sorted(pages)


def build_env(lang, wt: Path | None = None) -> dict:
    env = dict(os.environ)
    env['D2L_LANG'] = lang.code
    strings = lang.root / 'strings.yml'
    if strings.exists():
        # without the localization-side l10n.* keys, which the tag's i18n.py
        # does not know (written into the worktree)
        locale = scopes.build_locale_file(lang, wt) if wt else strings.resolve()
        env['D2L_LOCALE_FILE'] = str(locale)
    else:
        print(f'note: no {lang.code}/strings.yml; UI strings stay English '
              f'(run l10n strings {lang.code})', file=sys.stderr)
        env.pop('D2L_LOCALE_FILE', None)
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env.setdefault(v, '8')
    env.setdefault('UPLOAD_JOBS', '8')
    return env


def build(lang, rev: str | None = None, html_only=False, workdir=None, target=None,
          stale='english', dry_run=False) -> Path:
    rev = rev or lang.aligned
    if not rev:
        raise config.L10nError(f'{lang.code} has no pinned revision')
    if lang.pinned and lang.pinned_next and rev == lang.pinned_next:
        print(f'note: building the in-progress bump target {rev} '
              f'(pinned: {lang.pinned}); stale blocks show English', file=sys.stderr)
    wt = prepare_worktree(lang, rev, workdir)
    sc = scopes.for_language(lang, rev)
    pages = overlay(lang, rev, wt, stale, sc)
    print(f'{len(pages)} translated page(s) overlaid in {wt}')
    fix_tag_tools(wt)
    check_locale_fonts(lang)
    nf = fix_font_cmaps(lang, wt)
    if nf:
        print(f'fonts: dropped symbol aliases of Greek letters from {nf} font(s)')
    fr = forum.apply(lang, wt)
    if fr:
        print(f'forum: {fr[0]} link(s) to {lang.code} topics, {fr[1]} kept on the English forum')
    env = build_env(lang, wt)
    xr = setup_xref(lang, wt, env)
    rt = setup_rtl(lang, wt)
    lb = setup_labels(lang, wt)
    rh = setup_rtl_html(lang, wt)
    refs = setup_references(lang, wt)
    if lb:
        print(f'labels: {len(lb["language"])} Quarto word(s) in the PDF'
              + (f', chapter word {lb["chapter"]!r}' if lb.get('chapter') else ''))
    if rt:
        print(f'rtl: PDFs and Beamer decks with {rt["engine"]} and babel ({rt["babel"]}), '
              f'fonts {rt["rm"]!r} / {rt["sf"]!r}')
    if rh:
        print('rtl: page arrows, sidebar chevrons and breadcrumbs in the reading direction')
    if refs:
        print(f'references page titled {refs!r}')
    if xr:
        print(f'xref: sections as {xref.fill(xr["templates"].get("sec", "{n}"), "N", " ")!r}, '
              f'chapters as {xref.fill(xr["templates"].get("ch", "{n}"), "N", " ")!r}')
    prep = None
    if not sc.full:
        print(sc.summary())
        prep = scopes.prepare(lang, sc, wt, env)
    target = target or ('html' if html_only else 'all-quick')
    # build-guide 4.14: raise the process limit; nice keeps the shared box responsive
    cmd = ['bash', '-c', f'ulimit -u 8000 2>/dev/null || ulimit -u $(ulimit -Hu); '
           f'exec nice -n 10 make {target}{scopes.make_args(prep)}']
    log = wt / f'l10n-build-{lang.code}.log'
    print(f'running: D2L_LANG={lang.code} make {target}'
          + (' PDF_PARTS=... SLIDES_FILTER=...' if prep else '') + f'  (in {wt}, log: {log})')
    if dry_run:
        return wt
    with log.open('w') as f:
        p = subprocess.Popen(cmd, cwd=wt, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            f.write(line)
            sys.stdout.write(line)
        rc = p.wait()
    if rc:
        raise config.L10nError(f'make {target} failed (rc={rc}); see {log}')
    if prep:
        scopes.report(scopes.postprocess(lang, wt, prep), prep)
    if xr:
        st = xref.rewrite_book(wt / '_book', xr)
        print(f'xref: {st["refs"]} reference(s) reworded in {st["files"]} page(s), '
              f'{st["search"]} in search.json, {st["left"]} left in Quarto\'s form')
    return wt


def deploy(lang, workdir=None, delete=True, dry_run=False):
    if lang.code == 'en':
        raise config.L10nError('English is deployed from d2l-neu, not from here')
    if not lang.bucket:
        raise config.L10nError(f'{lang.code} has no bucket in languages.yml')
    wt = (workdir or BUILD_ROOT / lang.code).resolve()
    book = wt / '_book'
    if not (book / 'index.html').exists():
        raise config.L10nError(f'{book} has no build; run l10n build {lang.code}')
    STATE.mkdir(exist_ok=True)
    manifest = f'.upload-manifest-{lang.bucket}.txt'
    saved = STATE / manifest
    if saved.exists():
        shutil.copy2(saved, wt / manifest)
    env = build_env(lang, wt)
    env['R2_BUCKET'] = lang.bucket
    env['BOOK_DIR'] = '_book'
    cmd = [str(wt / 'tools' / 'upload_r2.sh')]
    if delete:
        cmd.append('--delete')
    if dry_run:
        cmd.append('--dry-run')
    print(f'running: R2_BUCKET={lang.bucket} {" ".join(cmd)}  (in {wt})')
    rc = subprocess.run(cmd, cwd=wt, env=env).returncode
    if not dry_run and (wt / manifest).exists():
        shutil.copy2(wt / manifest, saved)
    if rc:
        raise config.L10nError(f'upload failed (rc={rc})')
    if not dry_run:
        # the upload registered the language's pages in the published (compact)
        # languages.json; keep the repository's indented copy in step with it
        out = write_menu(config.REPO / 'site' / 'languages.json')
        print(f'{out.relative_to(config.REPO)} refreshed from the published page lists')


# ── language menu ────────────────────────────────────────────────────

LANGUAGES_URL = 'https://d2l-data.smola.org/site/languages.json'


def live_pages() -> dict:
    """{code: pages} from the published languages.json. Each language's
    `pages` list is written by d2l-neu's tools/update_language_pages.py when
    that language's site is uploaded; the menu links to the same page in
    another language only if its list has the page (no 404 rule exists)."""
    try:
        req = urllib.request.Request(LANGUAGES_URL, headers={'User-Agent': 'd2l-l10n',
                                                             'Cache-Control': 'no-cache'})
        with urllib.request.urlopen(req, timeout=30) as r:
            live = json.load(r)
    except (urllib.error.URLError, ValueError, OSError):
        return {}
    return {l['code']: l['pages'] for l in live.get('languages', [])
            if isinstance(l, dict) and l.get('code') and isinstance(l.get('pages'), list)}


def menu_order(name: str, code: str = '') -> tuple:
    """Sort key of a menu entry: English first, then alphabetically by the
    language code, which every entry shows first ("de · Deutsch"), so the
    order reads as alphabetical whatever script the names are in. Entries
    without a code sort by their name, without accents and case."""
    folded = unicodedata.normalize('NFKD', name)
    bare = unicodedata.normalize('NFC', ''.join(c for c in folded if not unicodedata.combining(c)))
    return (code != 'en', code.casefold() if code else bare.casefold(), bare.casefold())


def menu_data(include_unpublished=False) -> dict:
    """languages.json: the language list from languages.yml, keeping each
    language's `pages` from the published file (a language without a list
    links to its home page). Each group (current languages, old editions)
    keeps English first and sorts the rest by language code (`menu_order`)."""
    data = config.load_languages()
    pages = live_pages()
    langs = []
    for lang in data['languages'].values():
        if lang.test:
            continue
        show = lang.menu if lang.menu is not None else (lang.code == 'en' or lang.pinned)
        if show or include_unpublished:
            entry = {'code': lang.code, 'name': lang.name, 'url': lang.url}
            if lang.code in pages:
                entry['pages'] = pages[lang.code]
            langs.append(entry)
    langs.sort(key=lambda e: menu_order(e['name'], e['code']))
    old = [{'name': o['name'], 'url': o['url']}
           for o in sorted(data['old_editions'], key=lambda o: menu_order(o['name'], o.get('code', '')))]
    return {'languages': langs, 'old_editions': old}


def write_menu(out: Path, include_unpublished=False) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(menu_data(include_unpublished), ensure_ascii=False, indent=2) + '\n',
                   encoding='utf-8')
    return out


def upload_menu(path: Path, dry_run=False, env_file=Path.home() / '.config/cloudflare/d2l-data.env'):
    if not env_file.exists():
        raise config.L10nError(f'{env_file} not found')
    env = dict(os.environ)
    for line in env_file.read_text().splitlines():
        m = re.match(r'^([A-Z_][A-Z0-9_]*)=(.*)$', line.strip())
        if m:
            env[m.group(1)] = m.group(2).strip().strip('"\'')
    endpoint = env.get('AWS_ENDPOINT_URL_S3')
    cmd = ['aws', 's3', 'cp', str(path), 's3://d2l-data/site/languages.json',
           '--content-type', 'application/json; charset=utf-8',
           '--cache-control', 'public, max-age=300', '--region', 'auto']
    if endpoint:
        cmd += ['--endpoint-url', endpoint]
    if dry_run:
        cmd.append('--dryrun')
    print('running: ' + ' '.join(c for c in cmd if not c.startswith('https://')))
    if subprocess.run(cmd, env=env).returncode:
        raise config.L10nError('menu upload failed')


# ── UI strings ───────────────────────────────────────────────────────

SETTING_PREFIXES = ('code', 'lang', 'dir', 'site.', 'forum.', 'fonts.', 'pdf.lang', 'quarto.')
TODO = '# TODO translate'
TODO_UPDATE = '# TODO update: English changed'

FONT_DEFAULTS = {
    'ja': {'fonts.html.sans': "'Source Sans 3', 'Noto Sans JP', -apple-system, BlinkMacSystemFont, "
                              "'Hiragino Sans', 'Yu Gothic', sans-serif",
           'fonts.html.google': ['Noto Sans JP:wght@400;500;700'],
           'fonts.pdf.cjk': 'Noto Serif CJK JP', 'fonts.pdf.cjk_sans': 'Noto Sans CJK JP',
           'fonts.pdf.cjk_mono': 'Noto Sans Mono CJK JP',
           # *…* in bold: Japanese fonts have no italic (ja/style.md §9.9);
           # used from the first English tag whose en.yml has the key
           'fonts.emphasis': 'bold'},
    'zh': {'fonts.html.sans': "'Source Sans 3', 'Noto Sans SC', -apple-system, BlinkMacSystemFont, "
                              "'PingFang SC', 'Microsoft YaHei', sans-serif",
           'fonts.html.google': ['Noto Sans SC:wght@400;500;700'],
           'fonts.pdf.cjk': 'Noto Serif CJK SC', 'fonts.pdf.cjk_sans': 'Noto Sans CJK SC',
           'fonts.pdf.cjk_mono': 'Noto Sans Mono CJK SC'},
    'ar': {'fonts.pdf.arabic': 'Noto Naskh Arabic', 'fonts.pdf.arabic_sans': 'Noto Sans Arabic'},
    'ko': {'fonts.html.sans': "'Source Sans 3', 'Noto Sans KR', -apple-system, BlinkMacSystemFont, "
                              "'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif",
           'fonts.html.google': ['Noto Sans KR:wght@400;500;700'],
           'fonts.pdf.cjk': 'Noto Serif CJK KR', 'fonts.pdf.cjk_sans': 'Noto Sans CJK KR',
           'fonts.pdf.cjk_mono': 'Noto Sans Mono CJK KR'},
}


XREF_COMMENT = [
    '# Section and chapter references (d2l-localization tools/l10n/xref.py): Quarto',
    '# writes word + number ("Section 2.1.3"); a language that puts the word after or',
    '# around the number sets templates, {n} the number, a space a no-break space:',
    '#   ja  xref.sec: "{n} 節"    xref.ch: "第 {n} 章"',
    '#   zh  xref.sec: "{n} 节"    xref.ch: "第 {n} 章"',
    '#   ko  xref.sec: "{n}절"     xref.ch: "{n}장"',
    '# Unset: Quarto\'s form. Applied to the HTML book, search, the PDFs and the',
    '# links to English chapters; slides keep their "§9.3".',
]


def is_setting(key: str) -> bool:
    return any(key == s or (s.endswith('.') and key.startswith(s)) for s in SETTING_PREFIXES)


def _flatten(d, prefix=''):
    out = {}
    for k, v in (d or {}).items():
        key = f'{prefix}{k}'
        if isinstance(v, dict):
            out.update(_flatten(v, key + '.'))
        else:
            out[key] = v
    return out


def _entries(text: str) -> list:
    """en.yml as [('comment', lines) | ('key', key, lines)] preserving layout."""
    out = []
    lines = text.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r'^([A-Za-z0-9_.\-]+):(\s|$)', line)
        if not m:
            out.append(('comment', line))
            i += 1
            continue
        j = i + 1
        while j < len(lines) and (lines[j].startswith((' ', '\t')) or
                                  (not lines[j].strip() and j + 1 < len(lines)
                                   and lines[j + 1].startswith((' ', '\t')))):
            j += 1
        out.append(('key', m.group(1), lines[i:j]))
        i = j
    return out


def _render_value(key: str, v) -> list:
    if isinstance(v, str) and '\n' in v:
        body = v
        if body.endswith('\n') and not body.endswith('\n\n'):
            chomp, body = '', body[:-1]
        elif not body.endswith('\n'):
            chomp = '-'
        else:
            chomp = '+'
            body = body[:-1]
        return [f'{key}: |2{chomp}'] + [('  ' + l) if l else '' for l in body.split('\n')]
    return [f'{key}: {json.dumps(v, ensure_ascii=False)}']


def _todo_keys(text: str) -> set:
    return {m.group(1) for m in re.finditer(r'(?m)^([A-Za-z0-9_.\-]+):.*# TODO translate\s*$', text)}


def _update_keys(text: str) -> set:
    return {m.group(1) for m in re.finditer(r'(?m)^([A-Za-z0-9_.\-]+):.*# TODO update\b.*$', text)}


def language_settings(lang) -> dict:
    s = {'code': lang.code, 'lang': lang.locale, 'dir': lang.dir,
         'site.hosts': list(lang.hosts or []),
         'forum.mode': lang.forum or 'english'}
    if lang.forum == 'own' and lang.forum_category:
        s['forum.category'] = lang.forum_category
    return s


def strings(lang, rev: str | None = None, en_file: Path | None = None, pseudo=False) -> tuple:
    """Create or update <lang>/strings.yml. Returns (path, added, removed, todo)."""
    if en_file:
        en_text = en_file.read_text(encoding='utf-8')
    else:
        rev = rev or lang.aligned
        if not rev:
            raise config.L10nError(f'{lang.code} has no pinned revision; pass --rev or --en-file')
        en_text = config.show(rev, 'i18n/en.yml')
        if en_text is None:
            raise config.L10nError(f'i18n/en.yml does not exist at {rev}')
        en_text = patched_en_yml(en_text)
    en = _flatten(yaml.safe_load(en_text))
    path = lang.root / 'strings.yml'
    old_text = path.read_text(encoding='utf-8') if path.exists() else ''
    old = _flatten(yaml.safe_load(old_text)) if old_text else {}
    todo_old = _todo_keys(old_text)
    snap_path = lang.root / 'strings.en.json'      # the English each translation was made from
    snap = json.loads(snap_path.read_text(encoding='utf-8')) if snap_path.exists() else {}
    changed = set(k for k in en if k in old and k in snap and snap[k] != en[k]
                  and not is_setting(k)) | (_update_keys(old_text) & set(en))
    settings = language_settings(lang)
    fonts = FONT_DEFAULTS.get(lang.code, {})
    extra = scopes.STRINGS                     # localization-side keys (scope.py)
    changed |= set(k for k in extra if k in old and k in snap and snap[k] != extra[k]) | \
        (_update_keys(old_text) & set(extra))
    added = [k for k in en if k not in old] + [k for k in extra if k not in old]
    removed = [k for k in old if k not in en and k not in extra
               and not k.startswith(('quarto.', 'xref.'))]
    out = [f'# UI strings and settings for {lang.name} ({lang.code}): the D2L_LOCALE_FILE of '
           f'`l10n build {lang.code}`.',
           f'# Generated from d2l-neu i18n/en.yml by `l10n strings {lang.code}`; edit the values. '
           f'Keys marked "{TODO}" still hold the English text.', '']
    todo = []
    for ent in _entries(en_text):
        if ent[0] == 'comment':
            out.append(ent[1])
            continue
        _, key, _lines = ent
        ev = en[key] if key in en else None
        if is_setting(key):
            v = settings[key] if key in settings else old.get(key, fonts.get(key, ev))
            out += _render_value(key, v)
            continue
        if key in old and key not in todo_old:
            v = old[key]
            mark = False
        elif pseudo and isinstance(ev, str):
            v = f'{PL}{ev}{PR}'
            mark = False
        else:
            v = ev
            mark = isinstance(ev, str)
        lines = _render_value(key, v)
        if mark:
            lines[0] += '  ' + TODO
            todo.append(key)
        elif key in changed:
            lines[0] += '  ' + TODO_UPDATE
            todo.append(key)
        out += lines
    while out and not out[-1].strip():
        out.pop()
    out += ['', '# Strings of the localization side (d2l-localization tools/l10n/scope.py), '
            'not in i18n/en.yml:', '# the placeholder pages of chapters outside the '
            'translation scope and the "(English)" marker.']
    for key, ev in extra.items():
        if key in old and key not in todo_old:
            v, mark = old[key], False
        elif pseudo:
            v, mark = f'{PL}{ev}{PR}', False
        else:
            v, mark = ev, True
        lines = _render_value(key, v)
        if mark:
            lines[0] += '  ' + TODO
            todo.append(key)
        elif key in changed:
            lines[0] += '  ' + TODO_UPDATE
            todo.append(key)
        out += lines
    quarto_extra = {k: v for k, v in old.items() if k.startswith('quarto.') and k not in en}
    if quarto_extra:
        out += ['', '# Quarto language overrides (keys of Quarto share/language/_language.yml)']
        for k, v in quarto_extra.items():
            out += _render_value(k, v)
    out += [''] + XREF_COMMENT
    for k in ('xref.sec', 'xref.ch'):
        if k in old:
            out += _render_value(k, old[k])
    text = '\n'.join(out).rstrip('\n') + '\n'
    data = _flatten(yaml.safe_load(text))
    for k in en:
        if k not in data:
            raise config.L10nError(f'strings: generated file lost key {k}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    snap = {k: v for k, v in en.items() if not is_setting(k)}
    snap.update(extra)
    snap_path.write_text(json.dumps(snap, ensure_ascii=False, indent=1, sort_keys=True) + '\n',
                         encoding='utf-8')
    return path, added if old_text else [], removed, todo
