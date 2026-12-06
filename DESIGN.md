# d2l-localization: design

This repository holds the translations of *Dive into Deep Learning* (the
English source is `smolix/d2l-neu`). It contains text only. A translated book is
an English release with its prose replaced: code, outputs, figures and data come
unchanged from a tagged English release, so no language ever re-executes code.

Decisions recorded on 2026-11-26 (Alex) are marked **[ruled]**.

## 1. English releases

- A language builds against a tag of `d2l-neu` named `en-YYYY.MM.DD`
  **[ruled]**. Tags are cut when English is worth releasing, not daily.
- `make release TAG=en-YYYY.MM.DD` (to be added to d2l-neu) refuses to tag
  unless the tree is clean: no stale notebook outputs (`make audit-outputs`),
  every output captured in `outputs/`, every LFS image present, and the
  no-execution render (`make all-quick`) green.
- A tag is therefore a complete, buildable snapshot: sources, the `outputs/`
  store, images and the `DATA_HUB` pins. Each language pins its own tag in
  `languages.yml` and may lag English.

## 2. Repository layout

```
d2l-localization/
  DESIGN.md            # this file
  TRANSLATING.md       # instructions for any translation agent or person
  languages.yml        # per language: code, locale, names, bucket, hosts, pinned tag,
                       #   fonts, direction, forum rule, old edition; the translation
                       #   scope (section 13)
  glossary/            # concepts.jsonl + terms/<locale>.jsonl (from d2l-neu docs/multilingual)
  tools/l10n/          # the CLI (bin/l10n, or python -m l10n from tools/): status, pin, emit,
                       #   apply, check, bump, pseudo, build, deploy, menu, strings, roundtrip
  bin/l10n             # wrapper: bin/l10n <command> ...
  templates/style.md   # starting point for a language's style guide
  site/languages.json  # the language menu, written by `l10n menu`
  <lang>/
    book/              # translated blocks, one file per English path (chapter_*/..., section 3)
    strings.yml        # UI strings and language settings: the build's D2L_LOCALE_FILE
    style.md           # this language's style guide (register, punctuation, spacing)
    decisions.md       # running log of translation choices, read by every later unit
    notes/             # NOTES returned with each unit, one file per unit
    units.jsonl        # one record per applied unit: time, unit, revision, agent, model, edits
    agents.md          # bake-off results and the chosen agent (section 6)
  work/<lang>/         # work files written by `l10n emit` (gitignored)
  _build/<lang>/       # the build worktree of d2l-neu (gitignored)
```

Language codes are ISO 639-1 (`ja`, not `jp`); the bucket is `d2l-<code>` and
the host `<code>.d2l.ai`. English is also served at `d2l.ai`.

## 3. What a translated file looks like

A block is a heading, paragraph, list item (an exercise with its sub-items and
indented equations is one block), table row, figure or table caption, kicker,
the text of a slide, a slide or callout title, or a text-bearing line of the
landing page's raw HTML. `l10n` segments every English page into blocks; the
blocks partition the file, so concatenating them gives the file back byte for
byte (`l10n roundtrip` checks this over the whole book). Everything else is
structure: code fences, display math that stands alone, HTML comments
(including build directives such as `<!-- execution: locked; ... -->`), Quarto
div fences, `:begin_tab:`/`:end_tab:` lines, `:label:`/`:eqlabel:`/`:width:`
lines, slide placeholders (`@cell-id`, `@fig:name`), table separator rows, the
cover kicker `[Dive into Deep Learning · §N.M]{.kicker}` (rewritten by
`gen_slides.py`), and generated regions (`<!-- @x-begin -->` … `<!-- @x-end -->`).

**The translated file holds only translated blocks**, in English order, each
under an anchor with the hash of the English block it translates:

```
<!--en:3f2a91c0-->
## 損失関数

<!--en:8c11d0e4-->
損失は*確率的勾配降下法*（:numref:`sec_sgd`）で最小化します。

<!--en:a90f13c2 was=1b77a2f9 from=en-2026.11.01-->
A stale translation: it translates English block 1b77a2f9 of en-2026.11.01.
```

- The hash is the first 8 hex digits of SHA-256 over the English block after
  whitespace normalisation; a text that repeats in a file gets `-2`, `-3`, ...
  Together with the aligned revision it identifies the exact English text, so
  the English/translation pairs need no separate database.
- `l10n build` reconstructs each page from the English file at the aligned
  revision: translated blocks replace their English text, untranslated and
  stale blocks stay English, and all structure is copied. **Code, display
  math, comments and structure are never stored or edited in this
  repository**, so there is nothing to keep in sync and no cell IDs to
  reference. Code comments stay English **[ruled]**.
- The English gloss of a term is the bare English in parentheses,
  *relleno* (padding), with no language label ("en inglés,", "engl.") in any
  language **[ruled 2026-12-01]** (TRANSLATING.md section 7). es and de were
  converted in their `book/` files (es deployed with it on 2026-12-01; de
  shows it from its next build).
- `was=`/`from=` (and `src=` when the English file was renamed) mark a stale
  translation left by `l10n bump`; an update unit refreshes it.
- Math, labels (`:label:`), references (`:numref:`, `:ref:`, `:cite:`,
  `§{sec_x}`), inline code, image paths, URLs and HTML/Quarto attributes inside
  a block are byte-identical to English. `l10n check` enforces this.
- Figures stay English **[ruled]**. Their captions are in the `.md` files and
  are translated.
- `l10n status <lang>` reports per file the translated, stale and missing
  blocks and the share of English words covered.

## 4. Updating to a new English tag

`l10n bump <lang> --to en-YYYY.MM.DD` aligns each language file with the new
English file:

| English block at the new tag | Action |
|---|---|
| Hash matches an anchor | unchanged: keep the translation |
| Changed: no hash match, but aligned with an old block by position between unchanged neighbours, headings, labels and cell IDs | update packet: old English, new English, old translation; edit only what the English diff changed |
| New: no counterpart | new packet, with neighbouring translated blocks and glossary terms as context |
| Deleted | dropped |
| Code | nothing to do (inserted from the tag) |

Blocks are aligned with `difflib` over the block sequence, keyed by text hash
for prose, cell ID for code and label for `:label:` lines; inside a changed
region, old and new prose blocks are paired by word-level similarity (≥ 0.3,
same kind). Renamed or moved files are followed by git rename detection, then
by their `:label:`s. The result is a small diff per language, as surgical as
the English change, reviewed as one PR. `bump` writes the target to
`pinned_next` in `languages.yml` (all tools then work against it) and emits
the update work files; the pin moves only when `l10n check <lang> --promote`
finds every block translated and clean.

## 5. Work units: whole sections, not isolated blocks

Blocks are the unit of **alignment** (anchors, checks, updates), not the unit of
**translation**. A translator that sees one paragraph at a time cannot write a
cohesive narrative: it cannot see where the argument is going, which term it
chose three paragraphs ago, or that "this" refers to a figure above. So the
translator always works on a whole section and sees more around it.

- **Unit.** One `##` section of a page (or the whole page when it is short),
  typically 1,000-5,000 words, including the section's slides and exercises.
- **Work file.** `l10n emit <lang>` writes one Markdown work file per unit
  (format in `TRANSLATING.md`). It holds, in order:
  1. a brief: the language's `style.md`, the language's running decisions log
     (below), and the glossary entries for every concept in the unit;
  2. context to read, not translate: the chapter outline (English and, where
     it exists, translated headings), the whole English page, and the
     translation of the preceding section;
  3. the unit itself: anchored English blocks, each followed by an empty slot
     (new) or the current translation (update).
- **Answer.** The translator returns the unit as Markdown with the same anchors,
  one translated block per anchor. Markdown in, Markdown out: no JSON escaping
  of long text, and it works for chat models, CLI agents editing files, and
  people alike.
- **Decisions log** (`<lang>/decisions.md`). After each unit the translator
  appends the choices a later unit must follow: a term chosen without glossary
  support, how a recurring phrase is rendered, a convention for a construct.
  Every later work file includes it, so choices stay consistent across
  chapters and across agents. The log is kept compact **[ruled 2026-11-27]**:
  - It is a **lexicon**, one line per English term and sense,
    `- english / variant (sense) → term — note`, sorted, between
    `<!-- l10n:lexicon -->` and `<!-- l10n:lexicon-end -->`. A work file
    carries only the lexicon lines whose English occurs in the unit (matched
    like glossary terms, outside code and math) plus everything outside the
    markers. Rules that are not single terms (how a kind of construct is
    rendered) belong in `style.md`'s section "Conventions from the translated
    chapters", not in the log.
  - `l10n pin` starts a new language with an empty lexicon. `apply` appends
    unit sections after it; **each chapter's editorial pass folds them in**
    before the next chapter starts: it writes the chapter's final term lines
    to a file and runs `l10n fold <lang> <lines>` (merges, re-sorts,
    `→ (delete)` removes a term, drops the unit sections), and moves new
    convention rules into `style.md`. The backlog never outgrows one chapter.
  - `l10n apply` and `l10n status` print a NOTE when more than 60 KB of the log
    lies outside the lexicon. A log without markers (one kept the old way) is
    compacted once with the workflow `.claude/workflows/compact-decisions.js`
    (args `{lang, date}`): `l10n compact <lang> split` cuts it into chunks,
    Sonnet agents extract term entries and convention rules per chunk,
    `l10n compact <lang> merge` lists conflicting renderings, Opus agents
    settle them and write the style section, and `l10n compact <lang>
    assemble` writes the lexicon and appends the section to `style.md`.
    Compacted so far: ar (741 KB → 5,662 lines; pruned 2026-11-29 from 7,882
    to 2,301 lines), de, ja (2026-11-27).
- **Editorial pass.** After all units of a chapter are translated, an editor
  (normally a different agent from the translator) reads the whole translated
  chapter against the English for flow, transitions between sections, and
  consistent terms and register. It may edit any block, keeping the anchors.
  It ends by folding the chapter's decisions into the lexicon (`l10n fold`)
  and its new convention rules into `style.md` (above), so that the next
  chapter's work files carry no backlog. The reusable workflow
  `.claude/workflows/translate-chapter.js` (args `{lang, chapter, pages,
  date, translator, reviewer, editor}`) runs a chapter end to end: one
  translator per page (units in order), an independent per-page review, and
  the editorial pass with the fold.
- **Updates.** An update work file contains the whole section: unchanged blocks
  locked with their translation, changed blocks with old English, new English
  and old translation, new blocks empty. The translator edits only the open
  blocks but reads everything. If an English change requires a locked
  neighbour to change (a connective, a now-ambiguous "this"), it may edit that
  block and must say so; `l10n check` lists such edits for review.

Slides go to the unit whose section holds the code cells they show (the
`@cell-id` placeholders); a slide without cells follows the previous one.
Sections are merged until a unit has about 1,000 words (at most 5,000); a page
of at most 2,000 words is one unit.

`l10n apply <lang> <answers> --agent <who>` checks each answer (section 10) and
merges it; a unit with errors is rejected as a whole. Each unit records the
agent and model that produced it in `<lang>/units.jsonl`, so quality can be
compared across agents and languages.

## 6. Agents per language

Claude agents within the subscription are the default for now **[ruled]**, but
no language is tied to one agent: some languages may need Fable, some are fine
with Opus, others may do better with Gemini or Codex **[ruled]**.

- `TRANSLATING.md` is self-contained and written for any capable agent.
- Before a language's full run, a bake-off: the same sample units (three or
  four sections chosen to cover narrative prose, a derivation, slides and
  exercises, plus two update units) go to each candidate agent. Automated checks score preservation and
  terminology; Alex (or a native reviewer) judges accuracy and fluency blind.
  Results go to `<lang>/agents.md`, which also records the chosen agent.

## 7. Building and deploying one language

`l10n build <lang> [--html-only]`:

1. Check out d2l-neu at the pinned tag into `_build/<lang>` (a git worktree),
   with `.venv-*`, `.env` and `data` symlinked to the main checkout's.
2. Overwrite each translated chapter `.md` with the page reconstructed from
   the English file and `<lang>/book/` (section 3).
3. Set `D2L_LANG=<code>` and `D2L_LOCALE_FILE=<lang>/strings.yml` (created and
   updated from the tag's `i18n/en.yml` by `l10n strings <lang>`), which carry
   the language settings from `languages.yml`:
   Quarto `lang:` (localises Quarto's own UI and search), fonts (Noto Sans/Serif
   CJK, Devanagari, Arabic), `dir: rtl` for Arabic, the PDF preamble per script.
4. Run d2l-neu's no-execution pipeline (`make all-quick`; `make html` with
   `--html-only`): HTML, PDFs, slides, notebook zips. The
   outputs come from the English store (numbers and plots do not depend on the
   language); freshness stays clean because code cells are identical.
5. With a translation scope (section 13), step 2 also writes the placeholder
   pages and the English links, and `_book/` is post-processed after make.
6. The tag's `tools/gen_pdf.py` gives the PDF book no `output-file`, so Quarto
   names the `.tex` after the translated title and `build_one_pdf.sh` (which
   looks for `Dive-into-Deep-Learning.tex`) fails; the build adds
   `output-file: Dive-into-Deep-Learning` to the worktree's copy (until
   d2l-neu sets it itself).
7. **Reference wording.** Quarto writes a section or chapter reference as
   word + number ("Section 2.1.3"; in Japanese its language file gives
   "セクション 2.1.3", "チャプター 3") and has no suffix form, so
   `quarto.crossref-sec-prefix: 節` would print "節 2.1.3". A language whose
   references put the word after or around the number sets two
   localization-side keys in `<lang>/strings.yml` (`{n}` is the number; a
   space becomes a no-break space):

   | language | `xref.sec` | `xref.ch` | prints |
   |---|---|---|---|
   | ja (set) | `"{n} 節"` | `"第 {n} 章"` | 2.1.3 節, 第 3 章 |
   | zh (to set) | `"{n} 节"` | `"第 {n} 章"` | 2.1.3 节, 第 3 章 |
   | ko (to set) | `"{n}절"` | `"{n}장"` | 2.1.3절, 3장 |

   Unset (the default), references keep Quarto's form. Quarto's prefixes are
   left as they are: the tag's `fix_crossref_numbers.py` finds references by
   them (it renumbers them and turns "Chapter 8.1" into "Section 8.1" for
   section pages). `tools/l10n/xref.py` then rewrites the finished output:
   the `quarto-xref` link texts of every HTML page and the same phrases in
   `search.json` after make; the PDF `.tex` (gen_pdf.py's
   `<pdf.section>~\ref{sec-x}` and `<pdf.chapter>~\ref{sec-chap-x}`) after
   `fix_latex.py` and before xelatex, through a line the build adds to the
   worktree's `tools/build_one_pdf.sh` that runs `.l10n/xref.py` with the
   settings `.l10n/xref.json` (the part PDFs are cut from that `.tex`); and
   the links to English pages of out-of-scope chapters (section 13). The
   build passes the tag's tools the locale file without the `xref.*` keys.
   Figure, table and equation references (図, 表, 式) are untouched: their
   prefix form is correct. Slides keep the `§9.3` that `gen_slides.py` writes
   for `§{sec_x}` in every language. With `xref.ch` set, the same pass
   inserts before the `.tex`'s `\begin{document}` two etoolbox `\patchcmd`s
   of book.cls, so chapter openings and running heads take the template too
   ("第 1 章", "第 1 章 準備" instead of "チャプター 1").
8. **Right-to-left PDFs (Arabic script).** The tag's PDFs are XeLaTeX with
   fontspec, which cannot switch between an Arabic and a Latin font inside a
   paragraph; its `dir: rtl` does nothing useful there. A language written in
   Arabic script sets two keys in `<lang>/strings.yml` (system fonts, found
   with `fc-list`; Ubuntu `fonts-noto-core`):

   ```yaml
   fonts.pdf.arabic: "Noto Naskh Arabic"       # body text
   fonts.pdf.arabic_sans: "Noto Sans Arabic"   # headings, Beamer decks, code comments
   ```

   and its PDFs, part PDFs and Beamer decks build with LuaLaTeX and babel
   (`bidi=basic`, the language as main with English for Latin runs, the
   book's Latin fonts for English and math, luaotfload fallbacks for symbols,
   Greek and CJK). `tools/l10n/rtl.py` holds the settings check (`dir: rtl`,
   a babel name for the code: ar, fa, ur; no `fonts.pdf.cjk`) and the
   preambles. For a tag without these keys in its `i18n/en.yml`
   (en-2026.11.27), `l10n build` (`setup_rtl`) writes `.l10n/rtl.json` (with
   the font files `fc-list` resolves; a font that is not installed stops the
   build), copies `rtl.py` to `.l10n/`, and adds hook lines marked
   `# l10n build: RTL` to the worktree's `gen_pdf.py` (the PDF `_quarto.yml`:
   `pdf-engine: lualatex`, no font, `lang` or `dir` lines, the generated
   `static/d2l-rtl-preamble.tex` and `static/d2l-preamble-luatex.tex`
   headers, and Quarto's `language:` block from the `quarto.*` keys),
   `build_one_pdf.sh` and `build_part_pdfs.py` (the engine),
   `slides_to_beamer.py` (preamble and engine) and `slides_to_pptx.py`
   (`rtl="1"` paragraphs). Without `.l10n/rtl.json` the hooks do nothing, so
   other languages build as before; the locale file passed to such a tag
   leaves the two keys out. A tag that has the keys (d2l-neu PR #356)
   builds right-to-left PDFs itself, and the build adds no hooks. The build
   needs `lualatex` (`texlive-luatex`). Equation numbers sit on the left
   (amsmath's `leqno` switch, `\tag`s too). The Beamer decks scale the Arabic
   sans so that its alef is as tall as Source Sans 3's capitals
   (`match_scale`, measured with Pillow: 0.92 for Noto Sans Arabic); unscaled
   it stood about 8% taller than the Latin text, and decks fitted one size
   step smaller than English (mean frame 8.9 pt against 9.7 pt; 9.65 pt
   scaled). `rtl_pptx` also names the locale's sans as the PowerPoint
   theme's complex-script font, and keeps code left to right (d2l-neu PR
   #361 has the same pass in `tools/rtl.py`): code blocks (Consolas runs only, no
   bullet) keep their direction even with an Arabic letter in them; inline
   code in a right-to-left paragraph is wrapped in U+202A LEFT-TO-RIGHT
   EMBEDDING ... U+202C POP DIRECTIONAL FORMATTING (the classic embedding,
   which PowerPoint and LibreOffice both honour) and gets Consolas as its
   complex-script font, since digits and punctuation next to Arabic count
   as complex script. Before, the bidi algorithm set the numbers of
   `(256, 1, 28, 28)` in reverse order, moved the `)` of `data.describe()` to the far end and
   set those digits in the Arabic sans. A list item with no right-to-left
   letter (inline code or math only) in a body with Arabic text turns too,
   or its number stood outside the right-to-left list; in an `mc:Fallback`
   (math as plain text, the copy LibreOffice renders) such a paragraph turns
   only where its `mc:Choice` counterpart did, so display equations stay.
   The pass runs after the PowerPoint fit, so the control characters are
   never measured. The Beamer decks and the book need nothing of the kind:
   the preamble's `\texttt` (`\foreignlanguage{english}`) already sets
   inline code left to right (checked from the glyph positions of the
   pytorch and jax decks of 2026-11-29; in Inconsolata a comma sits mid-cell, so
   "256, 1" can look like "256 ,1" at a glance). The table-of-contents heading is
   `quarto.toc-title-document` in `ar/strings.yml`.
   The Beamer decks differ from the book in three more settings
   (`beamer_preamble`), because the book's settings stopped about one deck in
   five under LuaTeX 1.17 and babel 24.1 (TeX Live 2023) with node-list
   errors in list items and table cells that hold inline math ("Infinite
   glue shrinkage", "invalid list tail", "trying to delete an attribute
   reference"): Latin runs in the Arabic text switch the language only
   (`onchar=ids`) and take their glyphs from the Arabic fonts' fallback
   chains (Source Sans 3, its bold for the bold shape; at the Arabic font's
   scale), the Arabic fonts are shaped in luaotfload's node mode, not
   HarfBuzz, and `\rmfamily` uses the Arabic sans (a `\textrm{GPU}` in math
   would otherwise leave Noto Naskh with no glyphs of its own, which LuaTeX
   refuses). `\texttt` in math keeps its plain meaning, in the book too.
9. **Quarto's words and the chapter word in the PDFs.** The HTML book shows
   Quarto's words in the language (its language file for `lang`, and the
   `quarto.*` keys). The tag's gen_pdf.py gives the PDF neither (its `lang`
   is `pdf.lang`, unset for Japanese, and it writes a `language:` block only
   for an Arabic-script locale), so the PDFs printed "Figure 1.5:",
   "Figure~\ref", "Table~\ref", "Equation~\ref" and "Table of contents", and
   "CHAPTER 1" in the running heads (book.cls's `\chaptername`, which babel
   sets only for a `pdf.lang` it has a module for: none for ja, and this host
   lacks the German one). `l10n build` (`setup_labels`) writes
   `.l10n/labels.json` (Quarto's language file for the language where it
   differs from Quarto's English, then the `quarto.*` keys; and `pdf.chapter`),
   copies `tools/l10n/labels.py` to `.l10n/`, and adds hook lines marked
   `# l10n build: labels` to the worktree's gen_pdf.py: the PDF `_quarto.yml`
   gets the full `language:` block (replacing the RTL hook's smaller one) and,
   except under babel, the header `static/d2l-l10n-labels.tex` with
   `\renewcommand*\chaptername{<pdf.chapter>}`. Internal names (labels,
   anchors, file names) stay English. A tag whose gen_pdf.py does this itself
   (d2l-neu `i18n.quarto_words`) gets no hooks. The tag's `build_date.py`
   wrote `{\small<version>}`, one undefined control sequence under LuaLaTeX
   when the version line starts with an Arabic letter; `fix_tag_tools` adds
   the space. Quarto has no language file for some codes (Ukrainian is `ua`
   in Quarto; none for Arabic): such a language sets the `quarto.crossref-*`,
   `section-title-references` and `toc-title-document` keys itself.
10. **Right-to-left page chrome and the references page.** Quarto writes
   `dir="rtl"` and mirrors the layout, but not its directional icons: on
   ar.d2l.ai the previous/next page links read "previous ←" and "next →",
   against the reading direction (`ar/style.md` §3.2: arrows point in the
   reading direction), a collapsed sidebar section's chevron pointed right,
   and Bootstrap floated the breadcrumb divider to the far end of the item it
   precedes. `rtl.RTL_HTML_CSS` mirrors the two arrows, turns the collapsed
   chevron to the left and sets the divider "<" before its item;
   `rtl.RTL_DECK_CSS` fills the reveal.js decks' progress bar from the right
   (the decks have no arrow controls; reveal's own `rtl` mode would set the
   slides in `sans-serif`). At desktop widths the theme pins the logo box at
   the left edge over the sidebar column, while Quarto moves the sidebar and
   menu to the right; `rtl.RTL_LOGO_CSS` (part of `RTL_HTML_CSS`) moves the
   logo box to the right edge above the sidebar, ends the navbar at its left
   edge and puts search at the far end. `rtl.RTL_CODE_CSS` (and the deck CSS)
   keep code blocks, cell outputs and inline code left to right: they had
   inherited `dir=rtl`, which right-aligned every line and moved trailing
   punctuation to the other end. Every selector starts with `[dir=rtl]`. For a
   `dir: rtl` language and a tag without them, `l10n build`
   (`setup_rtl_html`) adds hook lines marked `# l10n build: RTL HTML` to the
   tag's `i18n._head_extras` (the head include of every page) and
   `gen_slides._localized_deck_css`; d2l-neu PR #357 has the same CSS
   (`i18n.RTL_HTML_CSS`) and PR #359 the logo rule; a tag with both gets no
   hooks. The HTML
   references page (`references.qmd`, tracked, titled "References") gave
   every language an English sidebar entry and page title; for a tag whose
   `i18n.py` lacks `references_page` (PR #357 writes the title from
   `pdf.references` itself), `setup_references` writes the language's
   `pdf.references` into the worktree's copy. Both change the HTML only (and
   the deck HTML for the progress bar); the PDFs already took
   `pdf.references`.
11. **PowerPoint fit for CJK and Arabic script.** The tag's pptx_fit.py
   measures all text with Carlito, which has no CJK or Arabic glyphs and
   measures them by its `.notdef` box, half the width of a CJK character, so
   Japanese slides ran off the page (6 of 116 slides in a 6-deck sample;
   0 after). `fix_tag_tools` applies `tools/l10n/tag-patches/pptx-scripts.patch`
   (the d2l-neu change of the same file) when the tag's pptx_fit.py lacks
   `LINE_WIDE`: text in those scripts is measured with the locale's fonts
   (`fonts.pdf.cjk_sans`; for Arabic, which the tag's catalog lacks, Noto
   Sans Arabic), CJK lines break between characters, such paragraphs get an
   exact line pitch (1.45 and 1.6 times the size), and the theme names the
   CJK font. English decks are unchanged byte for byte. Like
   `fonts-emphasis.patch` (d2l-neu #353), the patch is for tags that predate
   the change.
12. **Wrapped multi-word headings in the `.tex`.** pandoc wraps a long
   heading over lines (`\chapter*{Список` / `літератури}`), so the tag's
   literal matches on a localized heading of two or more words fail:
   `build_part_pdfs.py` could not find the References chapter (the uk part
   PDFs stopped with `'NoneType' object has no attribute 'group'` in
   `bibliography()`), and `fix_latex.py`'s references role and its search
   for the first chapter (where arabic page numbers start) could miss.
   `fix_tag_tools` applies `tools/l10n/tag-patches/heading-wrap.patch` (the
   d2l-neu change, PR #357: `fix_latex.heading_re` joins the words with
   `\s+`) when the tag's fix_latex.py lacks `heading_re`. After it,
   `part-toc-title.patch` (PR #357, `build_part_pdfs.toc_title`): the tag's
   part PDFs printed a hard-coded "Table of contents" in every language
   (the de and ar part PDFs of 2026-11-29 have it); they now take the
   heading the full book's `.tex` sets before its `\tableofcontents`.
13. **Locale LaTeX: Greek capitals, Devanagari.** `fix_tag_tools` adds one
   line (`# l10n build: locale LaTeX`) to the tag's
   `i18n.latex_locale_preamble()`, so the PDF book, the part PDFs and the
   Beamer decks get `build.LOCALE_LATEX[code]`:
   - el: `\MakeUppercase` with the kernel's `el` case rules. Babel's Greek
     leaves `\BCPdata{casing}` at `und`, and the running heads, the contents
     title and the deck kickers kept their accents in capitals
     ("ΠΕΡΙΕΧΟΜΈΝΩΝ"; Greek writes "ΠΕΡΙΕΧΟΜΕΝΩΝ").
   - hi: the book's fonts have no Devanagari. The tag's `d2l-preamble.tex`
     already sets each Devanagari run in its own font (the `\bookdevaclass`
     inter-character class) but with a regular-only subset of Noto Sans
     Devanagari; the Hindi preamble points the switch at the full Noto Serif
     Devanagari (serif text) and Noto Sans Devanagari (headings, sans, code),
     bold included, and allocates the class for the Beamer decks, which have
     none. Both scaled 1.1 (at the Latin size the headline sits barely above
     Source Serif's x-height), with 10% more leading (the marks above and
     below otherwise push lines apart unevenly). `l10n build` stops when the
     fonts are not installed (`LOCALE_FONTS`, fc-list; `fonts-noto-core`).
     Running heads upright: book.cls slants them, and only the Latin chapter
     number leaned.
14. **The locale's HTML font.** The tag's `<style>` sets `fonts.html.sans` on
   `body`, before `_d2l-style.css`, whose `body` rule (the English stack) has
   the same specificity and came later: ja, zh, ko and hi pages showed their
   script in the reader's system font, never the Noto font they load.
   `fix_tag_tools` makes the selector `html body`.
15. **Devanagari in PowerPoint.** PowerPoint sets Devanagari in the theme's
   complex-script (`cs`) font, which the tag fills for Arabic only. For hi,
   `fix_tag_tools` makes `pptx_fit._restyle_theme` name Mangal (Office's
   default Devanagari font, as in its own themes' `script="Deva"` entry); the
   fit still measures with the installed Noto.
16. **Greek text in the PDFs.** xdvipdfmx writes each glyph's text as the
   highest code point the font maps to it; Source Serif 4 and Source Sans 3
   share glyphs between Δ, Ω, φ and the symbols ∆ (U+2206), Ω (U+2126), ϕ, so
   copied or searched Greek read the symbols. For el, `fix_font_cmaps` drops
   those aliases from the worktree's text fonts before the build
   (`FONT_CMAP_DROP`; fontTools, a uv dependency). `\XeTeXgenerateactualtext`
   fixes it too but quadruples the text streams.

`l10n deploy <lang>` uploads to bucket `d2l-<lang>` with the worktree's
`tools/upload_r2.sh --delete` (keys in `~/.config/cloudflare/d2l-buckets.env`;
the upload manifest is kept in `_state/` between builds). The only shared resource is the `d2l-data` bucket, used
through the `DATA_HUB` URLs and for the language menu.

## 8. Language menu and old editions

- The menu is loaded at runtime from `languages.json` in the `d2l-data` bucket
  **[ruled]**, generated from `languages.yml` by `l10n menu` (`--upload` puts it
  at `site/languages.json`): English, every language with a pinned tag or
  `menu: true` (a host that still serves an earlier edition: zh, ja, ko, pt,
  tr, vi), then the old editions. Each build carries a static copy
  as fallback. Adding a language does not require rebuilding the others.
- Order: current languages, a divider, then old editions ("English (old)" at
  en-v2.d2l.ai, "中文 (第一版)" at zh-v1.d2l.ai, "中文 (第二版)" at
  zh-v2.d2l.ai, later others). In each group
  English comes first and the rest are sorted alphabetically by the language
  code every entry shows first ("ar · العربية", "de · Deutsch", …, "zh · 中文")
  **[ruled 2026-11-29; replaces the 2026-11-27 sort by name, which read as
  random across scripts]** (`menu_order` in `tools/l10n/build.py`). The
  order in `languages.yml` does not matter.
- Each language in `languages.json` carries `pages`, the list of HTML pages
  its site serves. Every real upload to a language bucket rewrites that
  language's list from the uploaded build (d2l-neu
  `tools/update_language_pages.py`, called by `upload_r2.sh` for `d2l-<code>`
  buckets, so `l10n deploy` and English deploys both update it); `l10n menu`
  keeps the published lists, and after each upload `l10n deploy` rewrites the
  repository's `site/languages.json` (indented, the published copy is compact)
  so it matches what is live; commit it with the deploy. A menu entry links to the same page in the other
  language when its list has the page, otherwise to that language's home
  page **[ruled]**. Nothing relies on a 404 page: the zone's Free plan has no
  error rule.

## 9. Discussions

- Every language links to the English forum topics (category 5, English
  Version) **[ruled]**.
- Exception: Chinese **[ruled 2026-12-02]**. Chinese pages link to the Chinese
  thread (Chinese Version category 16 and its framework subcategories) where
  one exists and to the English thread everywhere else. No new topics are
  created. The mapping is `zh/forum.json` (English topic ID -> Chinese topic ID,
  with the old path, framework tab, match method and verified title per entry),
  harvested from the old d2l-en and d2l-zh books by joining (path, framework
  tab), then by file name for moved pages, and kept only for IDs that occur in
  d2l-neu. Every entry was checked against the forum (category, and the first
  post names the same page). Entries that fail go to `zh/forum-review.md`.
- Mechanism (`tools/l10n/forum.py`, called from `build`): for a language with
  `forum: own`, every `d2l.discourse.group/t/<id>` or `discuss.d2l.ai/t/<id>`
  link in the worktree's book pages is rewritten to `<lang>/forum.json`'s
  entry; unmapped links stay English. The build logs the swapped and kept
  counts. Another `own` language needs only its own table.
- Rulings 2026-12-02: a reused English ID maps to the Chinese thread of the
  page it belonged to in the old books (same as English does), and the old
  Chinese thread is linked even where the page was rewritten. A title-matching
  pass (`how: "title"`) covers pages new since d2l-en whose title exists in
  d2l-zh; doubtful ones stay in `zh/forum-review.md`.

## 10. Checks

`l10n apply` checks every answer and `l10n check <lang>` every translated file.
Errors (an answer with an error is rejected):

- a missing or unknown marker in an answer; an anchor whose hash is not in the
  English file at the aligned revision; with `--complete` (and `--promote`),
  any block still missing or stale in a file inside the translation scope
  (section 13);
- protected tokens (section 3) of a class whose multiset differs from English;
  a heading level, list marker, `![`, `|` or kicker bracket that changed; a
  table row with another cell count; a slide/callout fence changed outside its
  `title` attribute;
- unbalanced `*`/`**` emphasis or brackets (where the English is balanced);
- a reference role or inline math set directly against a CJK letter
  (``:numref:`x`で``: pandoc does not recognise the role; full-width
  punctuation such as （） is fine);
- a role directly followed by a letter, digit or underscore
  (``:numref:`sec_x`WikiText-2``: pandoc reads the character as part of the
  label, an undefined reference that fails the part PDFs);
- bidi control characters, a closing `$` followed by a digit.

Warnings: protected tokens in a different order (Japanese is verb-final; a NOTE
that names the block acknowledges it), numbers of the English missing from the
translation (digits only, so `2×` → 2 倍 and `40–55` → 40〜55 pass), list items
re-wrapped into a different marker count, an edited locked block without a
NOTE, and glossary violations: a `verified_*` or `invariant` term absent where
its English concept appears. `l10n check` also lists every locked block edited
at the current revision, for review. A language can change the switches in
`languages.yml` (`check: {cjk_adjacent: letters|all|off, order:
warning|error|off, numbers: warning|off, thousands: keep|space}`; `space`
accepts 10 000 for the English 10,000, as German writes it).

`typography: {nbsp: true}` in `languages.yml` (German) makes the build put
no-break spaces into abbreviations (z. B.), grouped numbers (10 000) and between
a number and its unit (24 GiB), outside code and math. Translators type ordinary
spaces; the check never sees the no-break ones.

A sampled back-translation check reports meaning drift for human review; it does
not fail the build.

## 11. Work needed in d2l-neu

1. UI strings: move hard-coded English UI strings into one catalog with a
   `D2L_LANG` switch (navbar, `_d2l-tabs.html`, slide index, PPTX and Beamer
   templates, PDF title pages, landing page).
2. Overlay builds: let the pipeline render a source tree that is not the git
   checkout itself.
3. `make release TAG=en-YYYY.MM.DD` with the checks of section 1.
4. The language menu from `languages.json` (runtime, with fallback).
5. Move the glossary (`docs/multilingual/`) to this repository (done: `glossary/`).

## 12. Rollout

1. Prove the pipeline: d2l-neu preparation, then one chapter of one language
   end to end (translate, check, build, deploy to a test bucket path).
2. First language: the whole book (HTML, PDF, slides), then launch.
3. Update cycle: cut a second English tag and run `bump`, to show that only the
   difference is translated.
4. Scale out to the other languages. Arabic (right-to-left PDF) and Hindi
   (Devanagari shaping) come last: they carry the most typesetting risk.
   Greek and Russian have no glossary yet.

## 13. Translation scope

A language need not translate the whole book. For now only the front matter
(preface, installation, notation, introduction, landing page), Basics,
Advanced, *Mathematics for Deep Learning* and Tools are translated
**[ruled]**; Language Models, Image Models and the Attic stay English.

**Configuration.** `scope:` at the top of `languages.yml` is the default for
every language; an entry may set its own (`scope: all`, or another list). It
names part directories (`chapter_basics`) or chapter directories
(`chapter_lm-agents`) of the pinned tag's `_quarto.yml`:

```yaml
scope: [chapter_preface, chapter_basics, chapter_advanced,
        chapter_mathematics-for-deep-learning, chapter_tools-for-deep-learning]
```

A part brings its part page and all its chapters; a chapter brings itself and
its part page. `index.md`, top-level pages and files outside the part
structure are always in scope. Membership is read from the parts of the tag's
`_quarto.yml`, never from chapter numbers, so renumbering does not change it;
a name that the tag does not have is an error. `l10n scope <lang>` prints it.
A chapter directory with its own `index.md` that the tag's `_quarto.yml` does
not list is a chapter the edition leaves out, not a page outside the part
structure: out of scope, with no placeholder and nothing built
(en-2026.12.02, whose release profile, d2l-neu `tools/book_profile.py`, puts
the first-edition NLP chapters into the Language Models slot and keeps the
`chapter_lm-*` sources on disk unlisted). `l10n scope` reports them as "left
out of this edition".

**Tools.** `emit`, `status`, `pseudo`, the update units of `bump` and
`check --complete`/`--promote` consider only in-scope files, so a release is
complete without the skipped parts (`emit --files` of an out-of-scope file is
an error). `check` without `--complete` still checks every translated file.

**Build** (`l10n build`, tools/l10n/scope.py):

- Each out-of-scope *chapter* renders as one placeholder page, its index page
  at the same path: the English chapter number, the translated title if
  `<lang>/book/` has one (else English), a "not yet translated" note in the
  language, and the chapter's section list with the English numbers and
  titles, linking to the English pages on d2l.ai (the `en` entry's URL). An
  out-of-scope part page is a placeholder that lists its chapters. Both carry
  `<meta name="robots" content="noindex">`.
- The section pages of out-of-scope chapters are not built: they are dropped
  from the worktree's `_quarto.yml`. Their sources stay on disk, so the d2l
  library, the generated notebooks and the freshness gate are those of
  English, and the remaining pages keep their `CHAPTER_NUMBERING` numbers
  (Linear Algebra stays 33, Tools 39).
- `:numref:`/`:ref:`/`:eqref:` in in-scope pages to labels defined in
  out-of-scope pages (chapter, section, subsection, figure, table, equation)
  become links to the English page and anchor, with the English number
  (Quarto's words in the language, numbered by the tag's own tools) and the
  marker, e.g. `[Abschnitt 18.4 (englisch)](https://d2l.ai/chapter_lm-pretrained/scoring.html)`.
  A narrow no-break space joins word and number, so the tag's
  `fix_crossref_numbers.py` does not renumber it as a local reference.
- The sidebar keeps the out-of-scope parts and chapters at their English
  numbers, each marked "(English)"; any other relative link to a page that is
  not built points to d2l.ai.
- PDFs leave the out-of-scope parts and chapters out entirely, through the
  tag's `PDF_EXCLUDED_FILES`; `fix_latex.py` pairs `\chapter`s with
  `PDF_CHAPTER_FILES` and sets each chapter's counter from `CHAPTER_NUMBERING`,
  so the remaining chapters keep their English numbers (d2l-neu
  build-system.md section 4.1). Part PDFs are built for in-scope parts only
  (`PDF_PARTS`) and the navbar drops the others; the landing page's card of
  such a part links its cover and "Download the PDF" to the English part PDF
  on d2l.ai, the link text followed by the marker (`postprocess`, as for
  references to out-of-scope pages). Slides skip out-of-scope
  chapters (`SLIDES_FILTER`), and the notebook zips are rewritten without them.
- The language menu's `pages` list (section 8) is computed from the uploaded
  `_book/`, so it has the placeholder pages and not the skipped section pages.

The tag's tools have no scope switch, so the build edits the worktree's copies
of `tools/d2l_preprocess.py` (adds the out-of-scope files to
`PDF_EXCLUDED_FILES`), `tools/gen_pdf.py` (its order guard skips the unbuilt
pages) and `tools/check_book_artifacts.py` (expects no deck or part PDF of an
out-of-scope chapter). Each edit replaces an exact anchor; if a new tag changes
one, the build stops and names the file (update `patches()` in scope.py).

**Strings.** The note texts and the marker are localization-side keys
(`l10n.english_marker`, `l10n.chapter_not_translated`,
`l10n.part_not_translated`), not in the tag's `i18n/en.yml`: `scope.py` holds
the English defaults and `l10n strings <lang>` adds them, marked TODO, at the
end of `<lang>/strings.yml`. The build passes the tag's tools a copy without
them (`D2L_LOCALE_FILE`), since the tag's `i18n.py` warns about unknown keys.

## First language

Japanese (`ja`) first **[ruled]**; Chinese next.
