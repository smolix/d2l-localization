# Results: Português, Convolutions for Images

Work files emitted 2026-11-26 at English revision `370f7b3a15d0` (d2l-neu main), the same page and revision as the German and Japanese tests. The language had no style guide yet, so translators followed TRANSLATING.md §8 and recorded their conventions in DECISIONS. Three units, 144 blocks (136 translatable prose/heading/slide/exercise blocks plus 8 pure display-math blocks).

## 2026-11-26: Claude models

Each agent ran once in a fresh session with the prompt in PROMPT.md, at medium effort, alongside the other languages. Counts are from `bin/l10n compare` with the checker after the fixes these runs prompted (the agents themselves saw an earlier checker, with more false matches).

| Agent | Errors | Warnings | Words (× English) | Time |
|---|--:|--:|--:|--:|
| `fable` (Claude Fable 5.2) | 0 | 0 | 4,914 (1.16) | 6.2 min |
| `opus` (Claude Opus 5.5) | 0 | 0 | 4,871 (1.15) | 4.6 min |
| `sonnet` (Claude Sonnet 5.5) | 0 | 0 | 4,807 (1.13) | 2.2 min |

- Sonnet reworded two sentences to keep math tokens in English order (against TRANSLATING.md §9).


## 2026-11-26: Astra, Sol and Terra

The recorded translations use the fixed work files and medium effort,
each in an independent session.
All three completed 144 blocks. Counts use the checker at `4fafcb0`.

| Agent | Model | Errors | Warnings | Words (× English) |
|---|---|--:|--:|--:|
| [astra](answers-astra/) | `gpt-6.2-astra` | 0 | 0 | 5,120 (1.21) |
| [sol](answers-sol/) | `gpt-6.2-sol` | 0 | 0 | 4,976 (1.17) |
| [terra](answers-terra/) | `gpt-6.1-terra` | 0 | 0 | 4,709 (1.11) |


## 2026-11-26: Gemini 4 (Carbon, Neon and Hydrogen)

Each model ran once in an independent session at `medium` effort with the prompt
in `PROMPT.md` and the same three pinned work files. All three completed all 144
blocks with zero errors and zero warnings. Counts use the checker at `1fa7ded`.

| Agent | Model | Errors | Warnings | Words (× English) | Time |
|---|---|--:|--:|--:|--:|
| [carbon](answers-carbon/) | `gemini-4-carbon-medium` | 0 | 0 | 4,726 (1.11) | 8.2 min |
| [neon](answers-neon/) | `gemini-4-neon-medium` | 0 | 0 | 4,730 (1.11) | 4.3 min |
| [hydrogen](answers-hydrogen/) | `gemini-4-hydrogen-medium` | 0 | 0 | 4,687 (1.10) | 2.4 min |

- All three document Portuguese post-nominal dimension reorderings
  (*matriz de entrada $\mathbf{X}$ de $n_\textrm{h} \times n_\textrm{w}$*) in
  `NOTES` rather than forcing English token order.


## 2026-12-03: Native-speaker block-by-block evaluation

A Brazilian Portuguese native speaker selected her preferred translation on
every one of the `136` translatable blocks (`conv-layer.md`):

| Agent | Model | Primary Picks | Exact Matches w/ Winner | Titles (`49`) | Slide Body (`47`) | Prose, Captions & Exercises (`40`) |
|---|---|--:|--:|--:|--:|--:|
| `carbon` | `gemini-4-carbon-medium` | **67** | **68** | **47** (48 w/ tie) | **16** | 4 (2 para, 2 cap, 0 ex) |
| `fable` | `claude-fable-5.2` | 11 | 15 | 0 | 9 (13 w/ ties) | 2 (1 para, 1 ex) |
| `neon` | `gemini-4-neon-medium` | 11 | 59 | 2 (39 w/ ties) | 4 (13 w/ ties) | 5 (5 para; 7 w/ ties) |
| `sonnet` | `claude-sonnet-5.5` | 11 | 13 | 0 | 5 (6 w/ ties) | 6 (3 para, 1 cap, 2 ex) |
| `opus` | `claude-opus-5.5` | 10 | 13 | 0 | 5 (8 w/ ties) | 5 (4 para, 1 ex) |
| `astra` | `gpt-6.2-astra` | 8 | 8 | 0 | 5 | 3 (3 para) |
| `sol` | `gpt-6.2-sol` | 8 | 8 | 0 | 1 | **7** (7 para) |
| `terra` | `gpt-6.1-terra` | 6 | 14 | 0 | 1 (9 w/ ties) | 5 (5 para) |
| `hydrogen` | `gemini-4-hydrogen-medium` | 4 | 10 | 0 | 1 (7 w/ ties) | 3 (2 para, 1 cap) |

Key takeaways incorporated into `pt/style.md` (§14) and `pt/decisions.md`:

- **Titles (`heading`, `slide_title`, `kicker`):** `carbon` and `neon` swept
  `49 / 49` blocks because they used **Title Case** (`48 / 48` contested picks)
  and **gerunds (`-ndo`)** on procedural English `-ing` titles (`12 / 12`
  contested picks: `Aprendendo um Kernel`, `Detectando Bordas Locais em uma
  Imagem`), overturning the 2026-11-26 draft's sentence-case and nominalization
  rules.
- **Slides (`slide_text`):** Minimal pairs (`5c8af7cd`, `33bb377d`) favored
  **lower case after bold lead-ins** (`**Rótulo:** texto …`), sentence case on
  the bold label itself (`3af8acd0`), feminine articles before section symbols
  (`na §{sec_blocks}` in `e3aa1086`), `contrapartida` for standalone *trade-off*
  (`1fb18ec4`), and `ativa` / `dispara` over `vale` for detector outputs.
- **Body prose & exercises:** `sol` (`7 / 32` paragraphs), `sonnet` (`2 / 4`
  exercises), `neon`, `opus`, and `terra` outperformed `carbon` on narrative
  blocks whenever `carbon` wrote false friend `derivar` (`0 / 5` vs `deduzir`),
  `arranjo` (`0 / 2` vs `array`), `recorte` (vs `patch`), `reformatar` (`0 / 3`
  vs `remodelar` / `mudar a forma de` / `redimensionar`), `plote` / `amostre`
  (vs `trace` / `sorteie`), unprompted `MLP`/`CNN` re-expansions, or long
  single-sentence participial calques. All of these are now explicitly ruled in
  `pt/style.md` and `pt/decisions.md`.

**Verdict (native speaker & author, 2026-12-03):** Gemini 4 Carbon (`gemini-4-carbon-medium`) leads overall (`67 / 136` primary picks, `48 / 49` titles) and is selected as `translator` for Brazilian Portuguese, paired with the revised `pt/style.md` and `pt/decisions.md` rulings to enforce natural Brazilian prose and terminology.
