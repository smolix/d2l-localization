# Notes on chapter_recurrent-neural-networks/text-sequence.md#u02 (gemini gemini-4-neon (high), 2026-11-28 10:04 UTC)

- 3617e964: The English source wraps right before "3." in "at step\n3.", so the parser split "3." into the next block (`a5f32a6e`) as a `list_item`. Kept the exact block boundary (`στο βήμα` at end of `3617e964`, `3. ` at start of `a5f32a6e`) so reassembly restores the continuous sentence.
- 024dd1ef: English "in action" ("Pre-tokenization in action") is idiomatic (`στην πράξη`), not the RL glossary term `action` (δράση).
- 9c18fa5f: English "contractions" ("English contractions") means linguistic contractions (`συντμήσεις`), not tensor contraction (`συστολή`).
- ab94b41d: English "contractions" (`'s`, `'ve`, `'ll`) means linguistic contractions (`συντμήσεις`), not tensor contraction (`συστολή`).
- 6b224def: English "gain" ("gain in compression") means general gain (`κέρδος`), not initialization/normalization `gain` (`απολαβή`); rendered "4,000th merge" as `η συγχώνευση 4.000` keeping the digit separate per el/style.md §6–§7.
- b73e8d96: English "gain" ("Logarithmic gain per doubling") means general gain (`κέρδος`), not initialization/normalization `gain` (`απολαβή`).
- `8fb6d105`: style.md §9 & _qa_lint_el: remove imperative Παρατηρήστε on content slide
