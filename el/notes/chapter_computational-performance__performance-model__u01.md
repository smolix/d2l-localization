# Notes on chapter_computational-performance/performance-model.md#u01 (gemini gemini-4-neon (high), 2026-11-28 17:52 UTC)

- 4a1949db: false-positive number warning (`numbers not found: 1`): English `~1.6×` is parsed as `1` by `NUMBER_RE` (because `×` U+00D7 falls inside `\u00c0-\u024f`), whereas the Greek prose renders `~1.6×` accurately as `περίπου 1,6 φορές` per el/style.md §6.
- `227bf092`: Απόδοση 1B → 1 δισεκατομμυρίου σε πεζό κείμενο (§6).
