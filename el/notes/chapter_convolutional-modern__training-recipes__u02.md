# Notes on chapter_convolutional-modern/training-recipes.md#u02 (gemini gemini-4-neon (high), 2026-11-28 10:05 UTC)

- fea68a3a: false-positive number warning (`numbers not found: 0.9 0.05`): both numbers appear in Greek school decimal-comma form directly followed by a list comma (`0,9,` and `0,05,`), which `_DECIMAL_COMMA_RE`'s trailing `(?![\d,])` lookahead leaves unconverted before comparison.
