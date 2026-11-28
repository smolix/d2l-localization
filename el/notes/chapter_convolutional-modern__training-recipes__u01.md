# Notes on chapter_convolutional-modern/training-recipes.md#u01 (gemini gemini-4-neon (high), 2026-11-28 10:01 UTC)

- 5ff67b96: false-positive number warning (`numbers not found: 11`): the English `11.2M` is parsed as `11` because `2` touches `M`, whereas the Greek `11,2 εκατ.` (decimal comma + `εκατ.` in slides per `el/style.md` §6) is parsed as `11.2`.
