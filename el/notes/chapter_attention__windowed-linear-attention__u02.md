# Notes on chapter_attention/windowed-linear-attention.md#u02 (gemini gemini-4-neon (high), 2026-11-28 09:13 UTC)

- 5486f914: false-positive number warning (`numbers not found: 1,000`): English `1,000,` is followed by a list comma, so `_GROUP_COMMA_RE` leaves `1,000` unnormalized while Greek `1.000,` (per el/style.md §6) normalizes to `1000`. Kept correct Greek `1.000`.
- 371f2083, ffa857b6: "feature map" here is the kernel mapping $\phi$, not a CNN activation array, so it is translated as «απεικόνιση χαρακτηριστικών» rather than the glossary's «χάρτης χαρακτηριστικών» (consistent with u01; possible glossary false match).
