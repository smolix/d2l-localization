# Notes on chapter_recurrent-neural-networks/language-model.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 05:32 UTC)

- a909f686: The flat estimate ignores the final bigram’s plausibility. Its numerical value can still vary with the count of the conditioning context, as shown by the denominator in the Laplace formula.
- 89be6617: The slide describes predecessors of the last token alone. The body and implementation count distinct tokens before the entire sequence at each lower order. The translation follows that definition.
- de24ffdd: An unseen trigram can have an observed context. The lower-order estimate then still carries the interpolation weight; full backoff requires an unseen context, as in 507c0a9a.
- 2734e2e1, 6cebe169: Byte length gives a common denominator across tokenizations; the measured bpb can differ between them. The ratio bpb/8 is the theoretical compressed fraction before finite coding overhead.
- `3af94cfa`: §6 remove duplicate English gloss in file (kept at #1bba1592)
- `f8024e04`: §9 explicit canonical term 'рівномірний розподіл' (uniform distribution)
- `b397eda4`: §5 ungrouped 4-digit integer 2400
- `577da165`: §5 ungrouped 4-digit integer 1024
- `379af587`: §6/§7 remove slide English gloss and use concise impersonal phrasing
- `53e7a41d`: §6/§7 keep only acronym (SGD) and impersonal slide register
