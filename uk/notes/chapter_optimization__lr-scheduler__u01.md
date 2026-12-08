# Notes on chapter_optimization/lr-scheduler.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 05:46 UTC)

- 1cc804ed: the source says “half,” but the given budgets are 3.0 and 5.4. Translated as approximately half and kept both values.
- 4438107c: “all subsequent contraction stops” describes the loss of substantial damping. Below the stated threshold, the exponential factor still provides some damping.
- bf3910cf: “Exact frozen variance” labels an asymptotic approximation. The translation reflects the approximation sign in the formula.
- 37db9dbb, 6ac2ad2e: the prose includes step s in the sum for the remaining budget. The slide’s endpoint-noise formula sums only over later steps. Both formulas follow their source blocks.
- 97a923be, 8887e1df: the code’s relative-change metric uses the RMS of the initial weights as the denominator for the 67% figure. The translation makes the denominator explicit.
- 5b00265b, 3952423e: the warmup slides use the gradient-descent curvature bound in an Adam/AdamW example. The warmup prose gives a separate bound on Adam’s preconditioned sharpness.
- 8887e1df: the missing-number warning is a false positive. The heading’s “step-1” is rendered «на першому кроці», and the later occurrence remains «на кроці 1».
- `569ed923`: §7 nominalize slide_text lead-in
- `473862e5`: §5 4-digit integer ungrouped
- `3cf3bcee`: §7 nominalize slide_text lead-in
- `8fa51742`: §7 impersonalize slide_text
- `d23f395d`: §5 4-digit integers ungrouped
- `ae322feb`: §7 nominalize slide_text lead-in
- `9690755e`: §7 nominalize slide_text lead-in
- `a5089bb1`: Include canonical glossary term "швидкість навчання"
