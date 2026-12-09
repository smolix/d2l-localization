# Notes on chapter_builders-guide/numerics.md#u02 (claude fable-5.2 (medium), 2026-11-27 20:53 UTC)

- 631308e1, afcbf4d4: "fp16 + bf16" in prose is written وناتج جمع fp16 مع bf16, and the two code spans on the slide are joined by وكذلك instead of a comma (style §3.2: an Arabic word between two left-to-right items).
- 491c1167, fa9956b9, c5230a82: the block starts with an Arabic word (style §3.2), so the bold lead-in reads "تلاشي 90% من تحديثات bf16", and the kickers start with a class noun / an Arabic rendering of "autocast".
- f35fd1f7: `inf`/`NaN` is written `inf` أو `NaN` (an Arabic word between two code spans).
- 24829a89: "8B model" → نموذجًا ذا 8 مليارات معلَمة (decisions log: no Latin "8B").
- 1e386f60, a0e135f0, 24829a89, 216f4fab: الدقة renders both "accuracy" and floating-point "precision" (style §10.1); the glossary's إحكام is the classification metric and does not apply here.
- `b73cffcb`: Move :cite: to end of supported clause (style.md §15.8)
- `b02a9f42`: Separate fp16 from parenthesized code for RTL BiDi (§3.2)
- `d5d18fe7`: Separate inline code/math spans from parenthesized byte sizes for RTL BiDi (§3.2)
- `6061c698`: Separate adjacent code/Latin tokens with Arabic words for RTL BiDi (§3.2)
- `297bb0cd`: Separate TensorFloat-32 from (`TF32`) with Arabic word for RTL BiDi (§3.2 / §15.8)
