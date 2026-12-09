# Notes on chapter_diffusion-models/design-space.md#u01 (claude fable-5.2 (medium), 2026-11-29 01:57 UTC)

- Glossary: prior term / denoising term / reconstruction term are rendered المقدار القبلي / مقادير إزالة الضوضاء / مقدار إعادة البناء (blocks f21b9390, c88c9d42, 583b8091, 38306be6, 6fe9c849, 57f2db83, f7e11043 and others), following the lexicon line "term (of a bound) → المقدار — not الحد"; the glossary's حد … would read "the bound" here. The glossary warnings for these three terms are deliberate.
- Glossary: log-SNR is written لوغاريتم نسبة SNR after its first full mention (f1341191), as the chapter index decided; the glossary's long form لوغاريتم نسبة الإشارة إلى الضوضاء is used once.
- Glossary: probability-flow ODE is written out and glossed once (1251f191), then معادلة ODE لتدفق الاحتمال, as integration.md and samplers.md decided.
- 38306be6, 872fd08e, 735e69e5 and others: "the true negative log-likelihood" is not the confusion-matrix term "true negative"; a warning for سالب صحيح is a false match.
- 928b5178, 2d5f8698: "the lower bound" there means "the smaller value of the bound", not the term lower bound; translated حد … هو الأقل.
- f21b9390: each English gloss stands before its symbol with an Arabic connective (وهو / وهي), so that the Latin gloss and the math span do not join.
- 0d841739, 5a8d2c84, 092fc48b: "log-SNR weighting w(λ)" is reordered to الترجيح w(λ) للوغاريتم نسبة SNR, so that an Arabic word separates the two left-to-right runs.
- 003b251a, 1a7300f4, 583b8091: "two steps" is a dual (خطوتان / بخطوتين) where the English spells the number or the title uses "Two-Step".
- The previous unit (samplers.md#u04) was not translated yet, so the opening could not be matched to its ending.
- `e2b46504`: §3.2: separate math span and :cite: LTR run with Arabic word
- `a61dd408`: §3.2/§15.2: start slide bullet with Arabic ordinal word
- `c4e1be51`: §3.2/§15.2: start slide bullet with Arabic ordinal word
- `83f3a18f`: §3.2: separate adjacent math spans with Arabic word أي
