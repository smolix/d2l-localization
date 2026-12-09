# Notes on chapter_computational-performance/compilation.md#u01 (claude fable-5.2 (medium), 2026-11-28 00:58 UTC)

- 1c591a15, 8db0d260, 5d9858b6, a7fa1d29, 913152c4, 06427ed4, 813d698d: false glossary match; "trace(s)" is the compiler's tracing (يتتبع، التتبع), not the trace of a matrix (أثر المصفوفة).
- 978513f3, c941a3ce, 8fcb6ff5: "1 call", "only 1 kernel", "1 read + 1 write" are written with واحد / واحدة (style §6), so the digit 1 is reported missing.
- f853597c, f020f291: "1B-parameter GPT" / "a 1B GPT Block" → نموذج GPT بمليار معلَمة (style §15.7), without the digit.
- 8db0d260, a7adc669 and the Dynamo slides: Dynamo "guards" are rendered شروط حراسة, a different sense from the lexicon's guard → احتياط (a precaution in training code); recorded in DECISIONS.
- 8db0d260, 30a0468f: words reordered so that a Latin name does not stand directly before a :cite: (TorchDynamo … :cite:, Triton … :cite:); the order of the protected tokens is unchanged.
- f84656f2: "Consider one full training step …" on a slide is rendered as a nominal lead-in (مثال: …), since slides take no نحن; "MSE loss" is written out (خسارة متوسط الخطأ التربيعي) because the page never introduces the acronym.
- `86dc3a23`: Verb-first MSA caption syntax (ar/style.md §1.1, §8.1)
- `8e7c1fad`: Tighten slide title to <= 59 chars (56 chars)
- `b0aecc63`: Tighten slide title to <= 59 chars (56 chars)
