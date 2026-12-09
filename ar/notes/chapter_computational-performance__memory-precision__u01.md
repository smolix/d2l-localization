# Notes on chapter_computational-performance/memory-precision.md#u01 (claude fable-5.2 (medium), 2026-11-28 00:57 UTC)

- 1b1b676a: "large language models" is the definite plural النماذج اللغوية الكبيرة of the glossary's نموذج لغوي كبير (false match). "1B-parameter" is written مليار معلَمة (style §6, §15.7).
- b0871f33: "numbers not found: 0 0" is a false match: "~0.9B" and "~0.1B" are written نحو 0.9 مليار and نحو 0.1 مليار (style §15.7); "50M" → 50 مليون.
- af24509a, 0ce8986b, fe8cd518, 13b32ee9, 517e7e7f, 45ae52a1: one and two of a counted noun are the singular with واحد and the dual (كتلة واحدة، كتلتين، تسلسلان), so the digits 1 and 2 are reported missing (style §6).
- fe8cd518, aa013246, 45ae52a1, 2d7f2cfb, 2a61ecbb: "tokens" is رمزًا مميزًا, the accusative after a number ending in 11–99 (style §15.7); the tanwin hides the glossary term from the check (false match).
- 9e9f3465, 53e9a906: "trace" is the allocator's recorded trace (الأثر, lexicon "trace (recorded operations)"), not the matrix trace.
- e4ccda04, 637359c8: "Norms" / "Final norm" are normalization layers (التطبيع), not a vector norm (معيار).
- 0a944e88: the citation follows its verb (كما أحصاه :citet:`…`), so it stands after GPT-3 as in the English.
- 2a7f20b3: "Fixes $16N = …$" is read as "makes the state $16N = …$" (تجعل); the slide reference is moved to the end of the clause so that it does not touch the Latin run GPU.
- d876201b: "Autograd" in the kicker is written with the lexicon's الاشتقاق التلقائي.
- `35341447`: Expand English magnitude suffix B -> مليار in table header (ar/style.md §6)
- `fab1402d`: Consistent Arabic unit phrasing بايتًا لكل رمز مميز matching prose
