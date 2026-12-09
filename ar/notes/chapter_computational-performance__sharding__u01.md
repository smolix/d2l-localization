# Notes on chapter_computational-performance/sharding.md#u01 (claude fable-5.2 (medium), 2026-11-28 01:07 UTC)

- 4cf89bb8, 974ac1de: "1B-parameter" is written مليار معلَمة (style §15.7), so the digit 1 is not in the translation; "1.92B parameters" → 1.92 مليار معلَمة.
- 4706d640: "2 sequences" is the dual تسلسلين without the digit (style §6).
- 3b593ca0, d8e4559b: the prose "~" is written نحو.
- 974ac1de: "a $24\text{ GiB}$ RTX 4090" → بطاقة من $24\text{ GiB}$ هي RTX 4090, keeping the English token order.
- bd6d5aef, fa979f07: "scaling law" / "scaling property" is the communication-scaling sense of this chapter (التناسب), not the glossary's قانون التحجيم for model scaling laws.
- b6eaf86a: the expansion *Zero Redundancy Optimizer* keeps its English italics; an Arabic explanation follows it inside the parenthesis.
- The previous unit (multi-gpu-practice.md#u02) was not translated yet when this unit was written; DDP, bucket and collective terms follow the chapter index and multiple-gpus.md.
- 4706d640, d0078a9c: "glossary term not used: tokens" is a false match; the term is there in the accusative after the number (1,024 رمزًا مميزًا), which the check does not recognise.
- 378ce7de: "numbers not found: 1" is a false match; "the 1.9B GPT" is written ذي 1.9 مليار معلَمة (style §15.7) and 1.9 is present.
- `214c5972`: Separate Latin acronym ZeRO from numeric range 1–3 for clean RTL BiDi rendering (ar/style.md §3.2)
- `f2093eb9`: Tighten slide title to <= 59 chars (59 chars)
- `f90afe4c`: Verb-first MSA main clause after preposed temporal phrase (ar/style.md §1.1)
- `ecf1f68b`: Verb-first MSA main clauses after preposed adverbial phrases (ar/style.md §1.1)
- `ffae7134`: Separate adjacent LTR math spans with Arabic words for clean RTL BiDi rendering (ar/style.md §3.2)
- `9474ff4b`: Separate adjacent code spans and math arrows with Arabic words for clean RTL BiDi order (ar/style.md §3.2)
