# Notes on chapter_computational-performance/multi-gpu-practice.md#u01 (claude fable-5.2 (medium), 2026-11-28 01:02 UTC)

- Numbers: one and two of a counted noun are written as the singular with واحد or as the dual (style §6), so the digit is absent in 4ca093b8 ("1 GPU, 2 GPUs"), 766d3bf2, 01ea7f28, e8d87c33, d9fba47b, 59d1fba6, fdb3a971, a25d5f46, df806d12, d91f24c3, eaf3cd9c, a2264ab8, 8854fcb2 and 92c2b61f ("1 process", "2-GPU", "1-GPU", "1-step", "1 compiled program"); b84b4541 writes "2.2G" as 2.2 مليار (style §15.7).
- 6292a865: "streaming multiprocessors" is rendered معالجات SM with the English gloss, after the chapter index (معالج SM); hardware.md, which defines the term, is not translated yet. If it settles on a written-out Arabic term, this block should follow it.
- 6292a865, b29c6dd8: "GPU SM kernels" → نوى تعمل على معالجات SM; on the slide the bold "Streaming Multiprocessors" is معالجات SM (no gloss on slides).
- b84b4541: weak and strong scaling are not glossed here; the previous page (multiple-gpus.md, not translated yet) defines them.
- 104e3863: false glossary match: the verb "traces" (a process traces a function, تتتبع) is taken for the matrix trace أثر المصفوفة.
- 518d6017: the lead word الكفاءة is added inside the bold so that the block does not start with math (style §15.2).
- 3b6eb283, 45b09c1b: code spans are placed after their Arabic nouns, so they change position relative to the numbers and names of the English.
- `05f02a8e`: Unify hardware interconnect term 'links' -> الوصلات across Ch 13 (matching hardware.md, multiple-gpus.md, sharding.md)
- `18691108`: Verb-first MSA sentence order (ar/style.md §1.1)
- `beb7c03b`: Verb-first MSA sentence order (ar/style.md §1.1)
- `49953467`: Enforce decisions.md ruling: CUDA execution/communication stream -> مجرى (سيل is reserved for token/data streams)
- `1253f937`: Unify hardware interconnect term 'links' -> وصلات across Ch 13
- `0ca0117e`: Tighten slide title to <= 59 chars (57 chars)
- `95737bc5`: Tighten slide title to <= 59 chars (57 chars)
- `fda4ab83`: Tighten slide title to <= 59 chars (59 chars)
- `8854fcb2-2`: Unify hardware interconnect term 'PCIe links' -> وصلات PCIe; 1-step rendered as خطوة واحدة (ar/style.md §6)
