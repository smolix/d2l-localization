# Notes on chapter_computational-performance/hardware.md#u01 (claude fable-5.2 (medium), 2026-11-28 00:57 UTC)

- 8c1d525f, e9ec4f16: "1B-parameter GPT" / "1B GPT" written مليار معلَمة (style §15.7, §6); the digit 1 is reported as missing.
- 036ff085: "one byte" → بايتًا واحدًا and "a FLOP" → عملية FLOP واحدة, no digit in the English.
- 46abf130: "(NVIDIA B200 HBM)" → (ذاكرة HBM في بطاقة NVIDIA B200); the Latin names are reordered because the class noun ذاكرة comes first.
- 64fb383f: "RTX 4090 GDDR6X" → ذاكرة GDDR6X في RTX 4090, reordered for the same reason.
- 8aba480d: "feature size" is the lithographic dimension, not the glossary's ML feature (ميزة); written حجم العنصر (feature size).
- 47d2578c: "(1-way)" → (باتجاه واحد), no digit (style §6).
- 5a052362: "dense 16-bit FLOP/s" → معدل FLOP/s الكثيف بدقة 16 بتًا; FLOP/s kept as the unit symbol.
- ac361101, e33038c7: the slide's "$L_1$/shared, $L_2$" and "10–30 ns register/SRAM reads" are translated as they stand.
- 7e21786d, 47d2f167, 7b5ca0d2: "board traces" / "PCB traces" are copper lines on a board (خطوط اللوحة), not the matrix trace (أثر المصفوفة); false glossary match.
- `48e46416`: Eliminate nested parentheses and unitalicized English gloss inside parenthetical (ar/style.md §5.4)
- `9faf768d`: Tighten slide title to <= 59 chars (50 chars)
- `7c70234a`: Separate adjacent LTR tokens (DRAM ->, -> TB) with Arabic words for clean RTL BiDi order (ar/style.md §3.2)
- `1236efd3`: Tighten slide title to <= 59 chars (56 chars)
- `afe26494`: Separate multi-item LTR arrow chain with Arabic words so BiDi renders progression RTL (ar/style.md §3.2)
