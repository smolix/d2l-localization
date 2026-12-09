# Notes on chapter_appendix-tools-for-deep-learning/hardware.md#u01 (gemini gemini-4-neon (high), 2026-11-28 07:59 UTC)

- 4dc23cbd, 54a89667: `kernels` refers to GPU execution/quantization kernels (not convolutional kernels), so it stays `kernels` per `el/style.md §10.1` instead of the glossary's `πυρήνας συνέλιξης`.
- 54a89667, 3d4ba3ed: `stack` refers to the software/CUDA stack (not tensor stacking), so it uses `στοίβα` per `el/decisions.md` instead of the glossary's `στοίβαξη`.
- 87c1bf1a: `returns` in "diminishing returns" is the idiom `φθίνουσες αποδόσεις`, not the reinforcement-learning return.
- a13c92f0, 74734a5c, d4d68ab5, efd6cea3, 19b5f8b7, 2c439d6f, 01d75594, 1318e589: `fit` means fitting in hardware memory (`χωρώ`), not statistical model fitting (`προσαρμόζω`).
- af18ceb5, 234f8576, f6e4ab01, 9908d388, b1f0ea9e, 59009e0d, d759fe36: false-positive `numbers not found` warnings on US dollar amounts with English comma thousands separators (`\$1,100–1,300`, `\$1,000–1,200`, `\$1,250–1,450`, `\$1,999`, `\$6,000–8,000`, `\$8,500–12,500`, `\$3,400–4,400`, `\$5,000`, `\$6,950`, `\$2,500`, `\$5,500`, `\$3,600`); per `el/style.md §6` and `§13.15`, money amounts are kept verbatim as in the English source.
- `d14e3189`: §5.4/§15.4 avoid colloquial φράζει ('clogs'); use περιορίζει
