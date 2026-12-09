# Notes on chapter_transformers/index.md#u01 (gemini gemini-4-neon (high), 2026-11-28 09:58 UTC)

- e785897f: "long contexts" is a noun phrase rendered as «μεγάλα συμφραζόμενα» (the glossary entry «μεγάλου μήκους συμφραζομένων» is for the adjectival modifier "long-context").
- 2bb20a08: "residual projection scaling" uses the architectural sense «υπολειμματικός» from `el/decisions.md` rather than the statistical glossary entry «κατάλοιπο».
- fe1fa0b4: "compute-optimal split" refers to the allocation between model size $N^*(C)$ and token budget $D^*(C)$ rather than a dataset partition (`split (dataset partition) → υποσύνολο` in `el/decisions.md`), so it is rendered as «υπολογιστικά βέλτιστο επιμερισμό».
- `9913bfa1`: Layer 2 casing consistency: lowercase 'transformer' in 'τον transformer του 2017' matching transformer-block.md.
