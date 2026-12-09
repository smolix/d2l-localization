# Notes on chapter_builders-guide/custom-layers.md#u03 (gemini gemini-4-neon (high), 2026-11-28 09:07 UTC)

- 732f25fb: «fused-kernel» αναφέρεται σε συγχωνευμένα GPU kernels (`el/decisions.md`: kernel (GPU) → kernel) και όχι σε πυρήνα συνέλιξης.
- b0c1b606: ψευδώς θετική προειδοποίηση `numbers not found: 1,000 10,000` — οι αριθμοί αποδόθηκαν ορθά κατά το el/style.md §6 ως `1.000` και `10.000`, αλλά το `_GROUP_COMMA_RE` δεν κανονικοποιεί τα αγγλικά `1,000,` και `10,000,` επειδή ακολουθούνται από κόμμα πρότασης.
- a3f294e2: «residual» στον μηχανισμό `custom_vjp` του JAX αποδόθηκε ως «υπόλοιπο» (`el/decisions.md`: residual → υπόλοιπο).
- `9b142d6a`: Glossary compliance: Use locked term 'παράγωγος' ('σύμβαση παραγώγου') in Exercise 4 across all 4 framework tabs, clearing 4 glossary warnings.
- `3d848a36`: Glossary compliance: Use locked term 'παράγωγος' ('σύμβαση παραγώγου') in Exercise 4 across all 4 framework tabs, clearing 4 glossary warnings.
- `1c134af0`: Glossary compliance: Use locked term 'παράγωγος' ('σύμβαση παραγώγου') in Exercise 4 across all 4 framework tabs, clearing 4 glossary warnings.
