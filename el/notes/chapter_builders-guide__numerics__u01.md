# Notes on chapter_builders-guide/numerics.md#u01 (gemini gemini-4-neon (high), 2026-11-28 09:00 UTC)

- 1b3a70ab: false-positive number warning on `90112`; correctly formatted as Greek dot-grouped `90.112.` before sentence-final full stop (`el/style.md` §6).
- 03799ea0: false-positive number warning on `65504`; correctly formatted as Greek dot-grouped `65.504.` before sentence-final full stop (`el/style.md` §6).
- d29aceba: false-positive number warning on `90112` (correctly formatted as Greek dot-grouped `90.112.` before sentence-final full stop, `el/style.md` §6); also glossary false match on "spans" (verb meaning covers an interval, not linear-algebra span → γραμμική θήκη), translated as «καλύπτει το διάστημα».
- 0b37d631: glossary false match on "query" (verb meaning look up via `finfo`, not attention query → ερώτημα); translated as «να ανακτήσουμε».
- 41b1e754: glossary false match on "span" (verb meaning range across orders of magnitude, not linear-algebra span → γραμμική θήκη); translated as «εκτείνονται σε».
- 8b809e20: glossary false match on "Querying" (verb meaning looking up via `finfo`, not attention query → ερώτημα); translated as «Ανάκτηση».
- 553ffcb8: glossary false match on "span" (verb meaning range across orders of magnitude, not linear-algebra span → γραμμική θήκη); translated as «εκτείνονται σε».
- `facb2fdc`: §5.5 Rule 4: Do not mix English labels ('dynamic range:', 'precision:') into Greek parenthetical definitions.
