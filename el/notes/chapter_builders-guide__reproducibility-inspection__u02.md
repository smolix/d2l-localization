# Notes on chapter_builders-guide/reproducibility-inspection.md#u02 (gemini gemini-4-neon (high), 2026-11-28 09:06 UTC)

- 2686433e: checker false positive (`numbers not found: 40,000`): the English `40,000,` is followed immediately by a clause comma, so `_GROUP_COMMA_RE` leaves `40,000` unnormalized while Greek `40.000,` normalizes to `40000`; kept the correct Greek school-usage `40.000` (el/style.md §6).
- 9e71e198: «random seeds» rendered as «τυχαίους σπόρους» following the binding lexicon entry `seed (PRNG) → σπόρος` (rather than the proposed glossary entry «φύτρο τυχαίων αριθμών»).
- 53fd63a2, 2fa8700c, 382a8f91, bd0d194f, e40de096, e52aa650, 84835d37: «kernel» refers to GPU kernels («kernel» / «kernels» per `el/decisions.md` and `el/style.md` §10.1), not convolutional «πυρήνας συνέλιξης».
- 6c29c95f, 9337b795: «generator» refers to a random-number generator («γεννήτρια» per `el/decisions.md` and `el/style.md` §10.1), not a GAN «γεννήτορας».
- 85a52851, 93fd9ace: «returning» / «return value» refers to function return values («επιστρέψει» / «επιστρεφόμενη τιμή» per `el/style.md` §10.1), not RL «απόδοση».
- b227241b, eadf3c9b, 32df3dcf, f37062da, a372e4ec, e829c7c5, 5fa35b14, e829c7c5-2, bcceb214: «stack» refers to a software/layer stack («στοίβα» per `el/decisions.md`), not tensor «στοίβαξη».
- eadf3c9b, 1972d24e, 32df3dcf, a372e4ec, e829c7c5, eb11f34b, 5fa35b14, e829c7c5-2, 6f6cf73d, bcceb214: «residual» in residual stack/MLP/block/branch is the neural-network adjective «υπολειμματικός» (matching «υπολειμματικό μπλοκ» / «υπολειμματικός κλάδος»), not statistical residual «κατάλοιπο».
- `3ca14d76`: §15.2: Compiler system 'XLA' has fixed neuter gender ('το XLA' -> 'στο XLA').
- `7bf655ce`: §9: Convert finite-verb clause in .kicker to a compact noun phrase.
- `50a73e0a`: §9 & §15.3 [SLIDE_2P_LEAK]: Standardize Concept Check prompt opener to canonical 'Ελέγξτε ...' across Chapter 5.
