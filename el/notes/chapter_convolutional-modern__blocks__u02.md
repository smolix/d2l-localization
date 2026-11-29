# Notes on chapter_convolutional-modern/blocks.md#u02 (gemini gemini-4-neon (high), 2026-11-28 10:05 UTC)

- 6abc2384: glossary match for `recall` (classification metric) is a false match (verb "Recall that" → «Θυμηθείτε ότι»).
- c178d69b: glossary match for `trace` (matrix trace) is a false match (verb "trace" → «παρακολουθήσουμε»).
- 91b674ce: glossary match for `span` (linear span) is a false match (verb "spans" → «καλύπτει»).
- a9a0d159: glossary match for `span` (linear span) is a false match (verb "spanning" → «εκτεινόμενο σε»).
- fb2aa204: glossary match for `span` (linear span) is a false match (verb "span" → «καλύπτουν»).
- fe0bdd62: glossary match for `span` (linear span) is a false match (verb "span" → «καλύπτουν»).
- f35a92ba: checker warning for numbers `0` is a false positive: English `0.06M` / `0.4M` causes `NUMBER_RE` to extract only the integer part before `.`, whereas Greek `0,06 εκατ.` / `0,4 εκατ.` (el/style.md §6) extracts the full decimals `0.06` / `0.4`.
- 9ddbff60: checker warning for `46` is a false positive: English `46.8M` extracts `46`, whereas Greek `46,8 εκατ.` extracts `46.8`.
- ac4046db: checker warning for `43` is a false positive: English `43.1M` extracts `43`, whereas Greek `43,1 εκατ.` extracts `43.1`.
- cda69361: checker warning for `0` is a false positive: English `0.6M` extracts `0`, whereas Greek `0,6 εκατ.` extracts `0.6`.
- 248691f0: checker warning for `3` is a false positive: English `3.4M` extracts `3`, whereas Greek `3,4 εκατ.` extracts `3.4`.
- a66d24a1: checker warning for `6` is a false positive: English `6.0M` extracts `6`, whereas Greek `6,0 εκατ.` extracts `6.0`.
