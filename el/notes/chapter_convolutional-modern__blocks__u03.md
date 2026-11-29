# Notes on chapter_convolutional-modern/blocks.md#u03 (gemini gemini-4-neon (high), 2026-11-28 10:07 UTC)

- 66e6fc81: checker warning for numbers `0 0` is a false positive: English `0.06M` / `0.4M` causes `NUMBER_RE` to extract only the integer part before `.`, whereas Greek `0,06 εκατ.` / `0,4 εκατ.` (el/style.md §6) extracts the full decimals `0.06` / `0.4`.
- 4595ffc4: checker warning for `46` is a false positive: English `46.8M` extracts `46`, whereas Greek `46,8 εκατ.` extracts `46.8`.
- 59c5d0fe: checker warning for `43` is a false positive: English `43.1M` extracts `43`, whereas Greek `43,1 εκατ.` extracts `43.1`.
- 8209b159: checker warning for `43` is a false positive: English `43.1M` extracts `43`, whereas Greek `43,1 εκατ.` extracts `43.1`.
- fe2927cf: checker warning for `0` is a false positive: English `0.6M` extracts `0`, whereas Greek `0,6 εκατ.` extracts `0.6`.
- addf48a5: checker warning for `3` is a false positive: English `3.4M` extracts `3`, whereas Greek `3,4 εκατ.` extracts `3.4`.
- 8b2c2564: checker warning for `6` is a false positive: English `6.0M` extracts `6`, whereas Greek `6,0 εκατ.` extracts `6.0`.
- 0cf9f67e: checker warning for `6 46 1` is a false positive: English `6.0M`, `46.8M`, and `~1.5B` extract only integer parts before `.`, whereas Greek prose `6,0 εκατομμύρια`, `46,8 εκατομμυρίων`, and `~1,5 δισεκατομμύρια` (el/style.md §6) extract the full decimals `6.0`, `46.8`, `1.5`.
- 24622eca: checker warning for `43 0` is a false positive: English `43.1M` and `0.6M` extract `43` and `0`, whereas Greek prose `43,1 εκατομμύρια` and `0,6 εκατομμύρια` extract `43.1` and `0.6`.
- 3e0b32bf: glossary match for RL `state` (`κατάσταση`) is a false match (verb "State" → «Αναφέρετε»).
