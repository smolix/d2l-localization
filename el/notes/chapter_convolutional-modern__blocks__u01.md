# Notes on chapter_convolutional-modern/blocks.md#u01 (gemini gemini-4-neon (high), 2026-11-28 10:00 UTC)

- c38ad8f5: glossary match for RL `return` is a false match (verb "returns" → «επιστρέφει»).
- 19b10211: glossary match for vector-space `span` is a false match (verb "span" meaning cover a spatial extent → «καλύπτουν»).
- 73437086: checker warning `numbers not found: 128` is a false positive: English `128.8M` causes `NUMBER_RE` to extract only `128` (since `8` touches `M`), whereas the Greek `128,8 εκατ.` (per el/style.md §6) extracts the full `128.8`.
- 47015710: the English says "Halving channel widths fourfold to `(16, 32, 64, 128, 128)`" (reducing fourfold / dividing by four from `(64, 128, 256, 512, 512)`); translated the intended meaning («Η μείωση του πλάτους των καναλιών κατά τέσσερις φορές»).
