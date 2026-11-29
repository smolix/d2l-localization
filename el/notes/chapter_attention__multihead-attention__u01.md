# Notes on chapter_attention/multihead-attention.md#u01 (gemini gemini-4-neon (high), 2026-11-28 09:02 UTC)

- ece735db, 50fc153a: the English inline math `$1 - \tfrac{\alpha_1^2}{\alpha_1^2\n+ \alpha_2^2} = \tfrac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$` was split across two blocks because the second line starts with `+ `, which the parser treated as a list item; both math fragments are preserved byte-for-byte at the boundary so the assembled file remains valid.
- 2c869620: "decouple" is used here in the general sense of separating roles (translated as «διαχωρίζουν»), not weight-decay decoupling.
- 1a0dcb62, 3f14d969, b1a1ec0c, 1ea92cb9: "returns"/"returned" is the verb («επιστρέφω»), not the RL noun *return* («απόδοση»).
