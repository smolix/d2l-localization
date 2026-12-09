# Notes on chapter_computational-performance/memory-precision.md#u01 (gemini gemini-4-neon (high), 2026-11-28 17:52 UTC)

- b0871f33: false-positive number warning ("numbers not found: 0 0") because English `~0.9B` and `~0.1B` attach `B` to the fractional digits, leaving `0` and `0` in the checker, whereas Greek spells out «0,9 δισεκατομμύρια» and «0,1 δισεκατομμύρια» per el/style.md §6.
- 35341447: false-positive number warning ("numbers not found: 1") because English `1.01B` attaches `B` to `01`, leaving `1` in the checker, whereas Greek writes «1,01 δισ.» per el/style.md §6.
- abc82dc4: English "accuracy" here refers to numerical accuracy of RMSNorm, residual stream, and cross-entropy (not classification accuracy), so translated as «ακρίβεια» rather than glossary «ορθότητα».
- 2a61ecbb: English "event" here refers to a CUDA caching-allocator event (not probability event), so translated as «συμβάν» rather than lexicon «ενδεχόμενο».
- be07bff6, 637865ed, 89a2d393, 517e7e7f: English "residual(s)" refers to JAX VJP saved intermediates (not statistical regression residuals), rendered as «υπόλοιπο/υπόλοιπα».
- `1b1b676a`: Αντικατάσταση «οι οποίες» χωρίς πρόθεση με «που» (§1).
- `4706dd73`: Αφαίρεση περιττού αορίστου άρθρου σε επικεφαλίδα ενότητας (§1).
- `30c8a8bb`: Θηλυκό γένος «η SwiGLU» (§15.2).
- `114f4d96`: Αφαίρεση περιττού αορίστου άρθρου σε τίτλο διαφάνειας (§1).
- `33097bb3`: Αφαίρεση περιττού αορίστου άρθρου σε τίτλο διαφάνειας (§1).
