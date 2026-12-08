# Notes on chapter_optimization/lr-scheduler.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 05:46 UTC)

- ae937b7c, 848cff4a: the reported 2,250 steps count the plateau through the last branch point (1,500 steps) and the three 250-step branches. The example runs the plateau for the full 2,000 steps for comparison, so the plateau and branches as executed take 2,750 steps, excluding the dedicated comparison run.
- e4d528b8: rendered “integrate the sum” as approximating the sum by an integral, as in the derivation.
- e52cc944: the stated budget equality with η₀T/2 uses the continuous approximation. The two schedules still have equal discrete budgets when summed from 0 through T−1, with an additional η₀/2 each.
- 94c739e9, c4cfe229: the question’s linear cooldown applies to the WSD branches. The comparison and the answer use three separate cosine runs.
- 6c3f84c5: the missing-number warning is a false positive. The source ordinal "step-1" is rendered with the Ukrainian ordinal word for "first".
- `d22546de`: §6 remove duplicate intra-file English gloss; preserve acronym WSD
