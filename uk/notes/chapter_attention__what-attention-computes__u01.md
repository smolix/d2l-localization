# Notes on chapter_attention/what-attention-computes.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 06:00 UTC)

- 5483a8f3, 884a1a25, fe47a2e6, 2cc4a47a: в оригіналі ранг подано як точне значення, хоча з розмірів множників випливає лише верхня межа. У перекладі наведено межу, як у a0c5bf54 і 4a6019dd.
- fd2b32de, 9f9025b6: на межі повтору в контексті ще немає другої копії шаблону. Окремі токени можуть повторюватися вже в першій копії, як зазначено в dad9bbc2 і 3fccc64c.
- b3b2bfad: вираз для $j$ задає позицію джерела. Відносний зсув становить −31.
- fb9908ea, d2c382f2, 9453bd78, 0f4800bc, 6b1f0238, 83be1b7a, cb4da30b, ab685f42, 3476cd74: перевірка чисел не розпізнає кількість шарів чи блоків, передану словами або в складних прикметниках.
- `e75097b9`: §6: remove added English gloss in figure caption
- `ec65f413`: §6: remove added English gloss in figure caption
- `fb205b2d`: §7: concise declarative slide prose
- `40e02f78`: §7: concise declarative slide prose
- `2a268c83`: §7: 3rd-person slide prose
