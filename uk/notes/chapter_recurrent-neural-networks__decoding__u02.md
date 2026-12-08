# Notes on chapter_recurrent-neural-networks/decoding.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 05:32 UTC)

- d1f9e36b: У прозі описано оптимізацію, що дає змогу уникнути повного сортування. У наведеному коді `sorted(...)[:beam_size]` усе ж сортує всі токени, а потім залишає потрібну кількість.
- 9ad4f8c0: За недодатних логарифмів імовірностей їхня сума не зростає. Якщо доданок дорівнює нулю, сума не змінюється.
- 45022ec3, 09de5c76: За кількох однакових максимальних логітів граничний розподіл за додатної температури розподіляє ймовірність між ними. Жадібний вибір у коді повертає один токен.
- 9d242715: Формула описує випадок, коли ймовірність першого вибору з хвоста на кожному кроці за умови відсутності попередніх таких виборів дорівнює 10 %.
- 18aaf663, 16aa8159: Випадковий відбір може повторити продовження або зациклитися. Висновок про різноманітність і відсутність зациклення обмежено наведеним порівнянням.
- `fefe0f47`: §6 remove duplicate '(beam search)' gloss and fix instrumental case '*шириною променя*'
- `c38b9477`: Layer 2 gloss consistency with plural 'великих мовних моделях'
- `69a3e2c4`: §6 remove duplicate English gloss in file (kept at #020919dc)
- `02e37da8`: §5 ungrouped 4-digit integer 1000
- `68b42c71`: §9 canonical 'правдоподібність' for model likelihood
- `2d78347d`: §7 impersonal noun-phrase slide lead instead of 'Побудуймо'
- `03b551d9`: §7 impersonal noun-phrase slide lead instead of 'Порівняймо'
- `ad606adc`: §3/§7 impersonal slide lead without 'Згенеруймо' and without 'в якості' substring
