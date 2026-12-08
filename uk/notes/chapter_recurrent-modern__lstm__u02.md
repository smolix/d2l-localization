# Notes on chapter_recurrent-modern/lstm.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 06:26 UTC)

- 517ea473, d27dfe23, 16a6fdb9 — Оцінки для LSTM стосуються початкового наближення з фіксованими значеннями вентилів. Протилежні зміщення самі по собі не забезпечують взаємодоповнюваності вентилів після врахування внесків входу й попереднього стану.
- 44b8bb72, b02d74d4 — Внесок губиться через округлення суми. Самі наведені малі числа лежать у діапазоні нормальних чисел float32.
- c62c5daf, f849879b — У кількість добутків входить обчислення стану-кандидата або значення вхідного вузла, а не лише вентилів.
- 2432fe21 — Круговий закон описує граничний розподіл власних значень. Для конкретної скінченної матриці радіус може трохи перевищувати одиницю.
- 26989872, 445b54d6 — Спектральний радіус задає асимптотичний масштаб степенів матриці. Через неортогональність власних напрямів окремий сигнал не обов’язково стискається саме з таким коефіцієнтом на кожному кроці.
- `a636cbdc`: §6 remove duplicate English gloss (gated recurrent unit, GRU) already introduced in #627e119b
- `3854aee8`: §6 remove duplicate English gloss (delayed recall); §3 у/в euphony
- `670e68f9`: §6 remove duplicate English gloss (bias) already introduced in #dba65260
- `2690f6f9`: §6 remove duplicate English glosses (spectral radius), (singular value) already introduced in #71d5728c
- `5d939266`: §6 remove English gloss from figure caption
- `cf6ffb78`: §5 ungroup 4-digit integer per ДСТУ ISO 80000-1
- `888f5c11`: §5 ungroup 4-digit integer per ДСТУ ISO 80000-1
- `2f678452`: §7 concise nominal slide lead-in
- `ea14933f`: §7 concise nominal slide lead-in
