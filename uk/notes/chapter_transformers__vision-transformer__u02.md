# Notes on chapter_transformers/vision-transformer.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 06:11 UTC)

- dd9df7c7: У `grid_similarity` подібність усереднюється окремо для кожної відстані. Оригінал не уточнює, як об’єднати відстані 4 і 5 в одну статистику й чи однобічна альтернатива. Переставляються лише 36 рядків фрагментів, без рядка токена `<cls>`.
- 676e510d: В оригіналі згадано лише крок агрегування. Зсув карти ознак вимірюємо в координатах входу. У координатах самої карти треба врахувати й кроки згорток, а точна відповідність залежить від кратності зсуву та обробки меж.
- `a0fe5dc4`: §6 remove 6 duplicate intra-file English glosses in Summary
- `189817e5`: §6 remove English gloss in exercise
- `a373a571`: §6 remove English gloss in exercise; §9 'усереднювальне агрегування'; §3 avoid 'по токенах'
- `d14dd4ce`: §6 remove 3 English glosses in exercise
- `2f521364`: §6 remove 2 English glosses in exercise
