# Notes on chapter_recurrent-modern/mamba.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 06:26 UTC)

- 7291086b, 2393cf88: Вихідне формулювання описує вставляння символів. У коді `copy_batch` символи замінюють чотири заповнювачі, тому довжина послідовності з чотирма запитами становить 1 028 токенів. Переклад передає поведінку коду.
- d6694381: «Keep one token and overwrite the next» означає, що наступний токен може перезаписати стан, у якому зберігся попередній токен.
- c765368b: Хибне попередження про число `1`. «1-state» передано як «з одним станом».
- c6827c56: Хибне попередження про число `2`. «2-block» передано як «двоблокову».
- d747e48e: Хибне попередження про число `1`. «1-step» передано як «в один крок».
- `6f064d9f`: §5 ungroup 4-digit integer per ДСТУ ISO 80000-1
- `ecb89d7b`: §5 ungroup 4-digit integer per ДСТУ ISO 80000-1
- `8308fd11`: §6 remove added lowercase English gloss on slide, keeping acronym LTI
- `3eed9347`: §9 unify parallel prefix scan terminology across chapter
- `97b78b22`: §9 unify parallel prefix scan terminology across chapter
