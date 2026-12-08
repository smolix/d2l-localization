# Notes on chapter_attention/attention-scoring.md#u03 (codex gpt-6.2-sol (medium), 2026-11-29 06:00 UTC)

- a38a4d0f: умови одиничної дисперсії взято з виведення в 71931340. Підсумок описує вплив масштабування за цих умов.
- d9a976bb: результат заповнення значенням поза діапазоном float16 залежить від способу перетворення у фреймворку. Деякі операції повідомляють про переповнення вже під час заповнення, до виклику softmax.
- c83eee72: для фіксованого запиту формула внеску токена однакова для всіх вхідних позицій, але значення цього внеску залежить від токена.
- `e148c7aa`: §6: remove added English gloss in exercise
- `32df9b25`: §6: remove added English gloss in exercise
- `f8004b14`: §6: remove added English gloss in exercise
- `ef81a0c6`: §6: remove added English gloss in exercise
