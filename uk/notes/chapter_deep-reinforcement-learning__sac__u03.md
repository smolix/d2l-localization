# Notes on chapter_deep-reinforcement-learning/sac.md#u03 (codex gpt-6.2-sol (medium), 2026-11-29 07:17 UTC)

- 8afdde55: Множник 0,56 випливає з припущення про незалежний гауссівський шум. Самого нульового середнього й однакового стандартного відхилення недостатньо, тому припущення додано до перекладу.
- ab4f4804: У формулі обмежено середню ентропію за відвіданими станами, що уточнено в перекладі.
- deb748b4: Уточнено за кодом, що окремий оптимізатор температури створюється лише в режимі її навчання.
- 3f9f2d09: Першою з трьох функцій обчислюємо цільове значення. Функція втрат температури визначена всередині кроку оновлення. Переклад описує розподіл обчислень між функціями.
- 20dedf9d, c1aad572, d6de6c4d: У циклі дія ще рівномірно випадкова за t = warmup, але оновлення вже виконуються, бо їхня умова t >= warmup. У прозі й на слайдах уточнено, що оновлення починаються на останньому підготовчому кроці.
- `4ae23dac`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `279d12c3`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `a3f33be1`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `3f3d8ba7`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
