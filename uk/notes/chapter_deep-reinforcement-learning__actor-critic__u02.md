# Notes on chapter_deep-reinforcement-learning/actor-critic.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 07:17 UTC)

- 0761e890: Незалежність кроку актора стосується вже обчислених ваг. Обчислення ваг після припасування критика може змінити крок актора.
- 7876bdac, 7876bdac-2: Уточнено, що Adam ділить на квадратний корінь із поточного середнього квадратів градієнта, як описано в 1f4f8c02.
- 56e1b092: Уточнено, що обмеження норми градієнта зменшує внесок великих початкових градієнтів у поточні середні Adam, як описано в 6a7b0bff.
- 8ffee643: «Infinite tail variance» передано як внесок неспостереженої решти траєкторії в дисперсію. Нескінченний горизонт не означає нескінченної дисперсії дисконтованої винагороди.
- b373039a: Умову природного завершення епізоду взято з c7187455 та 2544e4b6. За усічення в останній похибці часової різниці залишається оцінка критика.
- `e8e0fe5e`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `b092719b`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `57ed6861`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `b9e5d5a6`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `a9273f04`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `f72fef94`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `ba2de90c`: Refined glosses, cross-references, and Ukrainian grammar per style.md §§1–10.
- `54532a0e`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `5b1e3b8b`: Aligned kicker phrasing with §7 table.
- `0bd727e8`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `e7bfbeaf`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
