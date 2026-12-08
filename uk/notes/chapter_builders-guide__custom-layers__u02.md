# Notes on chapter_builders-guide/custom-layers.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 04:31 UTC)

- 09f4acb5: Хибне попередження «numbers not found: 0.01». У прозі вжито десяткову кому згідно з українським стилем (0,01).
- 49b5cb73, 2b442889: Пару з виходом і правилом зворотного проходу повертає функція, до якої застосовують декоратор. Таку поведінку показано у фрагменті коду.
- 7a0d7179: Ваги завантажуються в лінійний шар нової моделі, яка містить новий шар випадкових ознак. Формулювання узгоджено з кодом.
- c9a34505: Скінченна різниця дає нуль, якщо обидві точки лежать на тій самій сходинці. По різні боки від стрибка різниця може бути ненульовою.
- 78452938: У півцілих точках округлення має розрив, тож похідна в цих точках не визначена.
- 028570e3: Завершальний шар RMSNorm спільний для всієї моделі, як випливає з підрахунку в 8917d87d.
- 3c243253: Нереєстрована матриця не потрапляє до збереженого стану. Збій під час обчислень спричиняють тензори на різних пристроях.
- `03ff3ec5`: §6: remove duplicate English gloss in file
- `ef8a0dc2`: §4: remove stray comma between subject and predicate
- `3dc0468a`: §6: keep only acronym STE on second mention in file
- `47021609`: §7: noun-phrase slide lead-in
- `5dfdc939`: §7: impersonal slide phrasing
- `3513c4f8`: §7: concise noun-phrase slide lead-in without 1PL verbs
- `0976dd65`: §7: direct declarative slide bullet
- `334a130d`: §7: concise non-1PL slide explanation
