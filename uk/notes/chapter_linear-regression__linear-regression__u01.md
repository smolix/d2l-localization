# Notes on chapter_linear-regression/linear-regression.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 03:48 UTC)

- 4a372166: Хибне попередження щодо bias. Тут $b$ є вільним членом регресії, як передбачає настанова для intercept.
- 835ae5b7: Хибне попередження щодо bias. Стовпець одиниць дає змогу включити вільний член регресії до вектора ваг.
- 84734df4: В оригіналі залишок названо вертикальною відстанню. Формула й означення в 9373ca6a задають вертикальну різницю зі знаком, що й передано в перекладі.
- 9c1433cd: Твердження про інваріантність уточнено. Нормування усуває пряме масштабування із числом прикладів, але додавання інших прикладів може змінити середні втрати й градієнти.
- 5d02493e: Межа для субградієнта стосується окремого доданка до усереднення та похідної за передбаченням. Внесок у субградієнт за параметрами залежить також від ознак. В оригіналі ці умови не зазначено.
- e1970266: Твердження про розв’язок найменшої норми для виродженої матриці залежить від реалізації. Такий результат може дати відповідний алгоритм на основі ранговиявного QR-розкладу. Переклад зберігає формулювання джерела.
- `c7eea090`: Restored colon introducing display equation
- `a2a0b3c9`: Natural academic phrasing and colon introducing display equation
- `0c9479d2`: Restored colon introducing display equation
- `6bbf30e3`: Removed duplicate English gloss in file (§6) and restored colon before display equation
- `1f3914e9`: Aligned 'cost -> функція витрат' per style.md §9 and restored colon before display equation
- `972a26e2`: Restored colon before display equation
