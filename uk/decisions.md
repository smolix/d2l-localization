# Decisions log: Українська (uk)

Binding like a verified glossary entry (TRANSLATING.md §7). The lexicon below has one line per English term and sense, `- english / variant (sense) → term — note`; a work file shows only the lines whose English occurs in its unit. `l10n apply` appends a section per unit after the lexicon; each chapter's editorial pass folds them in with `bin/l10n fold uk <lines>` (DESIGN.md §5).

## Lexicon

<!-- l10n:lexicon -->
- Advanced (part title) → Поглиблені теми
- agentic AI → агентний ШІ
- alignment (language model behavior) → узгодження з намірами людини
- Attic (part title) → Архів
- automatic speech recognition / ASR → автоматичне розпізнавання мовлення
- backend (framework-specific implementation) → реалізація для вибраного фреймворку — Стосується реалізації супровідної бібліотеки `d2l`.
- Basics (part title) → Основи
- benchmark (standardized evaluation) → контрольний тест
- cell (notebook) → комірка
- cloud instance → хмарний екземпляр
- computation graph → граф обчислень
- convolutional network → згорткова мережа
- corruption process (diffusion models) → процес спотворення
- CPU → центральний процесор
- data curation → добір і підготовка даних
- deep learning → глибоке навчання
- distributed training → розподілене навчання
- Dive into Deep Learning (book title) → Занурення в глибоке навчання
- divergence (comparing distributions) → дивергенція
- flow (generative modeling) → потік
- flow model / flow-based generative model → потокова модель — Use «потокова генеративна модель» where the English explicitly says generative.
- generalization bound → межа узагальнення
- generative adversarial network / GAN → генеративна змагальна мережа
- generative modeling → генеративне моделювання
- hardware acceleration → апаратне прискорення
- hosted notebook → блокнот на віддаленому сервері
- Image Models (part title) → Моделі зображень
- interpretability → інтерпретованість
- Language Models (part title) → Мовні моделі
- lock file (package dependencies) → файл із фіксованими версіями залежностей
- machine learning → машинне навчання
- Mathematics for Deep Learning (part title) → Математика для глибокого навчання
- natural language processing / NLP → обробка природної мови
- numerical computing → чисельні обчислення
- optimization schedule → графік оптимізації
- optimizer → оптимізатор
- output (notebook cell) → результат виконання
- post-training → післянавчання
- preference (language model alignment) → уподобання
- pretrained model → попередньо навчена модель
- PRNG key → ключ генератора псевдовипадкових чисел
- pull request → запит на злиття
- semi-supervised learning → напівкероване навчання
- sequence model → модель послідовностей
- serving / model serving (inference) → обслуговування запитів до моделі
- state space model → модель простору станів
- statistical estimation → статистичне оцінювання
- statistical inference → статистичне висновування
- time series → часовий ряд
- Tools for Deep Learning (part title) → Інструменти для глибокого навчання
- virtual environment (Python) → віртуальне середовище
- wheel (Python distribution) → пакет формату wheel
<!-- l10n:lexicon-end -->
