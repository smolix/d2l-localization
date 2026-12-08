# Notes on chapter_builders-guide/gpus-devices-memory.md#u03 (codex gpt-6.2-sol (medium), 2026-11-29 04:31 UTC)

- f6b3a4c8, 6f6eea49: Уточнено, що $784 \times 256$ — розмір найбільшої матриці ваг.
- f90988b2: У наведеному прикладі `prepare_model` переносить модель лише в MXNet і PyTorch. Для TensorFlow і JAX комірка перевизначає тільки `prepare_batch`.
- 848dadc6: Англійське формулювання називає MLP чотиришаровим. За архітектурою з указаного підрозділу 1024 — розмір входу, три приховані шари мають ширину 4096, а четвертий шар має 10 виходів.
- `d2aef107`: §4/§6: remove stray comma and duplicate English gloss
- `8157a5e5`: §5: write 4-digit prose integer ungrouped
- `7185e946`: §7: remove pronoun ви on slide
- `4a47e46c`: §7: remove pronoun ви on slide
