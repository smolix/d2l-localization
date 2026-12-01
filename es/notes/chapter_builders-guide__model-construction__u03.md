# Notes on chapter_builders-guide/model-construction.md#u03 (codex gpt-6.2-astra (medium), 2026-11-30 21:40 UTC)

- 132156e8, 550b8fd7: la descripción del resumen presupone que cada módulo hijo ocupa una sola posición. El ejercicio muestra la salvedad: al compartir un hijo, varias rutas pueden llevar al mismo parámetro.
- 41107b3c: conviene comprobar si la definición de `PlainListMLP` inicializa cada capa en el constructor. El texto anterior indica que en Gluon estas capas requieren inicialización individual. Si el constructor la omite, la primera pasada del ejercicio falla antes de llegar a `net.cast('float64')`.
- 41107b3c, fc6800b8, 8d744c06 y e4d31e2a: las decisiones previas dan «lista común» y «lista ordinaria» para la misma lista de Python. Se conserva «lista común» en los ejercicios, en consonancia con el título «Capas en una lista común».
