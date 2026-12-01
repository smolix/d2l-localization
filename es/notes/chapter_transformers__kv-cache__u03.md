# Notes on chapter_transformers/kv-cache.md#u03 (codex gpt-6.2-astra (low), 2026-12-01 03:29 UTC)

- 3ef60c5b: El aviso sobre «batch size» es un falso positivo. «Tamaño máximo del lote» conserva el término «tamaño del lote» con el adjetivo intercalado.
- 84ebd5d7: El título menciona INT8 y FP8, pero la consigna compara cuantización entera de 8 y 4 bits. Se conserva el título original. La fórmula devuelve el vector reconstruido en la escala original y deja sin definir el caso del vector nulo, para el que el factor de escala es cero.
