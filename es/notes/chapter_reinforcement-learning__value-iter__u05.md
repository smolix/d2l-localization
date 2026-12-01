# Notes on chapter_reinforcement-learning/value-iter.md#u05 (codex gpt-6.2-astra (low))

06be0f27: La ecuación aclara el alcance de la última frase inglesa. La cantidad que se añade a la recompensa esperada es $0.3$ multiplicado por la probabilidad de acercarse a la meta.
114450e4, 1795567c, e4faffb7: Las decisiones de página daban dos formas para «shaped reward». Se unifica el texto de la unidad con «recompensa modificada», la forma que ya predominaba en la prosa.
075d9f66: El original llama «lineal» a la contracción. La fórmula incluye un término de recompensa independiente de la función de valor, por lo que el operador es afín en general. La ecuación de punto fijo sí es un sistema lineal. Se mantiene «afín» en la traducción.
- 9ca2e4b1 aclara que el certificado acota el error de la iteración de valores.
- a4f5ad35, d001c7e5 y 93c77c3d explicitan el supuesto de estados terminales absorbentes que usa la demostración. 9d3d887d explica la condición para un simulador que se detiene al llegar a un estado terminal.
