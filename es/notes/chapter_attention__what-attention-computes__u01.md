# Notes on chapter_attention/what-attention-computes.md#u01 (codex gpt-6.2-astra (low))

5483a8f3, 884a1a25, fe47a2e6, 2cc4a47a: El original abrevia la cota de rango como «rank-d_h». La factorización solo garantiza un rango de como máximo $d_h$, como indican a0c5bf54 y 4a6019dd.
5483a8f3, da2791f3, cae5455d, e2490500, aa649f97: La introducción y el pie de diapositiva describen la composición de dos cabezas. La explicación por capas llama «cabeza de inducción» a la cabeza del segundo bloque que aprovecha esa composición. Se conserva la distinción del original.
fd2b32de, 9f9025b6: «Nothing has repeated yet» se refiere al patrón como tal. Los tokens individuales sí pueden repetirse por azar dentro del primer período, como explican dad9bbc2 y 3fccc64c.
8fb72da2, 5483a8f3, 0f0d95f2: Si el chequeo exige «cabezal» para toda aparición de «head», la coincidencia es léxica. «Cabeza» designa la operación de atención y «cabezal de salida» designa el componente que produce los logits.
- En 5483a8f3 y d1b9888c, «a partir del contenido» precisa el alcance del resultado de dos capas y lo enlaza con el experimento de desplazamiento fijo de b3b2bfad.
