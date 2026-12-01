# Notes on chapter_optimization/practice.md#u01 (codex gpt-6.2-astra (low))

- 0b1217c4: Falso positivo de «numbers not found: 3». El 3 se conserva en el identificador «Llama 3 405B», copiado literalmente. La agrupación de millares no se aplica a los identificadores.
- 39b19ec8: «$540$ mil millones» conserva la cifra protegida y expresa la magnitud de «$540$ billion».
- 6ff92b20: «constant or non-zero» incluye literalmente una tasa constante igual a cero. La traducción sigue la condición que explicita 676ebd52: la tasa debe ser distinta de cero para que persistan las fluctuaciones.
- f6379990: `test_acc` usa `val_dataloader()`. El original llama a esta métrica «validation accuracy» en 4696c73e y «test accuracy» en f6379990, 5d7c9265, abd3eb0a, 683d83ae y 66fec9d0. Se conservan esas denominaciones. Conviene verificar cuál corresponde a la partición empleada.
- 48e67730: El recorte elemento a elemento puede producir la dirección de un vector de signos cuando se saturan todas las componentes no nulas. El original presenta ese efecto como general y la traducción conserva el matiz «puede».
- 62dc0546, 9e916c15, 65914da3 y bcd57174: Se conservan las expresiones matemáticas protegidas en las que una desigualdad precede a un intervalo. El original deja ambiguo qué extremo fija el umbral.
- 4e44306d y 3a478c34: Para la misma configuración, el cuerpo da una pérdida de aproximadamente 1.61 a 1.64 nats y la diapositiva da 1.61 a 1.63 nats. Se conservan ambos intervalos.
- 8b30696d: El 30 % corresponde a la caída inicial de la tasa efectiva. El aporte del pico decae durante los pasos siguientes y la tasa se recupera gradualmente. La traducción distingue la caída inicial de la duración aproximada del efecto.
- d11d8b7f: Se precisa qué propiedad se conserva, según el ejercicio de la página. El gradiente de la penalización puede cambiar las probabilidades. La invariancia de la función softmax ante un desplazamiento uniforme de los logits se conserva.
- 4696c73e, f6379990 y 683d83ae. El original sitúa el inicio de la EMA después de la época 5 en 4696c73e y en la época 5 en los otros dos bloques. Se conserva la distinción. Puede corresponder a una diferencia entre contar épocas completadas e indexarlas desde cero.
- 0b1217c4. La descripción de la programación agrupa dos perfiles. La sección de programación distingue el decaimiento cosenoidal de WSD, que incluye una meseta entre el calentamiento y el enfriamiento.
