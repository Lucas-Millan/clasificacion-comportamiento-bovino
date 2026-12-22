# Clasificación de comportamiento bovino con acelerómetro: SVM vs. CNN-1D

Reconocimiento automático de cuatro comportamientos de una vaca (caminata, pastoreo, parada y echada) a partir del acelerómetro y el giroscopio de un collar.

Trabajo de Lucas Millan y Brian Molina en la Tecnicatura Universitaria en Inteligencia Artificial de la UNAHUR, con la tutoría de la Dra. Andrea Alejandra Rey.

## Resultados

Evaluación con validación cruzada agrupada por vaca: 5 particiones, siempre con 2 vacas de prueba que el modelo no vio.

| Modelo | Exactitud balanceada | Memoria | Tiempo por ventana |
|---|---|---|---|
| SVM | **0,851 ± 0,046** | 579 KB | 1,39 ms |
| CNN-1D | 0,818 ± 0,056 | **60,5 KB** | **0,70 ms** |

Con solo 5 particiones, la diferencia entre los dos modelos es una tendencia y no una diferencia estadísticamente significativa.

![Exactitud balanceada por experimento](figuras/comparacion_experimentos.png)

- **Lo que más pesó fue la entrada, no el modelo.** Con las mismas variables, SVM y CNN-1D rinden parecido (0,76 y 0,73).
- **La orientación del collar cambia en cada vaca.** Un ángulo calibrado por animal, sin usar etiquetas, bajó la confusión de echada con parada del 34 % al 15 %.
- **Prueba externa** con 6 vacas de otra raza y otro sensor, sin reentrenar: distingue activa de quieta (0,92 SVM, 0,85 CNN-1D), pero cae a 0,58 y 0,63 al separar caminata, pastoreo y parada.

![Matrices de confusión](figuras/e8_matrices.png)

## Datos

No se incluyen en el repositorio.

- Entrenamiento: [db-cow-walking](https://github.com/WASP-lab/db-cow-walking), 10 vacas Holstein, 10 Hz. Copiarlo en `data/Data sets 1 Github/`.
- Prueba externa: *Japanese Black Beef Cow Behavior Classification Dataset* ([Zenodo 5849025](https://zenodo.org/records/5849025)). Copiarlo en `Data sets 4/`.

Después de la limpieza quedan 267.811 muestras, divididas en 10.160 ventanas de 5 segundos con 50 % de solapamiento.

## Cómo reproducirlo

Python 3.11. PyTorch se instala aparte (ver `requirements.txt`).

```bash
pip install -r requirements.txt
python src/01_unificar.py      # une los CSV
python src/03_limpiar.py       # limpieza
python src/04_ventanear.py     # ventanas y variables
python src/05_folds.py         # particiones por vaca
python src/06_svm_cv.py        # SVM
python src/07_cnn_cv.py        # CNN-1D
python src/10_reporte.py       # métricas
```

Los experimentos (v1 a v10) se definen en `src/config.py`.
