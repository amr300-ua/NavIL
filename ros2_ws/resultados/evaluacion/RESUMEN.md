# NavIL — resultados (modo evaluacion)

Carpeta: `/home/developer/ros2_ws/resultados/evaluacion`

## Tests por paquete

| Paquete | Resultado |
|---|---|
| il_control | ✅ 67 passed |
| il_data | ✅ 21 passed |
| il_policy | ✅ 43 passed |
| navil_expert | ✅ 40 passed, 1 skipped, 20 warnings |

## Evaluación offline en test (un modelo)

MAE en m/s (v) y rad/s (w); *ref.* = MAE de predecir siempre la media.

| Modelo | Muestras | MAE v | ref. v | MAE w | ref. w | R² w | Acierto signo w | Latencia (ms) |
|---|---|---|---|---|---|---|---|---|
| models/ciclo2_mlp | 3223 | 0.070 | 0.104 | 0.130 | 0.129 | 0.037 | 0.692 | 0.80 |
| models/ciclo3_camara/cnn | 3223 | 0.100 | 0.104 | 0.148 | 0.129 | -0.069 | 0.542 | 2.97 |
| models/ciclo3_camara/cnn_camara | 3223 | 0.098 | 0.104 | 0.136 | 0.129 | 0.032 | 0.653 | 3.20 |
| models/ciclo3_camara/mlp_v2 | 3223 | 0.070 | 0.104 | 0.130 | 0.129 | 0.037 | 0.692 | 0.18 |

## Comparación MLP vs CNN con cámara (ciclo 3, mismo test)

**models/ciclo3_camara**

| Modelo | Arq. | Cámara | LiDAR | Parámetros | MAE v | MAE w | R² w | Acierto signo w | Latencia (ms) |
|---|---|---|---|---|---|---|---|---|---|
| mlp_v2 | mlp | no | sí | 36802 | 0.070 | 0.130 | 0.037 | 0.692 | 0.18 |
| cnn | cnn | sí | sí | 255586 | 0.100 | 0.148 | -0.069 | 0.542 | 2.92 |
| cnn_camara | cnn | sí | no | 244066 | 0.098 | 0.136 | 0.032 | 0.653 | 2.69 |

**models/ciclo4_rectas_giros**

| Modelo | Arq. | Cámara | LiDAR | Parámetros | MAE v | MAE w | R² w | Acierto signo w | Latencia (ms) |
|---|---|---|---|---|---|---|---|---|---|
| mlp | mlp | no | sí | 36930 | 0.022 | 0.061 | 0.478 | 0.783 | 0.29 |
| cnn | cnn | sí | sí | 255714 | 0.026 | 0.066 | 0.462 | 0.767 | 3.42 |
