
# NavIL Expert - Generación de demostraciones con Nav2

## 1. Descripción

`navil_expert` es un paquete ROS 2 Jazzy que permite generar
demostraciones de navegación autónoma de un TurtleBot 4 en Gazebo,
utilizando Nav2 como controlador experto.

Forma parte del proyecto NavIL de aprendizaje por imitación.

## 2. Funcionalidades

- Envío de objetivos individuales a Nav2.
- Ejecución secuencial de múltiples objetivos.
- Configuración de escenarios mediante YAML.
- Identificación de episodios de navegación.
- Publicación de eventos de inicio, éxito y fallo.
- Comunicación del objetivo con los demás módulos.

## 3. Estructura

```text
navil_expert/
├── config/
│   └── scenarios.yaml
├── navil_expert/
│   ├── __init__.py
│   ├── goal_sender.py
│   └── trajectory_generator.py
├── package.xml
├── setup.py
└── README.md
```

## 4. Requisitos

- ROS 2 Jazzy.
- Gazebo con TurtleBot 4.
- Nav2 y localización AMCL.
- Mapa del entorno.
- Python 3 con PyYAML.

Las instrucciones para recuperar el entorno Docker universitario
se encuentran en `docs/INSTRUCCIONES_ENTORNO.md`, en la raíz del proyecto.

## 5. Compilación

Desde el contenedor Docker:

```bash
source /opt/ros/jazzy/setup.bash
cd ~/ros2_ws

colcon build --packages-select navil_expert --symlink-install

source install/setup.bash
```

## 6. Preparar la navegación

Antes de utilizar este paquete deben estar ejecutándose:

1. Gazebo con TurtleBot 4.
2. AMCL con el mapa del almacén.
3. RViz, con la posición inicial indicada mediante 2D Pose Estimate.
4. Nav2, con sus servidores activos.

Todos deben utilizar tiempo simulado.

## 7. Enviar un objetivo individual

```bash
ros2 run navil_expert goal_sender \
  --x -3.810 \
  --y -0.725 \
  --yaw 0 \
  --ros-args -p use_sim_time:=true
```

Los valores X e Y se expresan en metros en el marco `map`.
El ángulo `yaw` se introduce en grados.

El nodo espera la respuesta de Nav2 e informa del resultado.

## 8. Ejecutar varios objetivos manualmente

```bash
ros2 run navil_expert trajectory_generator \
  --waypoint -3.810 -0.725 0 \
  --waypoint -1.372 2.218 0 \
  --ros-args -p use_sim_time:=true
```

Los objetivos se ejecutan en orden.

Si un objetivo falla, se interrumpe la secuencia.

## 9. Ejecutar escenarios YAML

Los escenarios se definen en `config/scenarios.yaml`.

Ejemplo:

```yaml
escenarios:
  ruta_validada:
    descripcion: "Ruta de dos objetivos"
    waypoints:
      - x: -3.810
        y: -0.725
        yaw: 0.0
      - x: -1.372
        y: 2.218
        yaw: 0.0
```

Para ejecutarlo:

```bash
ros2 run navil_expert trajectory_generator \
  --scenario ruta_validada \
  --ros-args -p use_sim_time:=true
```

Los escenarios disponibles son:

- `ruta_validada`: 2 objetivos, validado en Gazebo.
- `ida_vuelta`: 3 objetivos, validado en Gazebo.
- `orientaciones`: 3 objetivos con distintos giros, validado en Gazebo.
- `ruta_ampliada`: 4 objetivos; ejecución parcial probada en Gazebo.

Para cargar directamente el YAML del repositorio se utiliza
`--scenarios-file src/navil_expert/config/scenarios.yaml`.


## 10. Interfaces ROS 2

### Acción /navigate_to_pose

Tipo: `nav2_msgs/action/NavigateToPose`

Permite enviar destinos a Nav2 y recibir el resultado de cada
navegación.

### Tópico /navil/goal_pose

Tipo: `geometry_msgs/msg/PoseStamped`

Publica la pose del objetivo cuando Nav2 lo acepta.

Se utiliza un tópico propio para evitar que Nav2 reciba una
segunda solicitud de navegación a través de `/goal_pose`.

### Tópico /navil/episode_event

Tipo: `std_msgs/msg/String`

Contiene un JSON con información del episodio.

Eventos posibles:

- `episode_start`
- `episode_success`
- `episode_failed`

Ejemplo:

```json
{
  "event": "episode_start",
  "episode_id": "33f23ed2_001",
  "scenario": "ruta_validada",
  "waypoint_index": 1,
  "waypoint_total": 2,
  "stamp": 123.45,
  "goal": {
    "x": -3.81,
    "y": -0.725,
    "yaw_deg": 0.0
  }
}
```

El campo `stamp` representa tiempo ROS en segundos.

Cada objetivo se considera un episodio independiente.
El identificador comparte prefijo entre episodios de una
misma ejecución.

El evento de inicio se publica antes de solicitar el objetivo
a Nav2. No representa necesariamente el instante exacto
en que Nav2 empieza a mover el robot.

Para escuchar los eventos:

```bash
ros2 topic echo /navil/episode_event
```

El publicador utiliza QoS reliable y transient local.
Los suscriptores deben estar conectados antes de iniciar
la ruta para asegurar la recepción de los eventos desde
el comienzo. Los eventos no se guardan permanentemente.

## 11. Integración con il_data

El módulo de recopilación de datos deberá:

- Suscribirse a `/navil/goal_pose`.
- Suscribirse a `/navil/episode_event`.
- Asociar los datos grabados al `episode_id`.
- Utilizar los eventos de inicio y finalización para
  delimitar cada demostración.

Se ha probado la integración básica con il_data: un episodio grabado y convertido a 577 muestras válidas, sin descartes. La generación del dataset definitivo sigue pendiente.

## 12. Pruebas realizadas

Se ha verificado:

- Envío de objetivos individuales mediante GoalSender.
- Navegación secuencial a dos destinos.
- Carga y ejecución del escenario `ruta_validada`.
- Publicación y recepción de los cuatro eventos
  correspondientes a dos episodios completados.

Todas estas pruebas se realizaron en el entorno
universitario con ROS 2 Jazzy, Gazebo y TurtleBot 4.

## 13. Mejoras del ciclo 3

El generador incorpora las siguientes opciones:

- `--repetitions N`: repetir los objetivos N veces.
- `--goal-timeout SEGUNDOS`: limitar el tiempo por objetivo.
- `--continue-on-failure`: continuar tras un fallo cuando Nav2
  haya confirmado que el objetivo ha terminado.
- `--scenarios-file RUTA`: cargar escenarios desde otro YAML.

Cada episodio dispone de un identificador único y publica
eventos de inicio, éxito o fallo.

### Validaciones realizadas

- Ejecución satisfactoria de ruta_validada, ida_vuelta y orientaciones.
- Repeticiones automáticas con identificadores únicos.
- Pruebas automáticas de escenarios, eventos y timeouts.
- Integración básica con el grabador de il_data.

### Validación real en Gazebo

- `ruta_ampliada`: dos objetivos alcanzados, uno abortado y uno no ejecutado.
- Punto C `(12.355, 2.934)`: alcanzado correctamente en una segunda ejecución.
- `--continue-on-failure`: validado con cancelación por timeout y continuación exitosa.
- Pendiente: completar los cuatro objetivos de `ruta_ampliada`.

## 14. Mejoras del ciclo 4

### Previsualizacion de escenarios

El argumento `--dry-run` permite validar y mostrar todos los
objetivos y repeticiones sin inicializar ROS 2 ni enviar
objetivos a Nav2.

Ejemplo:

```bash
ros2 run navil_expert trajectory_generator \
  --scenario ruta_ampliada \
  --repetitions 2 \
  --dry-run
```

### Metricas de episodios

Los eventos finales publicados en `/navil/episode_event`
incorporan dos campos adicionales:

- `outcome`: `success` o `failed`.
- `duration_sec`: duracion del episodio en segundos de tiempo ROS.

La duracion incluye la espera de Nav2 y la navegacion,
no solamente el movimiento del robot.

Los campos existentes se conservan para mantener la
compatibilidad con los consumidores de los eventos.

### Pruebas

Se han añadido pruebas automatizadas del modo dry-run,
las repeticiones y los eventos de exito y fallo.

El paquete dispone de 41 pruebas contabilizadas, sin fallos
y con una omitida.

### Informes automaticos de ejecucion

El argumento `--report-file` permite guardar los resultados de
una ejecucion en un archivo JSON.

Ejemplo:

```bash
ros2 run navil_expert trajectory_generator \
  --scenario ruta_validada \
  --report-file informes/ruta_validada.json \
  --ros-args -p use_sim_time:=true
```

El informe incluye:

- Escenario y numero de repeticiones.
- Episodios planificados y ejecutados.
- Numero de exitos y fallos.
- Tasa de exito.
- Duracion total y media en segundos de tiempo ROS.
- Identificador, objetivo y resultado de cada episodio.

Si la ruta se interrumpe, se guarda un informe parcial.
El argumento `--report-file` no se utiliza con `--dry-run`.

Las pruebas automatizadas verifican los informes de ejecuciones
exitosas y fallidas sin requerir Gazebo.

### Comparacion de informes

La herramienta `compare_reports` permite comparar los resultados
de dos o mas ejecuciones del experto.

Uso:

    ros2 run navil_expert compare_reports \
      informes/ruta_1.json \
      informes/ruta_2.json

Para cada informe muestra:

- Nombre del archivo y escenario.
- Episodios ejecutados frente a planificados.
- Tasa de exito en porcentaje.
- Duracion media de los episodios en segundos.

Si los informes pertenecen a escenarios diferentes o contienen
distintas cantidades de episodios planificados, se muestra un aviso.

La comparacion permite detectar diferencias de rendimiento
entre ejecuciones y escenarios.

Esta herramienta no necesita Gazebo ni Nav2 para analizar
informes previamente generados.

Se han añadido pruebas automatizadas de comparacion,
validacion de argumentos y visualizacion de resultados.

### Control de calidad de las demostraciones

El modulo `quality.py` analiza automaticamente los informes
generados por `trajectory_generator`.

Comprueba:

- Si se han ejecutado todos los episodios planificados.
- Si existen episodios fallidos.
- Si hay episodios con duraciones anormalmente cortas.
- Si los contadores del informe son coherentes.

Los informes JSON incorporan el campo `quality`, que contiene:

- `status`: `ok` o `review`.
- `warnings`: lista de avisos detectados.
- `episodes_checked`: numero de episodios analizados.

La duracion minima es de 2 segundos por defecto y puede
configurarse al llamar a construir_informe().

Los avisos no descartan automaticamente las demostraciones.
Sirven para identificar ejecuciones que requieren revision.

El control de calidad no sustituye la validacion de las
muestras del dataset realizada por il_data.


## 15. Integración real con il_data (diciembre de 2026)

Se ha validado una demostración completa con Nav2 y TurtleBot 4 en Gazebo.

- Episodio: `bc23fdd2_001`.
- Resultado: `success`.
- Duración de navegación: aproximadamente 77,24 segundos simulados.
- Comandos de velocidad grabados: 2307.
- Muestras NPZ generadas: 2306.
- Muestra descartada: 1 (`missing_goal`).
- Formato: `scan (N,90)`, `goal (N,2)`, `v`, `w`, `episode_id`.

El dataset cumple el contrato estructural de `il_policy`.
Se detectó un comando posterior al final del episodio, por lo que
se recomienda filtrar temporalmente los datos para el entrenamiento
definitivo.

Las evidencias están en `ros2_ws/evidencias/experto/`:

- `navegacion_nav2/ruta_ampliada.json`: recorrido por cuatro posiciones del almacén.
- `navegacion_nav2/continuar_tras_fallo.json`: un objetivo falla y el generador continúa con el siguiente.
- `integracion_il_data/informe_episodio.json` y `episodio.metadata.json`: demostración completa grabada y convertida por `il_data`.

## Validación final de escenarios

Se han completado los escenarios pasillo_giro, no_visto
y obstaculos, con 9 de 9 objetivos alcanzados según Nav2
en las ejecuciones finales.

Las pruebas automáticas del paquete obtuvieron 40 tests
superados, 1 omitido y ningún fallo.

Los informes JSON, las incidencias, los resultados de los
tests y las limitaciones experimentales están disponibles en:

[Validación experimental](../../evidencias/experto/validacion_escenarios/README.md)
