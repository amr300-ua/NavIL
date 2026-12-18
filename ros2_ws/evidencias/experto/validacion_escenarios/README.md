# Validación experimental de navil_expert

Fecha: 14/12/2026.
Equipo: LLIBRE4-11, laboratorio de la Universidad de Alicante.

## Entorno

- Ubuntu 24.04.
- ROS 2 Jazzy.
- Gazebo Harmonic.
- TurtleBot 4 Standard.
- Nav2 y AMCL.
- ROS_DOMAIN_ID=11.
- Mapa actualizado del almacén.
- Código base: commit 553c612.

## Resultados

| Escenario | Objetivos | Éxito | Tiempo simulado | Calidad |
|---|---:|---:|---:|---|
| pasillo_giro | 3/3 | 100 % | 94.695 s | OK |
| no_visto | 3/3 | 100 % | 79.422 s | OK |
| obstaculos | 3/3 | 100 % | 84.192 s | REVIEW |

Las ejecuciones finales completaron los nueve objetivos
según los resultados de la acción NavigateToPose de Nav2.

En obstaculos se introdujeron dos elementos físicos en Gazebo
que no estaban registrados en el mapa original: un cilindro
y una caja. Se utilizó la herramienta gz_tools de il_control.

La transformación aproximada map_to_world utilizada fue
(0.030, -0.188, 1.759 grados).

La advertencia de calidad del escenario obstaculos se debe
a la corta duración del primer episodio (0.624 segundos),
puesto que el robot ya estaba situado en el primer waypoint.

## Incidencias y soluciones

### Lecturas incorrectas del LiDAR

El sensor devolvía 640 distancias idénticas de 0.164 metros.

Se sustituyó ogre por ogre2 en el elemento render_engine de:

/opt/ros/jazzy/share/irobot_create_description/urdf/create3.urdf.xacro

Tras la modificación se obtuvieron 437 distancias finitas
diferentes en una lectura de 640 rayos.

### Fallos gráficos de Gazebo

Se produjeron cierres por errores de segmentación en la
interfaz gráfica, concretamente en libMinimalScene.so.

Se modificó el archivo:

/opt/ros/jazzy/share/turtlebot4_gz_bringup/launch/sim.launch.py

Se eliminó el argumento --gui-config y su ruta asociada,
y se sustituyó el argumento -r por -s -r.

Esto permitió ejecutar Gazebo en modo servidor y utilizar
RViz como interfaz de visualización.

### Localización

En el primer intento de pasillo_giro, el robot quedó
bloqueado junto a la estación de carga y perdió una
localización fiable.

Se solucionó desacoplando y alejando el robot mediante
teleoperación antes de inicializar AMCL.

Se utilizó config/localization_navil.yaml para la localización.

### Comandos de movimiento

La acción drive_distance generó comandos con marcas
temporales antiguas que fueron rechazados por el controlador.

Se canceló dicha acción y se utilizó teleop_twist_keyboard
con stamped y use_sim_time activados.

### Tiempo máximo de navegación

La simulación avanzaba considerablemente más despacio
que el tiempo real.

El primer intento de no_visto fue cancelado al alcanzar
el timeout de 600 segundos.

Se amplió el timeout a 1800 segundos y se completó el
escenario desde la posición alcanzada anteriormente.

## Pruebas automáticas

- 41 tests recopilados.
- 40 superados.
- 1 omitido (copyright).
- 0 errores.
- 0 fallos.
- 20 advertencias relacionadas con fork en Flake8.

## Limitaciones experimentales

- Se realizó una ejecución exitosa de cada escenario.
- El éxito se determina mediante el resultado de Nav2.
- No se registró una métrica independiente de colisiones.
- Se observaron discrepancias entre AMCL y la posición
  física de Gazebo.
- Los tiempos no son directamente comparables debido a
  las diferentes posiciones iniciales.
- El tiempo de no_visto no incluye el intento previo.
- Los cambios de configuración en /opt/ros se realizaron
  dentro del contenedor y deben reproducirse si se recrea.
- Los intentos fallidos se conservan como evidencias.

## Conclusión

El módulo navil_expert permite cargar escenarios YAML,
enviar objetivos secuenciales a Nav2, gestionar resultados
y cancelaciones, publicar eventos de episodios y generar
informes de ejecución.

Se ha comprobado su funcionamiento en los tres escenarios
de evaluación y mediante las pruebas automáticas del paquete.
