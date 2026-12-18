"""Pruebas de carga de escenarios del módulo experto."""
import json
from unittest.mock import Mock

from navil_expert.trajectory_generator import (
    cargar_escenario,
    identificar_episodio,
    publicar_evento,
    puede_continuar_tras_fallo,
    validar_waypoints,
)
import pytest


def test_cargar_escenario_externo(tmp_path):
    """Comprueba la lectura de un YAML externo."""
    archivo = tmp_path / 'escenarios.yaml'

    archivo.write_text(
        'escenarios:\n'
        '  prueba:\n'
        '    waypoints:\n'
        '      - {x: 1.5, y: -2.0, yaw: 90}\n'
        '      - {x: 3.0, y: 1.0}\n',
        encoding='utf-8',
    )

    puntos = cargar_escenario('prueba', archivo)

    assert puntos == [
        (1.5, -2.0, 90.0),
        (3.0, 1.0, 0.0),
    ]


def test_escenario_inexistente(tmp_path):
    """Rechaza nombres que no están definidos."""
    archivo = tmp_path / 'escenarios.yaml'

    archivo.write_text(
        'escenarios:\n'
        '  prueba:\n'
        '    waypoints:\n'
        '      - {x: 0, y: 0}\n',
        encoding='utf-8',
    )

    with pytest.raises(ValueError, match='no encontrado'):
        cargar_escenario('otro', archivo)


def test_escenario_sin_objetivos(tmp_path):
    """Rechaza escenarios que no tienen waypoints."""
    archivo = tmp_path / 'escenarios.yaml'

    archivo.write_text(
        'escenarios:\n'
        '  vacio:\n'
        '    waypoints: []\n',
        encoding='utf-8',
    )

    with pytest.raises(ValueError, match='no tiene objetivos'):
        cargar_escenario('vacio', archivo)


def test_coordenadas_incompletas(tmp_path):
    """Detecta waypoints sin coordenadas obligatorias."""
    archivo = tmp_path / 'escenarios.yaml'

    archivo.write_text(
        'escenarios:\n'
        '  incompleto:\n'
        '    waypoints:\n'
        '      - {x: 1.0}\n',
        encoding='utf-8',
    )

    with pytest.raises(KeyError):
        cargar_escenario('incompleto', archivo)


@pytest.mark.parametrize(
    'punto, tipo_error, mensaje',
    [
        (
            {'x': float('nan'), 'y': 2.0},
            ValueError,
            'coordenadas no finitas',
        ),
        (
            {'x': 1.0, 'y': float('inf')},
            ValueError,
            'coordenadas no finitas',
        ),
        (
            {'x': True, 'y': 2.0},
            ValueError,
            'no se admiten booleanos',
        ),
        (
            {'x': 1.0},
            KeyError,
            'falta y',
        ),
    ],
)
def test_rechazar_waypoints_invalidos(punto, tipo_error, mensaje):
    """Comprueba que se rechazan objetivos incorrectos."""
    with pytest.raises(tipo_error, match=mensaje):
        validar_waypoints([punto])


def test_validar_waypoints_manuales():
    """Comprueba que los objetivos manuales se normalizan."""
    puntos = [
        [1, 2, 90],
        [-3.5, 0, 0],
    ]

    resultado = validar_waypoints(puntos)

    assert resultado == [
        (1.0, 2.0, 90.0),
        (-3.5, 0.0, 0.0),
    ]


def test_identificadores_unicos_en_repeticiones():
    """Comprueba seis episodios de tres repeticiones."""
    episodios = [
        identificar_episodio('prueba123', repeticion, indice, 2)
        for repeticion in range(1, 4)
        for indice in range(1, 3)
    ]

    numeros = [numero for numero, _ in episodios]
    identificadores = [identificador for _, identificador in episodios]

    assert numeros == [1, 2, 3, 4, 5, 6]
    assert len(set(identificadores)) == 6
    assert identificadores[0] == 'prueba123_001'
    assert identificadores[-1] == 'prueba123_006'


def test_evento_contiene_datos_de_repeticion():
    """Comprueba la información publicada para il_data."""
    publicador = Mock()
    nodo = Mock()
    nodo.get_clock.return_value.now.return_value.nanoseconds = (
        3_000_000_000
    )

    publicar_evento(
        publicador,
        nodo,
        'episode_start',
        'prueba123_003',
        'ruta_validada',
        1,
        2,
        -3.81,
        -0.725,
        0.0,
        repeticion=2,
        total_repeticiones=3,
    )

    publicador.publish.assert_called_once()

    mensaje = publicador.publish.call_args.args[0]
    datos = json.loads(mensaje.data)

    assert datos['event'] == 'episode_start'
    assert datos['episode_id'] == 'prueba123_003'
    assert datos['scenario'] == 'ruta_validada'
    assert datos['waypoint_index'] == 1
    assert datos['waypoint_total'] == 2
    assert datos['repetition'] == 2
    assert datos['repetitions_total'] == 3
    assert datos['stamp'] == 3.0
    assert datos['goal']['x'] == -3.81


@pytest.mark.parametrize(
    'permitir_continuar, objetivo_terminado, esperado',
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (False, False, False),
    ],
)
def test_continuacion_tras_fallo(
    permitir_continuar, objetivo_terminado, esperado
):
    """Comprueba las condiciones para continuar tras un fallo."""
    resultado = puede_continuar_tras_fallo(
        permitir_continuar,
        objetivo_terminado
    )

    assert resultado is esperado
