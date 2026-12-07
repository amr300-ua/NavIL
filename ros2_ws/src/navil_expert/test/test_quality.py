"""Pruebas del control de calidad de episodios."""

from navil_expert.quality import analizar_calidad
from navil_expert.reporting import construir_informe
import pytest


def crear_informe(resultados, duraciones, planificados=None):
    """Construye un informe de prueba."""
    episodios = [
        {
            'episode_id': f'prueba_{i:03d}',
            'outcome': resultado,
            'duration_sec': duracion,
        }
        for i, (resultado, duracion) in enumerate(
            zip(resultados, duraciones), 1
        )
    ]

    total = len(episodios) if planificados is None else planificados
    return construir_informe('prueba', 1, total, episodios)


def test_ejecucion_correcta():
    """Una ejecucion correcta no genera avisos."""
    informe = crear_informe(
        ['success', 'success'], [12.0, 15.0]
    )
    resultado = analizar_calidad(informe)

    assert resultado['status'] == 'ok'
    assert resultado['warnings'] == []


def test_detectar_fallos():
    """Detecta episodios fallidos."""
    informe = crear_informe(
        ['success', 'failed'], [12.0, 15.0]
    )
    resultado = analizar_calidad(informe)

    assert resultado['status'] == 'review'
    assert any('fallidos' in aviso for aviso in resultado['warnings'])


def test_detectar_ejecucion_incompleta():
    """Detecta que no se han ejecutado todos los objetivos."""
    informe = crear_informe(
        ['success'], [12.0], planificados=3
    )
    resultado = analizar_calidad(informe)

    assert any('incompleta' in aviso for aviso in resultado['warnings'])


def test_detectar_duracion_corta():
    """Identifica episodios que requieren revision por duracion."""
    informe = crear_informe(
        ['success'], [0.5]
    )
    resultado = analizar_calidad(informe, duracion_minima=2.0)

    assert resultado['status'] == 'review'
    assert any('corta' in aviso for aviso in resultado['warnings'])


def test_rechazar_contadores_incoherentes():
    """Rechaza informes con contadores inconsistentes."""
    informe = crear_informe(['success'], [12.0])
    informe['episodes_executed'] = 2

    with pytest.raises(ValueError, match='no son coherentes'):
        analizar_calidad(informe)
