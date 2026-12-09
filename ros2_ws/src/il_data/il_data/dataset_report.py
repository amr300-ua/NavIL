"""Une episodios en un dataset del Ciclo 3 y genera su informe de calidad.

Entrada: una carpeta con ``episodio_XXX.npz`` y, al lado,
``episodio_XXX.metadata.json`` (lo crea ``navil-bag-to-dataset``).

Salida (carpeta ``dataset_ciclo3/``)::

    dataset.npz        # claves v1 (+ image si todos los episodios son v2)
    metadata.json      # procedencia: episodios, escenarios, ids, cámara...
    estadisticas.json  # calidad: muestras, descartes, balance por escenario

Los episodios que no terminaron en ``success`` NO entran en dataset.npz (clonar
un fallo enseña a fallar) pero se listan en metadata.json para analizarlos.

Juntamos todos los episodios.

Estructura de salida:
dataset_ciclo3/
│
├── dataset.npz -> contiene todas las muestras combinadas.
├── metadata.json -> conserva la procedencia de los episodios y escenarios.
├── estadisticas.json -> contiene estadísticas de calidad.
└── muestras.png -> permite visualizar una selección de imágenes.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .dataset_io import cargar_npz, validar_arrays_dataset, version_contrato


def _leer_json(ruta: Path) -> dict[str, Any]:
    if not ruta.exists():
        return {}
    return json.loads(ruta.read_text(encoding="utf-8"))


def _estadisticas(valores: np.ndarray) -> dict[str, float]:
    return {
        "min": float(valores.min()),
        "mean": float(valores.mean()),
        "max": float(valores.max()),
    }


def combinar_episodios(
    carpeta: str | Path,
    salida: str | Path,
    incluir_no_exitosos: bool = False,
    escenarios_excluidos: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Combina episodios .npz en ``salida/dataset.npz`` + metadata + estadísticas.

    ``escenarios_excluidos`` permite reservar escenarios (p. ej. ``no_visto``)
    para evaluación: se listan en metadata.json pero no entran en el NPZ.
    """
    carpeta, salida = Path(carpeta), Path(salida)
    rutas = sorted(carpeta.glob("*.npz"))
    if not rutas:
        raise ValueError(f"No hay archivos .npz en {carpeta}")
    salida.mkdir(parents=True, exist_ok=True)
    if (salida / "dataset.npz").exists():
        raise FileExistsError(f"Ya existe {salida / 'dataset.npz'}")

    episodios: list[dict[str, Any]] = []
    incluidos: list[dict[str, np.ndarray]] = []
    ids_vistos: dict[int, str] = {}
    versiones: set[str] = set()
    descartes: dict[str, int] = {}
    acciones = 0
    camara: dict[str, Any] = {}

    for ruta in rutas:
        datos = cargar_npz(ruta)
        meta = _leer_json(ruta.with_suffix(".metadata.json"))
        id_npz = int(datos["episode_id"][0])
        if np.unique(datos["episode_id"]).size != 1:
            raise ValueError(f"{ruta.name}: contiene más de un episodio")
        if id_npz in ids_vistos:
            raise ValueError(
                f"episode_id {id_npz} repetido en {ruta.name} y {ids_vistos[id_npz]}: "
                "usa --episode-id distintos al grabar (p. ej. START_ID)"
            )
        ids_vistos[id_npz] = ruta.name
        resultado = meta.get("outcome", "unknown")
        escenario = meta.get("scenario") or "desconocido"
        motivo_exclusion = None
        if escenario in escenarios_excluidos:
            motivo_exclusion = "escenario_reservado"
        elif resultado != "success" and not incluir_no_exitosos:
            motivo_exclusion = f"outcome_{resultado}"
        episodios.append(
            {
                "file": ruta.name,
                "episode_id": id_npz,
                "source_episode_id": meta.get("source_episode_id", str(id_npz)),
                "scenario": escenario,
                "outcome": resultado,
                "samples": len(datos["v"]),
                "contract_version": version_contrato(datos),
                "included": motivo_exclusion is None,
                "excluded_reason": motivo_exclusion,
            }
        )
        if motivo_exclusion:
            continue
        versiones.add(version_contrato(datos))
        incluidos.append(datos)
        acciones += int(meta.get("action_count", len(datos["v"])))
        for motivo, n in meta.get("discarded_by_reason", {}).items():
            descartes[motivo] = descartes.get(motivo, 0) + int(n)
        if "image" in datos:
            camara = {
                "image_topic": meta.get("image_topic"),
                "image_shape": meta.get(
                    "image_shape", list(datos["image"].shape[1:])
                ),
                "image_color_order": meta.get("image_color_order", "RGB"),
                "max_image_age_seconds": meta.get("max_image_age_seconds"),
            }

    if not incluidos:
        raise ValueError("Ningún episodio cumple los criterios para entrar en el dataset")
    if len(versiones) > 1:
        raise ValueError(
            "Mezcla de episodios v1 y v2: regenera todos con --camera-topic "
            "o ninguno, para no perder imágenes"
        )

    claves = list(incluidos[0])
    combinado = {k: np.concatenate([d[k] for d in incluidos]) for k in claves}
    total = validar_arrays_dataset(combinado)
    with (salida / "dataset.npz").open("wb") as f:
        np.savez_compressed(f, **combinado)

    por_escenario: dict[str, dict[str, int]] = {}
    for e in episodios:
        if e["included"]:
            s = por_escenario.setdefault(e["scenario"], {"episodes": 0, "samples": 0})
            s["episodes"] += 1
            s["samples"] += e["samples"]

    metadata = {
        "contract_version": versiones.pop(),
        "keys": sorted(combinado),
        **camara,
        "episode_count": sum(e["included"] for e in episodios),
        "sample_count": total,
        "id_map": {e["source_episode_id"]: e["episode_id"] for e in episodios},
        "episodes": episodios,
    }
    inactivas = (np.abs(combinado["v"]) < 0.01) & (np.abs(combinado["w"]) < 0.01)
    estadisticas = {
        "sample_count": total,
        "episode_count": metadata["episode_count"],
        "excluded_episodes": [e for e in episodios if not e["included"]],
        "samples_per_scenario": por_escenario,
        "action_count": acciones,
        "valid_percentage": 100.0 * total / acciones if acciones else 0.0,
        "discarded_by_reason": descartes,
        "idle_sample_fraction": float(inactivas.mean()),
        "v_meters_per_second": _estadisticas(combinado["v"]),
        "w_radians_per_second": _estadisticas(combinado["w"]),
        "goal_distance_meters": _estadisticas(combinado["goal"][:, 0]),
        "scan_min_meters": float(combinado["scan"].min()),
    }
    if "image" in combinado:
        estadisticas["image_mean_std_0_255"] = float(
            combinado["image"].reshape(total, -1).std(axis=1).mean()
        )
    for nombre, contenido in (("metadata.json", metadata), ("estadisticas.json", estadisticas)):
        (salida / nombre).write_text(
            json.dumps(contenido, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return estadisticas


def guardar_muestras_png(
    npz: str | Path, png: str | Path, cantidad: int = 8, semilla: int = 0
) -> Path:
    """Guarda una rejilla de muestras (imagen + v, w, objetivo) para inspección visual."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    datos = cargar_npz(npz)
    if "image" not in datos:
        raise ValueError("El dataset es v1: no tiene imágenes que visualizar")
    n = len(datos["v"])
    rng = np.random.default_rng(semilla)
    indices = np.sort(rng.choice(n, size=min(cantidad, n), replace=False))
    columnas = min(4, len(indices))
    filas = -(-len(indices) // columnas)
    figura, ejes = plt.subplots(filas, columnas, figsize=(3 * columnas, 3.3 * filas), squeeze=False)
    for eje in ejes.ravel():
        eje.axis("off")
    for eje, i in zip(ejes.ravel(), indices):
        eje.imshow(datos["image"][i])
        eje.set_title(
            f"ep {int(datos['episode_id'][i])} #{i}\n"
            f"v={datos['v'][i]:.2f} w={datos['w'][i]:.2f}\n"
            f"obj {datos['goal'][i, 0]:.1f} m, {np.degrees(datos['goal'][i, 1]):.0f}°",
            fontsize=8,
        )
    figura.tight_layout()
    ruta = Path(png)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta, dpi=120)
    plt.close(figura)
    return ruta


def main() -> None:
    parser = argparse.ArgumentParser(description="Combina episodios y genera informes de calidad.")
    parser.add_argument("carpeta", help="Carpeta con episodio_XXX.npz (+ .metadata.json)")
    parser.add_argument("salida", help="Carpeta de salida (p. ej. data/dataset_ciclo3)")
    parser.add_argument("--include-failed", action="store_true", help="Incluye episodios no exitosos")
    parser.add_argument(
        "--exclude-scenario", action="append", default=[],
        help="Escenario reservado para evaluación (repetible), p. ej. no_visto",
    )
    parser.add_argument("--preview", type=int, default=0, help="Guarda N muestras en muestras.png")
    args = parser.parse_args()
    est = combinar_episodios(
        args.carpeta, args.salida, args.include_failed, tuple(args.exclude_scenario)
    )
    print(f"Dataset: {est['sample_count']} muestras, {est['episode_count']} episodios")
    print(f"Por escenario: {est['samples_per_scenario']}")
    if args.preview:
        print("Vista previa:", guardar_muestras_png(Path(args.salida) / "dataset.npz",
                                                    Path(args.salida) / "muestras.png", args.preview))


if __name__ == "__main__":
    main()
