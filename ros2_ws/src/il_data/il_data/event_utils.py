"""Utilidades para interpretar eventos de episodio publicados por ROS."""

import json
from typing import Any

from .schema import normalizar_id_episodio


def parse_episode_event(payload: str) -> dict[str, Any]:
    """Valida un evento JSON publicado en ``/navil/episode_event``."""
    try:
        event = json.loads(payload)
    except json.JSONDecodeError as error:
        raise ValueError("El evento de episodio no contiene JSON válido") from error
    if not isinstance(event, dict):
        raise ValueError("El evento de episodio debe ser un objeto JSON")
    if not isinstance(event.get("event"), str) or not event["event"]:
        raise ValueError("El evento de episodio no contiene un nombre válido")
    episode_id = event.get("episode_id")
    if not isinstance(episode_id, str) or not episode_id.strip():
        raise ValueError("El evento de episodio no contiene un episode_id válido")
    return event


def episode_ids_from_events(events: list[dict[str, Any]]) -> list[str]:
    """Devuelve los identificadores de episodio en orden de aparición."""
    return list(
        dict.fromkeys(
            event["episode_id"]
            for event in events
            if isinstance(event.get("episode_id"), str)
        )
    )


def episode_windows(
    events: list[dict[str, Any]],
    default_start_ns: int,
    default_end_ns: int,
) -> list[dict[str, Any]]:
    """Agrupa eventos en ventanas temporales por episodio."""
    episodes: dict[str, dict[str, Any]] = {}
    for event in events:
        episode_id = event.get("episode_id")
        if not isinstance(episode_id, str):
            continue
        episode = episodes.setdefault(
            episode_id,
            {
                "episode_id": episode_id,
                "start_time_ns": default_start_ns,
                "end_time_ns": default_end_ns,
                "scenario": event.get("scenario"),
                "events": [],
            },
        )
        episode["events"].append(event)
        event_time = event.get("bag_timestamp_ns")
        if not isinstance(event_time, int):
            continue
        if event.get("event") == "episode_start":
            episode["start_time_ns"] = event_time
        outcome = event.get("outcome")
        if event.get("event") in {"episode_success", "episode_failed"} or (
            isinstance(outcome, str)
            and outcome in {"success", "failed", "cancelled", "interrupted"}
        ):
            episode["end_time_ns"] = event_time
            episode["outcome"] = outcome_from_events(
                episode["events"], episode_id
            )
    return list(episodes.values())


def resolve_episode_identity(
    requested_id: int | str | None, metadata: dict[str, Any]
) -> tuple[int | None, str | None]:
    """Resuelve el ID NPZ y el ID original a partir del argumento o los eventos."""
    events = metadata.get("episode_events", [])
    event_ids = episode_ids_from_events(events)
    if not event_ids:
        event_ids = metadata.get("episode_ids", [])
    if len(event_ids) > 1:
        raise ValueError(
            "El rosbag contiene varios episodios. El conversor actual "
            "genera un NPZ por episodio; graba o separa cada episodio "
            "en un rosbag independiente."
        )

    requested = (
        normalizar_id_episodio(requested_id)
        if requested_id is not None
        else None
    )
    saved_source = (
        metadata.get("source_episode_id")
        or metadata.get("episode_id")
        or (event_ids[0] if event_ids else None)
    )
    if event_ids and saved_source != event_ids[0]:
        raise ValueError(
            "El ID guardado en los metadatos no coincide con el ID de los eventos"
        )
    saved_dataset = metadata.get("dataset_episode_id")
    if saved_dataset is None and saved_source is not None:
        saved_dataset, saved_source = normalizar_id_episodio(saved_source)
    elif saved_dataset is not None and saved_source is None:
        saved_source = str(saved_dataset)

    if requested is not None and saved_dataset is not None:
        requested_dataset, requested_source = requested
        if requested_dataset != saved_dataset or requested_source not in (
            str(saved_dataset),
            saved_source,
        ):
            raise ValueError(
                f"El ID indicado ({requested_source}) no coincide con el del "
                f"rosbag ({saved_source})"
            )
    if requested is not None:
        return requested if saved_dataset is None else (
            saved_dataset,
            str(saved_source),
        )
    if saved_dataset is None or saved_source is None:
        return None, None
    return saved_dataset, str(saved_source)


def outcome_from_events(
    events: list[dict[str, Any]], episode_id: str
) -> str:
    """Obtiene el resultado final del episodio, o ``unknown`` si no consta."""
    outcomes = {"success", "failed", "cancelled", "interrupted"}
    for event in reversed(events):
        if event.get("episode_id") != episode_id:
            continue
        outcome = event.get("outcome")
        if isinstance(outcome, str) and outcome in outcomes:
            return outcome
        event_name = event.get("event")
        if event_name == "episode_success":
            return "success"
        if event_name == "episode_failed":
            return "failed"
    return "unknown"
