"""Deterministic JSON/YAML helpers for dataclass configs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import yaml


class SerializableConfig:
    """Mixin for deterministic config serialization.

    YAML is parsed with ``safe_load`` so nested validation thresholds and other
    structured configuration remain part of the resolved reproducibility
    contract instead of being flattened or silently discarded.
    """

    def to_dict(self) -> dict[str, Any]:
        return {field.name: _serialize_value(getattr(self, field.name)) for field in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]):
        hints = get_type_hints(cls)
        kwargs: dict[str, Any] = {}
        for field in fields(cls):
            if field.name not in data:
                continue
            kwargs[field.name] = _coerce_value(data[field.name], hints.get(field.name))
        return cls(**kwargs)

    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(
                self.to_dict(),
                allow_unicode=True,
                default_flow_style=False,
                sort_keys=False,
            ),
            encoding="utf-8",
        )

    @classmethod
    def from_yaml(cls, path: str | Path):
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if payload is None:
            payload = {}
        if not isinstance(payload, Mapping):
            raise ValueError(f"YAML configuration must contain a mapping, got {type(payload).__name__}.")
        return cls.from_dict(dict(payload))


def _serialize_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_serialize_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _serialize_value(v) for k, v in value.items()}
    return value


def _coerce_value(value: Any, target_type: Any) -> Any:
    if target_type is None:
        return value
    if target_type is Path:
        return Path(value)
    origin = get_origin(target_type)
    if origin in {list, tuple}:
        item_type = get_args(target_type)[0] if get_args(target_type) else None
        values = value if isinstance(value, list) else [value]
        coerced = [_coerce_value(v, item_type) for v in values]
        return tuple(coerced) if origin is tuple else coerced
    return value


def _dump_simple_yaml(data: dict[str, Any]) -> str:
    lines: list[str] = []
    for key, value in data.items():
        if isinstance(value, list):
            lines.append(f"{key}:")
            for item in value:
                lines.append(f"  - {_format_scalar(item)}")
        elif isinstance(value, dict):
            lines.append(f"{key}:")
            for nested_key, nested_value in value.items():
                if isinstance(nested_value, (list, dict)):
                    raise ValueError("Simple YAML serialization supports one-level scalar mappings only.")
                lines.append(f"  {nested_key}: {_format_scalar(nested_value)}")
        else:
            lines.append(f"{key}: {_format_scalar(value)}")
    return "\n".join(lines) + "\n"


def _format_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def _load_simple_yaml(text: str) -> dict[str, Any]:
    data: dict[str, Any] = {}
    current_container_key: str | None = None
    empty_container_keys: set[str] = set()
    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if raw_line.startswith("  - "):
            if current_container_key is None:
                raise ValueError("YAML list item found before a list key.")
            if data[current_container_key] is None:
                data[current_container_key] = []
            if not isinstance(data[current_container_key], list):
                raise ValueError("YAML list item found under a mapping key.")
            data[current_container_key].append(_parse_scalar(raw_line[4:].strip()))
            continue
        if raw_line.startswith("  "):
            if current_container_key is None:
                raise ValueError(f"Nested YAML value found before a mapping key: {raw_line!r}")
            if ":" not in raw_line:
                raise ValueError(f"Invalid YAML line: {raw_line!r}")
            if data[current_container_key] is None:
                data[current_container_key] = {}
            if not isinstance(data[current_container_key], dict):
                raise ValueError("Nested YAML mapping found under a list key.")
            key, raw_value = raw_line.strip().split(":", 1)
            data[current_container_key][key.strip()] = _parse_scalar(raw_value.strip())
            continue
        if ":" not in raw_line:
            raise ValueError(f"Invalid YAML line: {raw_line!r}")
        key, raw_value = raw_line.split(":", 1)
        key = key.strip()
        raw_value = raw_value.strip()
        if raw_value == "":
            data[key] = None
            current_container_key = key
            empty_container_keys.add(key)
        else:
            data[key] = _parse_scalar(raw_value)
            current_container_key = None
    for key, value in list(data.items()):
        if value is None and key in empty_container_keys:
            data[key] = []
    return data


def _parse_scalar(value: str) -> Any:
    if value in {"true", "false"}:
        return value == "true"
    if value == "null":
        return None
    if value.startswith('"') and value.endswith('"'):
        return json.loads(value)
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value
