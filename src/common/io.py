"""Atomic file helpers that are safe to use on Google Drive FUSE mounts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import pandas as pd


def atomic_copy(source: str | Path, destination: str | Path) -> Path:
    """Copy ``source`` to ``destination`` via a temporary sibling file."""
    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, temp_path)
    os.replace(temp_path, destination)
    return destination


def atomic_write_bytes(destination: str | Path, payload: bytes) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_name(destination.name + ".tmp")
    temp_path.write_bytes(payload)
    os.replace(temp_path, destination)
    return destination


def atomic_write_text(destination: str | Path, text: str) -> Path:
    return atomic_write_bytes(destination, text.encode("utf-8"))


def atomic_write_json(destination: str | Path, payload: Any) -> Path:
    return atomic_write_text(destination, json.dumps(payload, indent=2, sort_keys=True))


def atomic_write_parquet(dataframe: pd.DataFrame, destination: str | Path) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_name(destination.name + ".tmp")
    dataframe.to_parquet(temp_path, index=False)
    os.replace(temp_path, destination)
    return destination


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
