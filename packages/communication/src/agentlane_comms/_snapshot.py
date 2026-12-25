"""Snapshot files that move a board to another database."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import ValidationError

from agentlane.topologies.communication import Error, ErrorCode, Snapshot


def load_snapshot(path: Path) -> Snapshot:
    """Read an export, and reject a file that does not match the records."""
    try:
        return Snapshot.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        raise Error(
            ErrorCode.INVALID_REQUEST, "invalid communication snapshot"
        ) from exc


def save_snapshot(snapshot: Snapshot, destination: Path) -> None:
    """Replace an export only after its complete contents have been flushed."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(snapshot.model_dump_json())
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
