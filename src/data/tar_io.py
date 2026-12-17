"""Stream selected members out of (possibly remote) tar archives.

Google Drive's FUSE mount occasionally raises ``ReadError``/``OSError`` midway
through a large tar. The reader retries once from a local copy, skipping
members that were already handled, so resumable materialization stays cheap.
"""

from __future__ import annotations

import shutil
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

MemberHandler = Callable[[str, bytes], None]


class TarStreamError(RuntimeError):
    """Raised when a tar archive cannot be streamed after retries."""


class _TarReadError(RuntimeError):
    """Internal marker for read failures originating from the archive."""


@dataclass
class MemberReadStats:
    requested: int
    yielded: int = 0
    missing: list[str] = field(default_factory=list)
    used_local_copy: bool = False


def for_each_member(
    tar_path: str | Path,
    wanted: set[str],
    handler: MemberHandler,
    *,
    local_fallback_dir: str | Path | None = None,
    max_retries: int = 1,
) -> MemberReadStats:
    """Call ``handler(name, data)`` for every wanted member found in ``tar_path``.

    ``handler`` runs outside the archive error handling, so its exceptions are
    never mistaken for tar read failures. Missing members are reported in
    ``stats.missing`` instead of raising.
    """
    source = Path(tar_path)
    remaining = set(wanted)
    stats = MemberReadStats(requested=len(remaining))
    if not remaining:
        return stats

    current = source
    copied = False
    attempts = 0

    while remaining:
        try:
            for name, data in _stream_members(current, remaining):
                handler(name, data)
                remaining.discard(name)
                stats.yielded += 1
            break
        except _TarReadError as exc:
            attempts += 1
            if local_fallback_dir is None or copied or attempts > max_retries:
                raise TarStreamError(f"failed to stream {source}: {exc}") from exc
            current = _copy_to_local(source, Path(local_fallback_dir))
            copied = True
            stats.used_local_copy = True

    stats.missing = sorted(remaining)
    return stats


def _stream_members(path: Path, wanted: set[str]) -> Iterator[tuple[str, bytes]]:
    try:
        with tarfile.open(path, mode="r|") as archive:
            for member in archive:
                if not member.isfile() or member.name not in wanted:
                    continue
                stream = archive.extractfile(member)
                if stream is None:
                    continue
                yield member.name, stream.read()
    except (tarfile.ReadError, OSError) as exc:
        raise _TarReadError(str(exc)) from exc


def _copy_to_local(source: Path, fallback_dir: Path) -> Path:
    fallback_dir.mkdir(parents=True, exist_ok=True)
    destination = fallback_dir / source.name

    if destination.exists():
        try:
            if destination.stat().st_size == source.stat().st_size:
                return destination
        except OSError:
            pass

    temp_path = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, temp_path)
    temp_path.replace(destination)
    return destination
