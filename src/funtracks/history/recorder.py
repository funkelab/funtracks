"""Write every edit of a Tracks to a JSON Lines history log, as it happens."""

from __future__ import annotations

import functools
import json
import logging
import platform
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from funtracks.actions import UpdateTrackIDs
from funtracks.actions.serialization import encode_value

from ._fingerprint import fingerprint
from ._provenance import package_provenance

if TYPE_CHECKING:
    from funtracks.actions import Action, BasicAction
    from funtracks.data_model import Tracks

logger = logging.getLogger(__name__)

LOG_VERSION = 1
_DEFAULT_PACKAGES = ("funtracks", "tracksdata")


def _guarded(method: Callable[..., None]) -> Callable[..., None]:
    """Never let a recorder error escape into the edit that triggered it.

    psygnal re-raises an exception from a listener in the code that emitted the
    signal, which would abort the user's edit. Instead, warn once, mark the recorder
    as failed, and stop recording.
    """

    @functools.wraps(method)
    def wrapper(self: HistoryRecorder, *args: Any, **kwargs: Any) -> None:
        if self.failed or self._closed:
            return
        try:
            method(self, *args, **kwargs)
        except Exception:  # noqa: BLE001 -- recording must never break an edit
            self._fail()

    return wrapper


class HistoryRecorder:
    """Record the edits of one Tracks to a history log file.

    One file holds one session on one baseline: the graph state when the recorder
    was created, identified by a fingerprint. Replaying the file onto that baseline
    gives the state at the end of the session. The file is only created at the first
    edit or feature toggle, so a session without either leaves no file. See the
    history log docs for the format.

    Each user action is written as one ``action`` line with the basic actions it
    applied, undo and redo as ``undo`` / ``redo`` lines with the basic actions that
    ran. Switching computed features on or off is a ``features`` line. Basic actions
    applied outside of a user action (e.g. by one that failed and was rolled back)
    are written with the next line, so that the log holds every change.

    Recording never breaks editing: if anything in the recorder fails, it warns once,
    sets ``failed`` and stops recording.

    Args:
        tracks: The tracks to record.
        path: The log file. Created (with its parent directories) when first written.
        annotator: Who is editing, written with every session.
        source: Where the tracks came from, as ``{"kind": ..., "path": str | None}``
            with kind ``"geff"``, ``"sql"``, ``"csv"``, ``"other"`` or ``"none"``.
        provenance_packages: Extra distributions whose version and commit to record,
            on top of funtracks and tracksdata (e.g. ``["napari-track-edit"]``).
        previous_log: The log of the session this one continues from, if any.
        extra: Free-form information for the session header.
    """

    def __init__(
        self,
        tracks: Tracks,
        path: Path | str,
        *,
        annotator: str,
        source: dict[str, Any],
        provenance_packages: list[str] | None = None,
        previous_log: Path | str | None = None,
        extra: dict[str, Any] | None = None,
    ):
        self.tracks = tracks
        self.path = Path(path)
        self.failed = False
        self._closed = False
        # Basic actions applied since the last written line
        self._pending: list[dict[str, Any]] = []
        self._seq = 0

        packages = [*_DEFAULT_PACKAGES, *(provenance_packages or [])]
        versions: dict[str, Any] = {name: package_provenance(name) for name in packages}
        versions["python"] = platform.python_version()

        # Taken now, written with the first edit
        self._file: IO[str] | None = None
        self._session_start = {
            "type": "session_start",
            "annotator": annotator,
            "versions": versions,
            "source": source,
            "baseline": fingerprint(tracks),
            "previous_log": str(previous_log) if previous_log is not None else None,
            "extra": extra or {},
        }
        self._session_start_time = datetime.now().astimezone()
        tracks.action_applied.connect(self._on_action_applied)
        tracks.action_history.history_event.connect(self._on_history_event)
        tracks.features_toggled.connect(self._on_features_toggled)

    def set_annotator(self, name: str) -> None:
        """Record that a different person continues editing from here on."""
        if self._file is None:
            # No edits yet: the session simply starts with this annotator
            self._session_start["annotator"] = name
        else:
            self._write({"type": "annotator", "annotator": name})

    def mark_saved(self, path: Path | str, next_log: Path | str) -> None:
        """Record that the tracks were saved, and which log continues the session.

        Nothing is written if there were no edits.
        """
        if self._file is not None:
            self._write({"type": "save", "path": str(path), "next_log": str(next_log)})

    def close(self) -> None:
        """Write the remaining basic actions and ``session_end``, and stop recording.

        Safe to call more than once.
        """
        if self._closed:
            return
        if self._pending:
            self._write_steps("action", name=None)
        if self._file is not None:
            self._write({"type": "session_end"})
        self._closed = True
        for signal, slot in (
            (self.tracks.action_applied, self._on_action_applied),
            (self.tracks.action_history.history_event, self._on_history_event),
            (self.tracks.features_toggled, self._on_features_toggled),
        ):
            signal.disconnect(slot, missing_ok=True)
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                self._fail()

    @_guarded
    def _on_action_applied(self, action: BasicAction) -> None:
        # Track ids are recomputed from the edges on replay
        if isinstance(action, UpdateTrackIDs):
            return
        # Encode right away: a mask may be changed in place later on
        self._pending.append(action.to_dict())

    @_guarded
    def _on_history_event(self, kind: str, action: Action) -> None:
        if kind == "commit":
            self._write_steps("action", name=type(action).__name__)
        else:
            self._write_steps(kind)

    @_guarded
    def _on_features_toggled(self, keys: list[str], enabled: bool) -> None:
        self._write_steps("features", enabled=enabled, keys=list(keys))

    def _write_steps(self, line_type: str, **fields: Any) -> None:
        """Write a line holding the basic actions applied since the last one."""
        self._seq += 1
        self._write(
            {"type": line_type, "seq": self._seq, **fields, "basic": self._pending}
        )
        self._pending = []

    @_guarded
    def _write(self, line: dict[str, Any], now: datetime | None = None) -> None:
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("a", encoding="utf-8")
            self._write(self._session_start, now=self._session_start_time)
        now = now if now is not None else datetime.now().astimezone()
        header = {"v": LOG_VERSION, "t": now.isoformat(timespec="milliseconds")}
        text = json.dumps({**header, **encode_value(line)}, separators=(",", ":"))
        self._file.write(text + "\n")
        self._file.flush()

    def _fail(self) -> None:
        if not self.failed:
            logger.warning(
                "History log %s stopped recording after an error; edits from here on "
                "are not logged.",
                self.path,
                exc_info=True,
            )
        self.failed = True
