# History log

A `HistoryRecorder` writes every edit of a `Tracks` to a [JSON Lines](https://jsonlines.org)
file as it happens. The log can be replayed onto the graph it started from, to recover
edits after a crash or to reproduce a result. It also records who edited and when.

```python
from funtracks.history import HistoryRecorder, replay

recorder = HistoryRecorder(
    tracks,
    "embryo.geff.history/session.jsonl",
    annotator="alice",
    source="embryo.geff",
)
...  # edit through user actions, undo, redo
recorder.close()

replay(fresh_tracks, "embryo.geff.history/session.jsonl")
```

Replay onto tracks without a recorder attached; otherwise the replayed steps are logged
again.

## Replay

To recover edits, load the baseline the log started from, replay, and save:

```python
from funtracks.history import read_log, replay
from funtracks.import_export import import_from_geff, write_to_geff

tracks = import_from_geff("embryo.geff")
replay(tracks, "embryo.geff.history/session.jsonl")
write_to_geff(tracks, "recovered.geff")
```

- **Chained logs** (one per save): replay them in order, or pass all their lines at
  once: `replay(tracks, [line for log in logs for line in read_log(log)])`. Each log's
  `previous_log` names the one before it.
- **Stop early**: `until_seq=12` stops after the line with that `seq`.
- **Baseline check**: replay raises `BaselineMismatchError` if the tracks are not the
  log's baseline. `check_baseline=False` skips the check.
- **Database logs** (`source` is a `.db`): the database is edited in place, so it
  already holds the edits. Replaying onto it applies them twice; use these logs for
  auditing only.
- **Intensity** is only reproduced if the same intensity images are set before
  replaying: the images are not in the log. Without them, replay switches the feature
  on but leaves its values at the default.

## What is recorded

- Every user action, with the basic actions it applied (feature create/delete included).
- Undo and redo, with the basic actions that ran.
- Turning computed features on or off.
- Annotator changes and save markers (written by the application).

Not recorded: changes to track ids, scale, and UI state.

## File semantics

- One file is one session on one **baseline**: the graph state when the recorder was
  created. Replaying the file onto its baseline gives the state at the end of the session.
- The file is only created at the first edit or feature toggle: a session without
  either leaves no file.
- After a save, the application starts a new file whose baseline is the saved state; its
  `previous_log` points to the old file.
- A file without `session_end` means the session crashed. A truncated last line (a crash
  mid-write) is ignored when reading.

## Lines

Every line has `v` (format version, `1`), `t` (wall-clock time, ISO 8601) and `type`:

| `type` | Replayed | Fields |
|---|---|---|
| `session_start` | baseline check | `annotator`, `versions`, `source`, `baseline`, `previous_log` |
| `action` | yes | `seq`, `name` (user action), `basic` |
| `undo` / `redo` | yes | `seq`, `basic` |
| `features` | yes | `seq`, `enabled`, `keys` (the computed features switched on or off), `basic` |
| `annotator` | no | `annotator` |
| `save` | no | `path`, `next_log` |
| `session_end` | no | — |

`source` is the file the tracks were loaded from, or `null`.

Replay applies the `basic` lists in order. `basic` holds the basic actions applied since
the previous line, so it also picks up any that ran outside a user action, e.g. those of
a user action that failed and was rolled back. If the session ends with some left, they
are written as an `action` line with `name` `null`.

### Basic actions

Each entry of `basic` is `{"a": "<class name>", ...}` with the action's arguments:
`AddNode` (`node`, `attributes`), `DeleteNode` (`node`), `AddEdge` (`edge`,
`attributes`), `DeleteEdge` (`edge`), `UpdateNodesAttrs` (`nodes`, `attrs` with one
value per node), `UpdateNodeSeg` (`node`, `mask`, `added`, `mask_key`), `AddFeature`
(`key`, `feature`, `values`) and `DeleteFeature` (`key`).

`attributes` is logged as it was passed to the action, so it can hold values that
replay does not rely on: features that annotators compute (area, iou, ...) are computed
again, and track ids are renumbered at the end.

### Track ids

Changes to track ids are not logged, and the track ids in an `AddNode` are only a
starting value. Replay recomputes all of them from the edges at the end, so the result
has the same tracks as the session, possibly with different id numbers.

### Values

numpy arrays are written as `{"__a__": [...], "dtype": ...}`, so they decode with their
dtype. Masks are written as `{"__mask__": {"bbox", "shape", "bits"}}`.

### Baseline and versions

`baseline` holds `n_nodes`, `n_edges`, `max_node_id` and a SHA-256 `digest` of the
solution's node ids and edges; replay checks all four. `versions` records each
package's version and, for editable or git installs, the exact commit and whether the
checkout had uncommitted changes.
