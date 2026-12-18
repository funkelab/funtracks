import json

import pytest

from funtracks.history import BaselineMismatchError, HistoryRecorder, read_log, replay
from funtracks.import_export import import_from_geff, write_to_geff
from funtracks.user_actions import UserAddEdge, UserDeleteEdge, UserDeleteNode

from ._helpers import SOURCE, compare_tracks


def record_edits(tracks, path):
    recorder = HistoryRecorder(tracks, path, annotator="ann", source=SOURCE)
    UserDeleteEdge(tracks, (3, 4))
    UserAddEdge(tracks, (3, 6))
    recorder.close()


def test_reader_skips_truncated_last_line(get_tracks, tmp_path):
    log = tmp_path / "log.jsonl"
    record_edits(get_tracks(ndim=3, with_seg=False, prefill_track_ids=True), log)
    text = log.read_text()
    log.write_text(text + '{"v": 1, "type": "act')
    assert len(list(read_log(log))) == len(text.splitlines())

    # A malformed line elsewhere is an error
    log.write_text('{"v": 1, "type": "act\n' + text)
    with pytest.raises(ValueError, match="line 1"):
        list(read_log(log))


def test_reader_refuses_unknown_version(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps({"v": 99, "type": "session_start"}) + "\n")
    with pytest.raises(ValueError, match="version 99"):
        list(read_log(log))


def test_baseline_mismatch(get_tracks, tmp_path):
    log = tmp_path / "log.jsonl"
    record_edits(get_tracks(ndim=3, with_seg=False, prefill_track_ids=True), log)
    other = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
    UserDeleteEdge(other, (1, 2))
    with pytest.raises(BaselineMismatchError, match="n_edges"):
        replay(other, log)
    replay(other, log, check_baseline=False)


def test_next_session_replays_onto_reloaded_save(get_tracks, tmp_path):
    """A save drops soft-deleted candidates, so the next session's undo of a delete
    revives a node in memory but adds it anew on the reloaded geff."""
    tracks = get_tracks(ndim=3, with_seg=True, prefill_track_ids=True)
    UserDeleteNode(tracks, 4)
    saved = tmp_path / "saved.geff"
    write_to_geff(tracks, saved)

    log = tmp_path / "next.jsonl"
    recorder = HistoryRecorder(tracks, log, annotator="ann", source=SOURCE)
    UserDeleteNode(tracks, 2)
    tracks.undo()  # revives 2: it is still in graph_full
    recorder.close()

    reloaded = import_from_geff(saved)
    replay(reloaded, log)
    tracks.track_annotator.compute()
    # Solutions only: the reloaded geff has no soft-deleted candidates
    assert compare_tracks(reloaded, tracks) == []


def test_unknown_action_is_refused(get_tracks):
    tracks = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
    with pytest.raises(ValueError, match="Unknown action"):
        replay(tracks, [{"type": "action", "seq": 1, "basic": [{"a": "Nope"}]}])
