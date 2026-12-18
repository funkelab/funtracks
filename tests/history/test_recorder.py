import logging

import pytest

from funtracks.actions import DeleteEdge
from funtracks.exceptions import InvalidActionError
from funtracks.history import HistoryRecorder, read_log, replay
from funtracks.user_actions import UserAddEdge, UserDeleteEdge, UserDeleteNode

from ._helpers import SOURCE, assert_replay_matches


def lines_of(path, *types):
    return [line for line in read_log(path) if not types or line["type"] in types]


def test_session_lines(get_tracks, tmp_path):
    tracks = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
    log = tmp_path / "sub" / "log.jsonl"
    recorder = HistoryRecorder(
        tracks, log, annotator="ann", source=SOURCE, extra={"note": 1}
    )
    UserDeleteEdge(tracks, (3, 4))
    tracks.undo()
    tracks.redo()
    recorder.set_annotator("other")
    recorder.mark_saved(tmp_path / "out.geff", tmp_path / "next.jsonl")
    recorder.close()
    recorder.close()  # closing twice is fine

    lines = lines_of(log)
    assert [line["type"] for line in lines] == [
        "session_start",
        "action",
        "undo",
        "redo",
        "annotator",
        "save",
        "session_end",
    ]
    start, action, undo, redo = lines[:4]
    assert start["annotator"] == "ann"
    assert start["extra"] == {"note": 1}
    assert set(start["versions"]) >= {"funtracks", "tracksdata", "python"}
    assert action["name"] == "UserDeleteEdge"
    assert action["basic"] == [{"a": "DeleteEdge", "edge": [3, 4]}]
    assert [b["a"] for b in undo["basic"]] == ["AddEdge"]
    assert redo["basic"] == action["basic"]
    assert all(line["v"] == 1 for line in lines)


def test_rolled_back_action_is_logged(get_tracks, tmp_path, monkeypatch):
    tracks = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
    baseline = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
    log = tmp_path / "log.jsonl"
    recorder = HistoryRecorder(tracks, log, annotator="ann", source=SOURCE)

    original = DeleteEdge.__init__

    def fail_on_second_edge(self, tracks, edge):
        if edge == (4, 5):
            raise RuntimeError("injected")
        original(self, tracks, edge)

    monkeypatch.setattr(DeleteEdge, "__init__", fail_on_second_edge)
    with pytest.raises(RuntimeError):
        UserDeleteNode(tracks, 4)  # deletes (3, 4), then fails on (4, 5)
    monkeypatch.setattr(DeleteEdge, "__init__", original)
    recorder.close()

    # What it applied and its rollback, written at close as there was no next line
    (line,) = lines_of(log, "action")
    assert line["name"] is None
    assert [b["a"] for b in line["basic"]] == ["DeleteEdge", "AddEdge"]
    replay(baseline, log)
    assert_replay_matches(baseline, tracks)


def test_invalid_edit_writes_nothing(get_tracks, tmp_path):
    tracks = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
    log = tmp_path / "log.jsonl"
    recorder = HistoryRecorder(tracks, log, annotator="ann", source=SOURCE)
    with pytest.raises(InvalidActionError):
        UserAddEdge(tracks, (2, 5))  # 5 already has a parent
    recorder.close()
    assert not log.exists()


def test_file_is_created_at_first_edit(get_tracks, tmp_path):
    tracks = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
    log = tmp_path / "log.jsonl"
    recorder = HistoryRecorder(tracks, log, annotator="ann", source=SOURCE)
    recorder.set_annotator("other")  # before any edit: goes into the header
    recorder.mark_saved(tmp_path / "out.geff", tmp_path / "next.jsonl")  # ignored
    assert not log.exists()
    UserDeleteEdge(tracks, (3, 4))
    recorder.close()
    lines = lines_of(log)
    assert [line["type"] for line in lines] == ["session_start", "action", "session_end"]
    assert lines[0]["annotator"] == "other"


def test_error_after_commit_keeps_action_line(get_tracks, tmp_path):
    tracks = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
    log = tmp_path / "log.jsonl"
    recorder = HistoryRecorder(tracks, log, annotator="ann", source=SOURCE)

    def broken_listener(*args):
        raise RuntimeError("listener broke")

    tracks.refresh.connect(broken_listener)
    with pytest.raises(Exception, match="listener broke"):
        UserDeleteEdge(tracks, (3, 4))
    tracks.refresh.disconnect(broken_listener)
    recorder.close()
    assert [line["type"] for line in lines_of(log)] == [
        "session_start",
        "action",
        "session_end",
    ]


def test_unclaimed_steps_are_written_with_the_next_line(get_tracks, tmp_path):
    tracks = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
    log = tmp_path / "log.jsonl"
    recorder = HistoryRecorder(tracks, log, annotator="ann", source=SOURCE)
    DeleteEdge(tracks, (1, 2))  # a basic action outside any user action
    UserDeleteEdge(tracks, (3, 4))
    recorder.close()
    (action,) = lines_of(log, "action")
    assert action["basic"] == [
        {"a": "DeleteEdge", "edge": [1, 2]},
        {"a": "DeleteEdge", "edge": [3, 4]},
    ]


def test_feature_toggles_are_replayed(get_tracks, tmp_path):
    """A feature switched on mid-session is a column that later edits rely on."""
    tracks = get_tracks(ndim=3, with_seg=True, prefill_track_ids=True)
    baseline = get_tracks(ndim=3, with_seg=True, prefill_track_ids=True)
    log = tmp_path / "log.jsonl"
    recorder = HistoryRecorder(tracks, log, annotator="ann", source=SOURCE)
    tracks.disable_features(["area"])
    tracks.enable_features(["circularity"])
    UserDeleteNode(tracks, 6)
    tracks.undo()  # adds node 6 again, with its circularity
    recorder.close()

    features = lines_of(log, "features")
    assert [(f["enabled"], f["keys"]) for f in features] == [
        (False, ["area"]),
        (True, ["circularity"]),
    ]
    replay(baseline, log)
    assert_replay_matches(baseline, tracks)


def test_recorder_failure_does_not_break_editing(get_tracks, tmp_path, caplog):
    tracks = get_tracks(ndim=3, with_seg=False, prefill_track_ids=True)
    # A file where the log's directory should be: creating the log fails
    (tmp_path / "not_a_dir").write_text("")
    recorder = HistoryRecorder(
        tracks, tmp_path / "not_a_dir" / "log.jsonl", annotator="ann", source=SOURCE
    )
    with caplog.at_level(logging.WARNING):
        UserDeleteEdge(tracks, (3, 4))
        UserDeleteEdge(tracks, (4, 5))
    assert not tracks.graph_solution.has_edge(4, 5)
    assert recorder.failed
    assert caplog.text.count("stopped recording") == 1
    recorder.close()
