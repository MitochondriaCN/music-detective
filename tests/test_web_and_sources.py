"""Tests for playlist parsing, review/finalize workflow, and dataset browser API."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from scripts.browse.server import BrowseServer
from scripts.review.finalize import apply_finalize, plan_finalize
from scripts.review.server import ReviewServer
from scripts.sources import (
    TrackCandidate,
    parse_playlist_file,
    score_track_match,
    track_fingerprint,
)
from tests.test_backbone import make_wav_bytes


def test_parse_playlist_utf16_and_plain_text(tmp_path: Path) -> None:
    tsv = tmp_path / "apple.txt"
    tsv.write_bytes(
        (
            "名称\t艺人\t专辑\t类型\t年份\t播放次数\r"
            "Firth of Fifth (2007 Stereo Mix)\tGenesis\tSelling England\tRock\t1973\t13\r"
            "秒針を噛む\tZUTOMAYO\tHisohiso\tRock\t2018\t9\r"
        ).encode("utf-16")
    )
    rows = parse_playlist_file(tsv)
    assert len(rows) == 2
    assert rows[0]["artist"] == "Genesis"
    assert rows[0]["plays"] == "13"
    assert track_fingerprint("Genesis", "Firth of Fifth (2007 Stereo Mix)") == track_fingerprint(
        "genesis", "Firth of Fifth"
    )

    plain = tmp_path / "plain.txt"
    plain.write_text("# comment\nToto - Africa\nYorushika - Nautilus\n", encoding="utf-8")
    prows = parse_playlist_file(plain)
    assert [(r["artist"], r["title"]) for r in prows] == [
        ("Toto", "Africa"),
        ("Yorushika", "Nautilus"),
    ]


def test_score_track_match_disambiguates_duration_and_rejects_junk() -> None:
    def make_cand(artist: str, title: str, album: str, dur: int) -> TrackCandidate:
        return TrackCandidate(
            track_id="deezer_1",
            source="deezer",
            source_id="1",
            title=title,
            artist=artist,
            album=album,
            year="",
            genre="",
            duration_sec=dur,
            preview_url="https://example.com/a.mp3",
            preview_ext=".mp3",
            cover_url="",
            page_url="",
        )

    real_genesis = make_cand("Genesis", "Mama (2007 Remaster)", "Genesis (2007 Remaster)", 410)
    wrong_genesis = make_cand("Genesis", "Mama", "Génesis A-Dios", 176)
    karaoke = make_cand("Karaoke Hits", "Mama (Karaoke Version)", "Karaoke", 410)
    unrelated = make_cand("Other Band", "Different Song", "Other Album", 410)

    s_real = score_track_match(
        real_genesis, artist="Genesis", title="Mama", album="Genesis (Remastered)", duration_sec=410
    )
    s_wrong = score_track_match(
        wrong_genesis,
        artist="Genesis",
        title="Mama",
        album="Genesis (Remastered)",
        duration_sec=410,
    )
    s_karaoke = score_track_match(
        karaoke, artist="Genesis", title="Mama", album="Genesis (Remastered)", duration_sec=410
    )
    s_unrelated = score_track_match(
        unrelated, artist="Genesis", title="Mama", album="Genesis (Remastered)", duration_sec=410
    )

    assert s_real > s_wrong + 8.0
    assert s_karaoke < 6.0
    assert s_unrelated < 0.0


def test_review_server_and_finalize(tmp_path: Path) -> None:
    pending = tmp_path / "crawler" / "pending"
    state_path = tmp_path / "review" / "review.json"
    pos_out = tmp_path / "data" / "train" / "pos"
    neg_out = tmp_path / "data" / "train" / "neg"

    wav = make_wav_bytes(2.0, freq_hz=440.0)
    for tid, title, score, margin in [
        ("deezer_1", "Song One", 0.91, 1.5),
        ("deezer_2", "Song Two", 0.88, 0.8),
        ("deezer_3", "Song Three", 0.72, 0.2),
        ("deezer_4", "Song Four", 0.70, 0.1),
    ]:
        d = pending / tid
        d.mkdir(parents=True)
        (d / "preview.wav").write_bytes(wav)
        (d / "meta.json").write_text(
            json.dumps(
                {
                    "track_id": tid,
                    "title": title,
                    "artist": "Test Artist",
                    "score": score,
                    "margin": margin,
                    "audio_file": "preview.wav",
                }
            ),
            encoding="utf-8",
        )

    server = ReviewServer(("127.0.0.1", 0), pending, state_path, pos_out, neg_out)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/items") as r:
            data = json.loads(r.read())
        assert [i["tid"] for i in data["items"]] == [
            "deezer_1",
            "deezer_2",
            "deezer_3",
            "deezer_4",
        ]

        # Test HTTP Range streaming on audio endpoint
        req = urllib.request.Request(
            f"{base}/audio/deezer_1/preview.wav", headers={"Range": "bytes=0-127"}
        )
        with urllib.request.urlopen(req) as r:
            assert r.status == 206
            assert len(r.read()) == 128

        # Record decisions: keep, far, drop, leave deezer_4 unreviewed
        for tid, dec in [("deezer_1", "keep"), ("deezer_2", "far"), ("deezer_3", "drop")]:
            post = urllib.request.Request(
                f"{base}/api/decision",
                data=json.dumps({"tid": tid, "decision": dec}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(post) as r:
                assert r.status == 200

        with urllib.request.urlopen(f"{base}/api/finalize") as r:
            plan = json.loads(r.read())
        assert plan["to_keep"] == 1
        assert plan["to_archive_neg"] == 1
        assert plan["to_delete"] == 1
        assert plan["unreviewed_count"] == 1
    finally:
        server.shutdown()
        server.server_close()

    # Apply finalize directly and verify filesystem results
    decisions = json.loads(state_path.read_text(encoding="utf-8"))["decisions"]
    assert plan_finalize(decisions, pending, pos_out, neg_out)["to_keep"] == 1
    report = apply_finalize(decisions, pending, pos_out, neg_root=neg_out)
    assert len(report["kept"]) == 1
    assert len(report["archived_neg"]) == 1
    assert len(report["deleted"]) == 1
    assert len(report["personal_copied"]) == 1
    assert report["left"] == ["deezer_4"]
    assert (pos_out / "Test Artist - Song One.wav").is_file()
    assert (neg_out / "Test Artist - Song Two.wav").is_file()
    assert not (pending / "deezer_3").exists()


def test_browse_server_edit_and_eval_readonly(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    wav = make_wav_bytes(1.5, freq_hz=440.0)
    (data_dir / "train/pos").mkdir(parents=True)
    (data_dir / "train/neg").mkdir(parents=True)
    (data_dir / "eval/pos").mkdir(parents=True)
    (data_dir / "train/pos/song_a.wav").write_bytes(wav)
    (data_dir / "eval/pos/frozen.wav").write_bytes(wav)

    server = BrowseServer(("127.0.0.1", 0), data_dir)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/tracks") as r:
            payload = json.loads(r.read())
        assert payload["counts"]["train"]["pos"] == 1
        assert payload["counts"]["eval"]["pos"] == 1

        # Move train track pos -> neg
        req = urllib.request.Request(
            f"{base}/api/track/move",
            data=json.dumps(
                {"split": "train", "from_label": "pos", "file": "song_a.wav", "to_label": "neg"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            assert r.status == 200
        assert (data_dir / "train/neg/song_a.wav").is_file()

        # Attempting to delete eval track must fail with 403
        bad = urllib.request.Request(
            f"{base}/api/track/delete",
            data=json.dumps({"split": "eval", "label": "pos", "file": "frozen.wav"}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad)
            raise AssertionError("Expected 403 when deleting eval track")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403
        assert (data_dir / "eval/pos/frozen.wav").is_file()
    finally:
        server.shutdown()
        server.server_close()
