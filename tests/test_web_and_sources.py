"""Tests for playlist parsing, review/finalize workflow, and dataset browser API."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from scripts.browse.server import BrowseServer
from scripts.music_crawler import _ArtistQueue, _run_crawler, build_arg_parser
from scripts.review.finalize import apply_finalize, plan_finalize
from scripts.review.server import ReviewServer
from scripts.sources import (
    TrackCandidate,
    parse_playlist_file,
    scan_audio_dir,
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


def test_scan_audio_dir_flat_nested_and_suffix_strip(tmp_path: Path) -> None:
    seed_dir = tmp_path / "pos"
    seed_dir.mkdir()
    (seed_dir / "Chevon - ダンス・デカダンス.mp3").write_bytes(b"fake")
    (seed_dir / "Justice - Starting From Zero_deezer_12345.mp3").write_bytes(b"fake")
    nested = seed_dir / "ZUTOMAYO"
    nested.mkdir()
    (nested / "Byoushinwo Kamu.wav").write_bytes(make_wav_bytes(0.5, freq_hz=440.0))
    # Hidden files and non-audio files are ignored
    (seed_dir / ".hidden - Song.mp3").write_bytes(b"fake")
    (seed_dir / "README.md").write_text("ignore", encoding="utf-8")

    rows = scan_audio_dir(seed_dir)
    pairs = {(r["artist"], r["title"]) for r in rows}
    assert pairs == {
        ("Chevon", "ダンス・デカダンス"),
        ("Justice", "Starting From Zero"),
        ("ZUTOMAYO", "Byoushinwo Kamu"),
    }


def test_artist_queue_priority_boost_decay_and_state() -> None:
    visited = {99}
    q = _ArtistQueue(visited)
    assert not q.push(99, "Already Visited", 0, 0.99)
    assert q.push(1, "Seed Band", 0, 0.50, root_id=1)
    assert q.push(2, "Related Band A1", 1, 0.94, root_id=10)
    assert q.push(3, "Related Band A2", 1, 0.94, root_id=10)
    assert q.push(4, "Related Band B1", 1, 0.91, root_id=20)
    # Boosting an already-queued artist updates priority without duplicating
    assert not q.push(2, "Related Band A1", 1, 0.96, root_id=10)
    assert len(q) == 4

    # First pop: highest priority (A1, root 10)
    assert q.pop() == (2, "Related Band A1", 1, 0.96, 10)
    # After 1 pop from root 10, A2 decays to 0.94 - 0.05 = 0.89, so root 20 (0.91) overtakes it!
    assert q.pop() == (4, "Related Band B1", 1, 0.91, 20)
    # Forcing prefer_seed jumps directly to depth-0 seed ahead of remaining expansions
    assert q.pop(prefer_seed=True) == (1, "Seed Band", 0, 0.50, 1)
    assert q.to_state() == [[3, "Related Band A2", 1, 0.94, 10]]
    assert q.pop() == (3, "Related Band A2", 1, 0.94, 10)


def test_crawler_seed_dir_and_score_guided_expansion(tmp_path: Path, monkeypatch) -> None:
    import scripts.music_crawler as mc

    seed_dir = tmp_path / "train_pos"
    seed_dir.mkdir()
    (seed_dir / "SeedBand - Owned Song.mp3").write_bytes(b"fake")

    def mk(tid: str, artist: str, title: str, artist_id: str) -> TrackCandidate:
        return TrackCandidate(
            track_id=f"deezer_{tid}",
            source="deezer",
            source_id=tid,
            title=title,
            artist=artist,
            album="Alb",
            year="2024",
            genre="Rock",
            duration_sec=200,
            preview_url=f"https://example.com/{tid}.mp3",
            preview_ext=".mp3",
            cover_url="",
            page_url="",
            artist_id=artist_id,
        )

    class FakeDeezer:
        def __init__(self) -> None:
            self.album_calls: list[int] = []
            self.radio_calls: list[int] = []
            self.related_calls: list[int] = []
            self.search_calls: list[str] = []

        def search_artist(self, name: str) -> tuple[int, str] | None:
            self.search_calls.append(name)
            return (10, "SeedBand") if name == "SeedBand" else None

        def artist_top_tracks(self, artist_id: int, **_kw) -> list[TrackCandidate]:
            if artist_id == 10:
                return [
                    mk("100", "SeedBand", "Owned Song", "10"),  # excluded by seed-dir
                    mk("101", "SeedBand", "Fresh Hit", "10"),
                ]
            if artist_id == 20:
                return [mk("201", "RadioGem", "Top Gem", "20")]
            if artist_id == 30:
                return [mk("301", "RelatedBand", "Low Track", "30")]
            return []

        def artist_albums(self, artist_id: int, **_kw) -> list[tuple[int, str, str]]:
            self.album_calls.append(artist_id)
            if artist_id == 10:
                return [(500, "Deep Album", "")]
            return []

        def album_tracks(self, album_id: int, **_kw) -> list[TrackCandidate]:
            if album_id == 500:
                return [mk("102", "SeedBand", "Deep Cut", "10")]
            return []

        def artist_radio(self, artist_id: int, **_kw) -> list[TrackCandidate]:
            self.radio_calls.append(artist_id)
            if artist_id == 10:
                return [mk("200", "RadioGem", "Radio Discovery", "20")]
            return []

        def artist_related(self, artist_id: int, **_kw) -> list[tuple[int, str]]:
            self.related_calls.append(artist_id)
            if artist_id == 10:
                return [(30, "RelatedBand")]
            return []

    scores = {
        "deezer_101": 0.91,  # SeedBand hit -> triggers albums, radio, related
        "deezer_102": 0.88,  # Deep cut from SeedBand album
        "deezer_200": 0.95,  # RadioGem hit in radio -> feeds artist 20 ahead of artist 30!
        "deezer_201": 0.60,  # RadioGem top track
        "deezer_301": 0.40,  # RelatedBand low track
    }
    evaluated_order: list[str] = []

    def fake_evaluate(
        cand: TrackCandidate, _server: str, threshold: float, pending_root: Path, **_kw
    ):
        evaluated_order.append(cand.track_id)
        s = scores[cand.track_id]
        if s >= threshold:
            mc.save_pending_track(
                pending_root, cand, b"audio", s, s - 0.5, 1, 30.0, fetch_cover=False
            )
            return "high", s, s - 0.5
        return "low", s, s - 0.5

    monkeypatch.setattr(mc, "evaluate_candidate", fake_evaluate)

    out_dir = tmp_path / "crawler"
    args = build_arg_parser().parse_args(
        [
            "--seed-dir",
            str(seed_dir),
            "--threshold",
            "0.85",
            "--workers",
            "1",
            "--deep-albums",
            "2",
            "--out-dir",
            str(out_dir),
        ]
    )
    fake_dz = FakeDeezer()
    rc = _run_crawler(
        args,
        out_dir / "pending",
        out_dir / "seen.txt",
        out_dir / "state.json",
        deezer_client=fake_dz,  # type: ignore[arg-type]
        wait_ready=False,
    )
    assert rc == 0
    # Owned song from seed_dir must NOT be evaluated
    assert "deezer_100" not in evaluated_order
    # Radio hit (0.95) must push RadioGem (id=20) ahead of RelatedBand (id=30, 0.91*0.95=0.8645)
    assert evaluated_order.index("deezer_201") < evaluated_order.index("deezer_301")
    # SeedBand's deep album cut and radio hit are kept in pending/
    kept_ids = {p.name for p in (out_dir / "pending").iterdir() if p.is_dir()}
    assert kept_ids == {"deezer_101", "deezer_102", "deezer_200"}
    # Artist 20 was confirmed via radio hit (200), so its albums & radio were also explored
    assert 10 in fake_dz.album_calls and 20 in fake_dz.album_calls
    assert 10 in fake_dz.radio_calls and 20 in fake_dz.radio_calls
    # Resolved artist cache persisted in state.json
    state = json.loads((out_dir / "state.json").read_text(encoding="utf-8"))
    assert state["resolved_artists"]["SeedBand"] == [10, "SeedBand"]

    # Second run with --reset-queue drops stale queued artists while keeping visited & cache
    stale_state = json.loads((out_dir / "state.json").read_text(encoding="utf-8"))
    stale_state["artist_queue"] = [[999, "StaleVocaloid", 1, 0.99, 999]]
    (out_dir / "state.json").write_text(json.dumps(stale_state), encoding="utf-8")

    fake_dz.search_calls.clear()
    reset_args = build_arg_parser().parse_args(
        [
            "--seed-dir",
            str(seed_dir),
            "--threshold",
            "0.85",
            "--workers",
            "1",
            "--reset-queue",
            "--out-dir",
            str(out_dir),
        ]
    )
    rc2 = _run_crawler(
        reset_args,
        out_dir / "pending",
        out_dir / "seen.txt",
        out_dir / "state.json",
        deezer_client=fake_dz,  # type: ignore[arg-type]
        wait_ready=False,
    )
    assert rc2 == 0
    assert fake_dz.search_calls == []
    new_state = json.loads((out_dir / "state.json").read_text(encoding="utf-8"))
    assert 999 not in new_state["visited_artists"]
    assert new_state["artist_queue"] == []
