import json
import xml.etree.ElementTree as ET

import quiz as qz
import station


def _ladder():
    return [{"level": lvl, "question": f"{lvl}?", "reference_answer": "Because.",
             "key_points": ["a", "b"], "misconceptions": ["x"], "hint": "h"}
            for lvl in qz.LEVELS]


def _quiz():
    return {
        "title": "T",
        "ideas": [{"idea": f"idea {i}", "ladder": _ladder()} for i in range(3)],
        "spoken_questions": [{"idea": i, "level": "core"} for i in range(3)],
        "outro": [{"speaker": "A", "text": "Wrap."},
                  {"speaker": "A", "text": "Questions."},
                  {"speaker": "B", "text": "Q1?", "pause_after": 5},
                  {"speaker": "A", "text": "Q2?", "pause_after": 5},
                  {"speaker": "B", "text": "Q3?", "pause_after": 5},
                  {"speaker": "A", "text": "Quiz page."},
                  {"speaker": "B", "text": "Thanks for listening."}],
    }


SCRIPT = [{"speaker": "AB"[i % 2], "text": f"Line {i}."} for i in range(10)]


def test_valid_quiz_accepts_good_shape():
    assert qz._valid_quiz(_quiz()) is None


def test_valid_quiz_rejects_bad_ladder_and_missing_pauses():
    q = _quiz()
    q["ideas"][1]["ladder"] = q["ideas"][1]["ladder"][::-1]
    assert "ladder" in qz._valid_quiz(q)
    q = _quiz()
    for s in q["outro"]:
        s.pop("pause_after", None)
    assert "pause" in qz._valid_quiz(q)


def test_generate_quiz_splices_outro_over_final_lines(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(qz, "llm_call", lambda *a, **k: _quiz())
    quiz, script = qz.generate_quiz(None, "m", SCRIPT, "source", final_count=3)
    assert "outro" not in quiz
    assert script[:7] == SCRIPT[:7]
    assert [s["text"] for s in script[7:]][-1] == "Thanks for listening."
    assert sum(1 for s in script if s.get("pause_after")) == 3


def test_generate_quiz_failure_keeps_script(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(qz, "llm_call", lambda *a, **k: {"ideas": []})
    quiz, script = qz.generate_quiz(None, "m", SCRIPT, "source")
    assert quiz is None and script is SCRIPT


def test_grading_prompt_has_slot_and_cheat_sheet():
    p = qz.grading_prompt(_quiz(), 1, "stretch")
    assert qz.ANSWER_SLOT in p and "idea 1" in p and "key_points" in p
    assert "simpler" in p and "harder" in p


def test_station_build_feed_and_quiz_page(tmp_path):
    root = tmp_path / "st"
    (root / "episodes" / "ep1").mkdir(parents=True)
    (root / "station.yaml").write_text(
        "title: Paper Trail\ndescription: d\nauthor: me\n"
        "base_url: https://example.github.io/podcast\n")
    ep = root / "episodes" / "ep1"
    (ep / "audio.mp3").write_bytes(b"\0" * 10)
    q = _quiz(); q.pop("outro")
    (ep / "quiz.json").write_text(json.dumps(q))
    (ep / "episode.json").write_text(json.dumps({
        "slug": "ep1", "title": "A & B", "summary": "S.", "date": "2026-11-27",
        "duration": 125.0, "bytes": 10, "sources": ["https://arxiv.org/pdf/1"]}))
    station.build(root)
    item = ET.parse(root / "feed.xml").getroot().find("channel/item")
    assert item.find("title").text == "A & B"
    enc = item.find("enclosure").attrib
    assert enc["url"] == "https://example.github.io/podcast/episodes/ep1/audio.mp3"
    assert "episodes/ep1/#quiz" in item.find("description").text
    page = (ep / "index.html").read_text()
    assert 'id="quiz-data"' in page and qz.ANSWER_SLOT in page
    assert (root / "cover.png").exists()


def test_channel_feed_reuses_station_episodes(tmp_path):
    root = tmp_path / "st"
    root.mkdir()
    (root / "station.yaml").write_text(
        "title: Paper Trail\ndescription: d\nauthor: me\n"
        "base_url: https://example.github.io/podcast\n"
        "channels:\n  calib:\n    title: Calib\n    description: c\n"
        "    tags: [calibration]\n")
    for slug, tags in (("a", ["calibration"]), ("b", [])):
        ep = root / "episodes" / slug
        ep.mkdir(parents=True)
        (ep / "audio.mp3").write_bytes(b"\0")
        (ep / "episode.json").write_text(json.dumps({
            "slug": slug, "title": slug, "summary": "S.", "tags": tags,
            "date": "2026-11-27T13:01:00-08:00", "duration": 60, "bytes": 1}))
    station.build(root)
    ch = ET.parse(root / "calib" / "feed.xml").getroot().find("channel")
    assert ch.find("title").text == "Calib"
    items = ch.findall("item")
    assert [i.find("title").text for i in items] == ["a"]
    assert items[0].find("enclosure").attrib["url"] == \
        "https://example.github.io/podcast/episodes/a/audio.mp3"
    main = ET.parse(root / "feed.xml").getroot().findall("channel/item")
    assert len(main) == 2
    assert 'href="../episodes/a/"' in (root / "calib" / "index.html").read_text()
    assert 'href="calib/"' in (root / "index.html").read_text()


def _mc(**kw):
    q = {"question": "What is X?", "choices": ["right one", "wrong one a",
         "wrong b", "wrong c"], "answer": 0,
         "choice_feedback": ["yes", "no a", "no b", "no c"]}
    q.update(kw)
    return q


def test_choices_validation_rejects_giveaways():
    assert qz._choices_error(_mc()) is None
    assert "longest" in qz._choices_error(_mc(choices=[
        "a longer and carefully qualified answer", "no", "nah", "nope"]))
    assert "index" in qz._choices_error(_mc(answer=4))
    assert "duplicate" in qz._choices_error(_mc(choices=["a", "A", "b", "c"]))


def test_accept_shuffles_stably_and_strips_bad_choices():
    good, bad = dict(_mc(), level="foundation"), _mc(answer=9)
    assert qz._accept_choices(good) is None
    assert good["choices"][good["answer"]] == "right one"
    assert good["choice_feedback"][good["answer"]] == "yes"
    assert qz._accept_choices(bad) and "choices" not in bad and "answer" not in bad
    again = _mc()
    qz._accept_choices(again)
    assert again["choices"] == good["choices"]


def test_add_choices_retries_then_fills_foundation_only(monkeypatch):
    quiz = _quiz(); quiz.pop("outro")
    good = {k: _mc()[k] for k in ("choices", "answer", "choice_feedback")}
    giveaway = dict(good, choices=["the long right answer", "a", "b", "c"])
    prompts = []

    def fake(_b, _m, prompt, **k):
        prompts.append(prompt)
        return {"items": [giveaway if len(prompts) == 1 else good] * 3}
    monkeypatch.setattr(qz, "llm_call", fake)
    qz.add_choices(None, "m", quiz)
    assert len(prompts) == 2 and "rejected" in prompts[1]
    for idea in quiz["ideas"]:
        f, c, s = idea["ladder"]
        assert f["choices"][f["answer"]] == "right one"
        assert "choices" not in c and "choices" not in s


def test_hidden_tags_move_episodes_to_archive_channel(tmp_path):
    root = tmp_path / "st"
    root.mkdir()
    (root / "station.yaml").write_text(
        "title: T\ndescription: d\nauthor: me\n"
        "base_url: https://example.github.io/podcast\nhidden_tags: [archive]\n"
        "channels:\n  archive:\n    title: Early Archive\n    description: a\n"
        "    tags: [archive]\n")
    for slug, tags in (("old", ["archive"]), ("new", [])):
        ep = root / "episodes" / slug
        ep.mkdir(parents=True)
        (ep / "audio.mp3").write_bytes(b"\0")
        (ep / "episode.json").write_text(json.dumps({
            "slug": slug, "title": slug, "summary": "S.", "tags": tags,
            "date": "2026-12-04", "duration": 60, "bytes": 1}))
    station.build(root)
    titles = lambda f: [i.find("title").text for i in
                        ET.parse(f).getroot().findall("channel/item")]
    assert titles(root / "feed.xml") == ["new"]
    assert titles(root / "archive" / "feed.xml") == ["old"]
    assert (root / "episodes" / "old" / "index.html").exists()
