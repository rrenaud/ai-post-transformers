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
