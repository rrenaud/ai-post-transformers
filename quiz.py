"""End-of-episode comprehension quiz.

Builds a question ladder per core idea (foundation -> core -> stretch),
each with a reference answer and grading rubric, and rewrites the
episode's closing so the hosts pose a few of the questions aloud, pause,
and point listeners to the gradeable quiz page in the episode notes.
The quiz JSON is the single source for both the spoken outro and the
web page (see station.py), so what is asked aloud is what gets graded.
"""
import json
import sys
import uuid
from pathlib import Path

from llm_backend import llm_call

LEVELS = ("foundation", "core", "stretch")

QUIZ_PROMPT = """You are writing a comprehension quiz for a two-host podcast episode.
Test whether a listener understood the IDEAS, not whether they memorized figures.

Pick the 3-4 most important ideas actually explained in the transcript. For each
idea write a ladder of exactly three questions:
- "foundation": a prerequisite concept a struggling listener needs first
  (what is X, what problem does Y solve). Answerable in a sentence.
- "core": the episode's main point about this idea, asked as why/how, not what.
- "stretch": transfer or critique: apply the idea to a new case, predict what
  breaks, or name the evidence that would settle an open question the
  episode raised.

For each question give:
- "reference_answer": 2-4 sentences, grounded ONLY in the transcript and the
  source text. Never introduce facts the episode does not support.
- "key_points": 2-4 short, independently checkable points a full answer covers.
- "misconceptions": 1-3 plausible wrong answers and why they are wrong.
- "hint": one sentence that nudges without giving it away.
Never ask for a specific number, score, date, or author name.

Then choose "spoken_questions": exactly 3 "core" or "foundation" questions, in
episode order, phrased to be heard, not read (short, one clause where possible).
Each is identified by its idea index and level.

Finally rewrite the episode ending. FINAL LINES below are the last lines of the
episode. Return "outro" as replacement segments for those lines that:
1. Keep the existing wrap-up takeaway (shortened if needed) from the same speaker.
2. Then Hal says, briefly, that before signing off he has a few questions to
   check understanding, and to pause the episode if you want more time.
3. Then the hosts alternate posing the 3 spoken questions, one per segment, each
   segment containing ONLY the question with a short lead-in. Do NOT answer them.
4. Then one segment saying the answers are not given here: the quiz page linked in
   the episode notes grades your answer, and gives an easier question if you are
   stuck or a harder one if you get it.
5. Then the original farewell (thanks for listening / goodbye), same speakers.
Use the same "A"/"B" speaker labels the FINAL LINES use for Hal and Ada.
Add "pause_after": 5 on each question segment.

Output ONLY JSON:
{{"title": "short quiz title",
  "ideas": [{{"idea": "one-sentence idea", "ladder": [
     {{"level": "foundation", "question": "...", "reference_answer": "...",
       "key_points": ["..."], "misconceptions": ["..."], "hint": "..."}},
     {{"level": "core", ...}}, {{"level": "stretch", ...}}]}}],
  "spoken_questions": [{{"idea": 0, "level": "core"}}],
  "outro": [{{"speaker": "A", "text": "...", "pause_after": 5}}]}}

FINAL LINES (to be replaced; speaker A is Hal, B is Ada unless shown otherwise):
{final_lines}

FULL TRANSCRIPT:
{transcript}

Source text (read from file, for grounding only):
{source_file}"""


def _valid_quiz(quiz):
    """Return an error string, or None if the quiz has the expected shape."""
    if not isinstance(quiz, dict):
        return "not a JSON object"
    ideas = quiz.get("ideas")
    if not isinstance(ideas, list) or not 2 <= len(ideas) <= 5:
        return "need 2-5 ideas"
    for i, idea in enumerate(ideas):
        ladder = idea.get("ladder") if isinstance(idea, dict) else None
        if not isinstance(ladder, list) or \
                [q.get("level") for q in ladder] != list(LEVELS):
            return f"idea {i} ladder must be foundation, core, stretch"
        for q in ladder:
            if not all(isinstance(q.get(k), str) and q[k].strip()
                       for k in ("question", "reference_answer")):
                return f"idea {i} has an empty question or answer"
            if not isinstance(q.get("key_points"), list) or not q["key_points"]:
                return f"idea {i} question lacks key_points"
    spoken = quiz.get("spoken_questions")
    if not isinstance(spoken, list) or len(spoken) != 3:
        return "need exactly 3 spoken_questions"
    for ref in spoken:
        try:
            idea = ideas[int(ref["idea"])]
            assert ref["level"] in LEVELS
        except (KeyError, IndexError, TypeError, ValueError, AssertionError):
            return f"bad spoken question reference {ref!r}"
    outro = quiz.get("outro")
    if not isinstance(outro, list) or len(outro) < 5 or not all(
            isinstance(s, dict) and s.get("speaker") in ("A", "B")
            and isinstance(s.get("text"), str) and s["text"].strip()
            for s in outro):
        return "outro must be >= 5 A/B segments"
    if sum(1 for s in outro if s.get("pause_after")) < 3:
        return "outro must pause after the 3 questions"
    return None


def generate_quiz(backend, model, script, source_text, final_count=3):
    """Build the quiz and the script with its quiz outro spliced in.

    Returns (quiz, new_script). On failure returns (None, script) so an
    episode is never lost to a quiz problem.
    """
    final_count = min(final_count, len(script) - 1)
    head, tail = script[:-final_count], script[-final_count:]
    work = Path.cwd() / ".claude" / "paper-context"
    work.mkdir(parents=True, exist_ok=True)
    source_file = work / f"quiz-{uuid.uuid4().hex[:8]}.txt"
    source_file.write_text(source_text, errors="replace")
    prompt = QUIZ_PROMPT.format(
        final_lines="\n".join(f'{s["speaker"]}: {s["text"]}' for s in tail),
        transcript="\n".join(f'{s["speaker"]}: {s["text"]}' for s in script),
        source_file=source_file)
    error = None
    for attempt in range(2):
        try:
            quiz = llm_call(backend, model, prompt, temperature=0.4,
                            max_tokens=12000)
        except Exception as e:
            error = e
            continue
        error = _valid_quiz(quiz)
        if error is None:
            break
        print(f"[Quiz] attempt {attempt + 1} rejected: {error}",
              file=sys.stderr)
    else:
        print(f"[Quiz] WARNING: no usable quiz ({error}); episode ships "
              "without one", file=sys.stderr)
        return None, script
    outro = [{k: v for k, v in s.items()
              if k in ("speaker", "text", "pause_after")} for s in quiz["outro"]]
    quiz = {k: v for k, v in quiz.items() if k != "outro"}
    print(f"[Quiz] {len(quiz['ideas'])} ideas x {len(LEVELS)} levels; "
          f"outro {len(outro)} segments", file=sys.stderr)
    return quiz, head + outro


# The web page substitutes the listener's answer for this marker, so the
# Python template is the single definition of the grading contract.
ANSWER_SLOT = "[[LISTENER_ANSWER]]"


def grading_prompt(quiz, idea_index, level, answer=ANSWER_SLOT):
    """Tutor prompt with the cheat sheet for one idea's whole ladder."""
    idea = quiz["ideas"][idea_index]
    q = next(x for x in idea["ladder"] if x["level"] == level)
    sheet = json.dumps(idea, indent=1)
    return (
        "You are a friendly tutor grading a podcast listener's answer.\n"
        f"Episode: {quiz.get('episode_title', quiz.get('title', ''))}\n"
        f"Idea: {idea['idea']}\n\n"
        f"QUESTION ({level}): {q['question']}\n"
        f"LISTENER'S ANSWER: {answer}\n\n"
        "CHEAT SHEET (do not reveal it before they answer):\n" + sheet + "\n\n"
        "Grade against key_points: say which points they got, which they "
        "missed, and correct any misconception, in a few sentences. Score "
        "0-3. If they scored 0-1, ask the next simpler question on the "
        "ladder (stretch -> core -> foundation) or give the hint. If they "
        "scored 2-3, ask the next harder one. Ask one question at a time, "
        "wait for their reply, and keep going up or down the ladder. Base "
        "grading only on the cheat sheet; don't add new facts.")
