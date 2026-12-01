"""End-of-episode comprehension quiz.

Builds a question ladder per core idea (foundation -> core -> stretch),
each with a reference answer and grading rubric, and rewrites the
episode's closing so the hosts pose a few of the questions aloud, pause,
and point listeners to the gradeable quiz page in the episode notes.
The quiz JSON is the single source for both the spoken outro and the
web page (see station.py), so what is asked aloud is what gets graded.
"""
import json
import random
import sys
import uuid
import zlib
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
The "foundation" question is also multiple choice; add:
- "choices": 4 options. One is right; the others are the plausible
  misconceptions a listener might hold. Same style and specificity for
  every option, and at least one wrong option LONGER than the right
  one, so neither length nor wording gives the answer away. No
  "all/none of the above".
- "answer": index of the right option.
- "choice_feedback": one sentence per option saying why it is right or
  wrong.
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
       "key_points": ["..."], "misconceptions": ["..."], "hint": "...",
       "choices": ["...", "...", "...", "..."], "answer": 0,
       "choice_feedback": ["...", "...", "...", "..."]}},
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


def _choices_error(q):
    """Return why q's multiple-choice fields are unusable, or None."""
    choices, fb, ans = q.get("choices"), q.get("choice_feedback"), q.get("answer")
    if not (isinstance(choices, list) and 3 <= len(choices) <= 5 and all(
            isinstance(c, str) and c.strip() for c in choices)):
        return "need 3-5 non-empty choices"
    if len({c.strip().lower() for c in choices}) != len(choices):
        return "duplicate choices"
    if not isinstance(ans, int) or isinstance(ans, bool) or \
            not 0 <= ans < len(choices):
        return "answer must index a choice"
    if not (isinstance(fb, list) and len(fb) == len(choices)):
        return "need one feedback line per choice"
    longest_wrong = max(len(c) for i, c in enumerate(choices) if i != ans)
    # LLMs write the right option longest; "pick the longest" must not work.
    if len(choices[ans]) > 1.05 * longest_wrong:
        return "the right option was the longest; make a wrong one longer"
    return None


def _accept_choices(q):
    """Keep and shuffle q's new choices if valid, else strip them.

    LLMs favour putting the right answer first, so the order is shuffled
    with a seed from the question text. A question whose choices fail
    validation stays open-ended rather than shipping a giveaway.
    Returns the validation error, or None.
    """
    err = _choices_error(q)
    if err:
        for k in ("choices", "answer", "choice_feedback"):
            q.pop(k, None)
        return err
    order = list(range(len(q["choices"])))
    random.Random(zlib.crc32(q["question"].encode())).shuffle(order)
    q["choices"] = [q["choices"][i] for i in order]
    q["choice_feedback"] = [q["choice_feedback"][i] for i in order]
    q["answer"] = order.index(q["answer"])
    return None


CHOICES_PROMPT = """Turn each quiz question below into multiple choice.
For each, write 4 options: the right one (consistent with the reference
answer) and 3 wrong ones drawn from plausible misconceptions. Same
length, style and specificity for every option, so neither length nor
wording gives the answer away: make at least one wrong option LONGER
than the right one. No "all/none of the above". Give
"choice_feedback": one sentence per option saying why it is right or
wrong, and "answer": the index of the right option.

Output ONLY JSON: {{"items": [{{"choices": ["..."], "answer": 0,
"choice_feedback": ["..."]}}]}}, one item per question, same order.

QUESTIONS:
{questions}{retry_note}"""


def add_choices(backend, model, quiz, level="foundation", attempts=3):
    """Add multiple choice to `level` questions that lack it.

    Questions whose choices still fail validation after `attempts`
    rounds stay open-ended.
    """
    note = ""
    for _ in range(attempts):
        todo = [q for idea in quiz["ideas"] for q in idea["ladder"]
                if q["level"] == level and "choices" not in q]
        if not todo:
            break
        listing = json.dumps([{k: q.get(k) for k in (
            "question", "reference_answer", "misconceptions")} for q in todo],
            indent=1)
        try:
            items = llm_call(backend, model, CHOICES_PROMPT.format(
                questions=listing, retry_note=note),
                temperature=0.4, max_tokens=6000).get("items", [])
        except Exception as e:
            print(f"[Quiz] choices attempt failed: {e}", file=sys.stderr)
            continue
        errors = set()
        for q, item in zip(todo, items):
            if isinstance(item, dict):
                q.update({k: item.get(k) for k in
                          ("choices", "answer", "choice_feedback")})
                err = _accept_choices(q)
                if err:
                    errors.add(err)
        note = ("\n\nA previous attempt was rejected: " + "; ".join(
            sorted(errors)) + ".") if errors else ""
    missing = sum(1 for idea in quiz["ideas"] for q in idea["ladder"]
                  if q["level"] == level and "choices" not in q)
    if missing:
        print(f"[Quiz] {missing} {level} question(s) left open-ended",
              file=sys.stderr)
    return quiz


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
    for idea in quiz["ideas"]:
        for q in idea["ladder"]:
            if "choices" in q:
                _accept_choices(q)
    quiz = add_choices(backend, model, quiz)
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
        "wait for their reply, and keep going up or down the ladder. When a "
        "question has choices, list them lettered A, B, C... and accept a "
        "letter. Base "
        "grading only on the cheat sheet; don't add new facts.")
