import elevenlabs_client as ec


def _seg(speaker, text):
    return {"speaker": speaker, "text": text}


DENSE = _seg("B", "Each run generates 256 tokens, 45 runs per cell, with a "
                  "30-second cool-down and OLMoE-1B-7B-0924 at 4.21 gigabytes.")
PLAIN = _seg("A", "So the router picks a few experts, but the runtime still "
                  "reads all of them from memory on every token.")


def test_numeric_density_counts_identifiers_once():
    assert ec._numeric_density([]) == 0.0
    assert ec._numeric_density([PLAIN]) == 0.0
    # 256, 45, 30-second, OLMoE-1B-7B-0924, 4.21
    assert ec._segment_numbers(DENSE["text"]) == 5


def test_prune_skips_llm_under_budget(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("LLM should not be called")
    monkeypatch.setattr(ec, "llm_call", boom)
    script = [PLAIN] * 10
    assert ec._prune_numbers(None, "m", script, "{}", 12) is script


def test_prune_rewrites_only_dense_turns(monkeypatch):
    script = [PLAIN, DENSE, PLAIN, dict(DENSE, interrupt=True)]
    seen = {}

    def fake(backend, model, prompt, **k):
        seen["prompt"] = prompt
        return {"1": "They repeated each run and let the board cool so "
                     "heat would not skew the timings, using a small "
                     "mixture-of-experts model.",
                "3": "Too short.",          # collapsed -> rejected
                "0": "Not chosen, ignored."}
    monkeypatch.setattr(ec, "llm_call", fake)
    out = ec._prune_numbers(None, "m", script, "{}", 12)
    assert "0. A:" not in seen["prompt"]
    assert out[0] == PLAIN and out[2] == PLAIN
    assert ec._segment_numbers(out[1]["text"]) == 0
    assert out[3] == script[3] and out[3]["interrupt"] is True
    assert [s["speaker"] for s in out] == [s["speaker"] for s in script]


def test_prune_keeps_script_on_bad_reply(monkeypatch):
    monkeypatch.setattr(ec, "llm_call", lambda *a, **k: ["not", "a", "dict"])
    script = [DENSE, PLAIN]
    assert ec._prune_numbers(None, "m", script, "{}", 12) is script


def test_number_rules_reach_every_generation_prompt():
    import inspect
    src = inspect.getsource(ec.generate_podcast_script)
    # common_style (parts + closing), episode bible, editorial pass
    assert src.count("{_NUMBER_DISCIPLINE_RULES}") == 3
    assert '"number_budget"' in src and '"core_insights"' in src


def test_goal_frames_multi_paper_intro():
    import inspect
    src = inspect.getsource(ec.generate_podcast_script)
    assert 'podcast_config.get("goal")' in src
    assert "multi_intro if (goal and num_papers > 1)" in src
    assert "EPISODE FOCUS (the operator's framing" in src
