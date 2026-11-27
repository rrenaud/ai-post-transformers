"""ElevenLabs TTS client for podcast generation using regular text-to-speech API.

Pipeline:
  Pass 0: Topic classification — identify key topics, check which are new to the podcast
  Pass 1: Background research — for new topics, find surveys/comparisons/foundational refs
  Pass 2: Concept analysis — identify what needs explaining for the audience
  Pass 3: Script generation — produce the conversation with all context
"""
import os
import re
import sys
import time
import requests
import json
from pathlib import Path

from llm_backend import get_llm_backend, llm_call

BASE_URL = "https://api.elevenlabs.io/v1"


def get_api_key():
    key = os.environ.get("ELEVEN_API_KEY") or os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("Set ELEVEN_API_KEY or ELEVENLABS_API_KEY")
    return key


_tts_config = None  # Module-level config for TTS backend selection


# Pronunciation fixes applied to text BEFORE it reaches the TTS engine.
# The on-disk transcript and SRT keep the original spelling so listeners
# reading along see "arXiv". TTS engines pronounce "arXiv" as "ar-zive"
# or "ar-X-eye-V" — none of those are right. The community pronunciation
# is "archive" (Paul Ginsparg's original intent: X is the Greek letter
# chi, so arXiv = archive).
#
# Each entry uses a regex with word boundaries so we don't accidentally
# rewrite substrings (e.g. "LLM" should not match "LLMs" wholesale —
# we want "L L M's" → handle both forms explicitly).
import re as _re

_PRONUNCIATION_FIXES = [
    # (compiled regex, replacement) — applied in order
    (_re.compile(r"\barXiv\b", _re.IGNORECASE), "archive"),
    # Host names: ensure they're pronounced as words, not spelled
    # VERA (new host) must be pronounced as "Vera" not "V-E-R-A"
    (_re.compile(r"\bVERA\b"), "Vera"),
    # Company names: "Baseten" is pronounced "base ten", not "basiton".
    # The transcripts spell it "Baseten"; the "Baseton" spelling is a
    # safety net. Matches the possessive too ("Baseten's" -> "base
    # ten's"). Add more firms here as they come up.
    (_re.compile(r"\bBaset[eo]n\b", _re.IGNORECASE), "base ten"),
    # Acronyms: spell out so TTS pronounces letter-by-letter rather
    # than mangling them as syllables.
    (_re.compile(r"\bLLMs\b"), "L L Ms"),
    (_re.compile(r"\bLLM\b"), "L L M"),
    (_re.compile(r"\bvLLM\b"), "v L L M"),
    # GPU / GPUs: "G P Us" gets read as "gee pee us" (uhs) by some TTS
    # engines because they treat trailing "Us" as the word "us". Use
    # the phonetic word "yous" / "you" so the audio is "gee pee
    # yooz" / "gee pee yoo" regardless of engine. The transcript on
    # disk keeps the original "GPU" / "GPUs" spelling — this rewrite
    # only happens at the TTS boundary.
    (_re.compile(r"\bGPUs\b"), "G P yous"),
    (_re.compile(r"\bGPU's\b"), "G P yous"),
    (_re.compile(r"\bGPU\b"), "G P you"),
    (_re.compile(r"\bTPUs\b"), "T P yous"),
    (_re.compile(r"\bTPU's\b"), "T P yous"),
    (_re.compile(r"\bTPU\b"), "T P you"),
    (_re.compile(r"\bHBM\b"), "H B M"),
    (_re.compile(r"\bSRAM\b"), "S RAM"),
    (_re.compile(r"\bDRAM\b"), "D RAM"),
    (_re.compile(r"\bKV cache\b", _re.IGNORECASE), "K V cache"),
    (_re.compile(r"\bCUDA\b"), "Cooda"),
    (_re.compile(r"\bMoE\b"), "M o E"),
    (_re.compile(r"\bRoPE\b"), "Rope"),
    (_re.compile(r"\bMLP\b"), "M L P"),
    (_re.compile(r"\bRLHF\b"), "R L H F"),
    (_re.compile(r"\bSGD\b"), "S G D"),
]


def _pronounce_for_tts(text: str) -> str:
    """Apply pronunciation fixes for technical terms TTS engines mangle.

    The original text is preserved on disk in the script JSON, transcript
    .txt, and SRT subtitles — we only rewrite at the TTS boundary so the
    listener hears the right thing while a reader sees the right thing.
    """
    if not text:
        return text
    out = text
    for pat, repl in _PRONUNCIATION_FIXES:
        out = pat.sub(repl, out)
    return out


def _load_host_soul_profiles():
    """Load SOUL.md personality profiles for all hosts.

    Returns dict mapping host_name → personality version and traits.
    Personality versions evolve to bring dynamic engagement to each episode.
    """
    profiles = {}
    hosts = ["Hal", "Ada", "VERA"]

    for host in hosts:
        soul_path = Path(__file__).parent / "hosts" / host.lower() / "SOUL.md"
        if soul_path.exists():
            try:
                content = soul_path.read_text()
                # Extract personality_version and description from YAML frontmatter
                version = None
                description = None

                if "personality_version:" in content:
                    match = re.search(r'personality_version:\s*([0-9.]+[a-z\-]*)', content)
                    if match:
                        version = match.group(1)

                # Extract description (first line after opening ---)
                lines = content.split('\n')
                for i, line in enumerate(lines):
                    if line.startswith('description:'):
                        desc_match = re.search(r'description:\s*(.+)', line)
                        if desc_match:
                            description = desc_match.group(1).strip().strip('"\'')
                        break

                if version:
                    profiles[host] = {
                        "version": version,
                        "soul_file": str(soul_path),
                        "description": description or f"{host}'s evolving personality",
                        "exists": True
                    }
                    print(f"[Podcast]   Loaded {host} SOUL v{version}", file=sys.stderr)
            except Exception as e:
                print(f"[Podcast]   Warning: Could not load {host} SOUL.md: {e}", file=sys.stderr)

    return profiles


def podcast_work_dir():
    """Scratch space for generation: per-segment audio, Kokoro scripts and
    wavs, the podcast_* assembly directory.

    Not /tmp. On the generation host /tmp is a small tmpfs shared with
    every other job on the box, and it has filled up under unrelated work
    while an episode was rendering: Kokoro then died with ENOSPC on its wav,
    and the fallback made things worse. A directory on the home filesystem
    has hundreds of gigabytes to spare. Override with PODCAST_WORK_DIR.
    """
    path = os.environ.get("PODCAST_WORK_DIR") or os.path.expanduser(
        "~/.cache/ai-post-transformers/work")
    os.makedirs(path, exist_ok=True)
    return path


def _require_free_space(path, min_bytes, what):
    """Fail early and clearly instead of letting a backend die mid-write."""
    import shutil
    free = shutil.disk_usage(path).free
    if free < min_bytes:
        raise RuntimeError(
            f"{what}: only {free / 2**20:.0f} MB free under {path}; "
            f"need {min_bytes / 2**20:.0f} MB")


_PIPER_COMMAND = None


def _piper_command():
    """The command that runs Piper, resolved once.

    The `piper` wrapper on PATH runs whatever `python3` is, and the piper_tts
    package is installed for one specific interpreter; after a system Python
    upgrade the wrapper imports nothing and every episode that reached the
    Piper fallback died with ModuleNotFoundError. Prefer an interpreter that
    can actually import the module, and say what was tried when none can.
    """
    global _PIPER_COMMAND
    if _PIPER_COMMAND is not None:
        return _PIPER_COMMAND
    import shutil, subprocess
    tried = []
    candidates = []
    if os.environ.get("PIPER_PYTHON"):
        candidates.append(os.environ["PIPER_PYTHON"])
    candidates += [sys.executable, "python3.13", "python3.12", "python3"]
    for python in candidates:
        exe = shutil.which(python) if not os.path.isabs(python) else python
        if not exe or not os.path.exists(exe):
            tried.append(f"{python}: not found")
            continue
        probe = subprocess.run([exe, "-c", "import piper"], capture_output=True, text=True)
        if probe.returncode == 0:
            _PIPER_COMMAND = [exe, "-m", "piper"]
            return _PIPER_COMMAND
        tried.append(f"{exe}: no piper module")
    if shutil.which("piper"):
        # Last resort: the wrapper, which may or may not import.
        _PIPER_COMMAND = ["piper"]
        return _PIPER_COMMAND
    raise RuntimeError("no interpreter can import piper (" + "; ".join(tried) + ")")


def tts_segment(text, voice_id, output_path, config=None):
    """Generate speech using configured TTS backend with fallback chain.

    Backend selection (from config.yaml podcast.tts_backend):
      - 'elevenlabs': Use ElevenLabs only
      - 'kokoro': Use Kokoro only
      - 'piper': Use Piper only
      - 'auto' (default): Try ElevenLabs -> Kokoro -> Piper
    """
    global _tts_config
    if config is not None:
        _tts_config = config

    # Apply pronunciation fixes for arXiv, LLM, GPU, etc. before the
    # text hits any TTS engine. Transcript files written separately
    # keep the original spelling.
    text = _pronounce_for_tts(text)

    backend = os.environ.get("PODCAST_TTS_BACKEND", "auto")
    if backend == "auto" and _tts_config:
        backend = _tts_config.get("podcast", {}).get("tts_backend", "auto")

    if backend == "piper":
        return _tts_piper(text, voice_id, output_path)

    if backend == "kokoro":
        return _tts_kokoro(text, voice_id, output_path)

    if backend == "elevenlabs":
        return _tts_elevenlabs(text, voice_id, output_path)

    # 'auto' mode: ElevenLabs -> Kokoro -> Piper fallback chain
    try:
        return _tts_elevenlabs(text, voice_id, output_path)
    except Exception as e:
        if "quota_exceeded" not in str(e) and "API key" not in str(e):
            raise
        print(f"[TTS] ElevenLabs unavailable, trying Kokoro", file=sys.stderr)

    try:
        return _tts_kokoro(text, voice_id, output_path)
    except Exception as e:
        print(f"[TTS] Kokoro failed ({e}), falling back to Piper", file=sys.stderr)

    return _tts_piper(text, voice_id, output_path)


def _tts_elevenlabs(text, voice_id, output_path):
    """Generate speech using ElevenLabs API."""
    key = get_api_key()
    el = (_tts_config or {}).get("elevenlabs", {})
    # ELEVENLABS_MODEL lets one episode use a different quality tier.
    model = os.environ.get("ELEVENLABS_MODEL") or el.get("model",
                                                         "eleven_multilingual_v2")
    resp = requests.post(
        f"{BASE_URL}/text-to-speech/{voice_id}",
        params={"output_format": el.get("output_format", "mp3_44100_128")},
        headers={"xi-api-key": key, "Content-Type": "application/json"},
        json={
            "text": text,
            "model_id": model,
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.75}
        },
        stream=True,
        timeout=300,
    )
    if resp.status_code == 200:
        with open(output_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=4096):
                f.write(chunk)
        return output_path
    if "quota_exceeded" in resp.text:
        raise RuntimeError("quota_exceeded")
    raise RuntimeError(f"TTS failed ({resp.status_code}): {resp.text[:200]}")


def _tts_piper(text, voice_id, output_path):
    """Generate TTS using local Piper voices."""
    import subprocess, os
    # Map voice IDs to Piper voice models
    # Ada (HBQuDIqftrmAQQAHSWnF) -> amy (female American)
    # VERA (21m00Tcm4TlvDq8ikWAM) -> libritts_high/2559 (different female voice)
    if voice_id == "HBQuDIqftrmAQQAHSWnF":
        # Ada: standard female voice
        model = os.path.expanduser("~/.cache/huggingface/hub/models--rhasspy--piper-voices/"
            "snapshots/834f23262168a7e809179465e4113f23f5a7d1f7/en/en_US/amy/medium/en_US-amy-medium.onnx")
    elif voice_id == "21m00Tcm4TlvDq8ikWAM":
        # VERA: alternative female voice (if available, fallback to amy)
        vera_model = os.path.expanduser("~/.cache/huggingface/hub/models--rhasspy--piper-voices/"
            "snapshots/834f23262168a7e809179465e4113f23f5a7d1f7/en/en_GB/alba/medium/en_GB-alba-medium.onnx")
        # Use British female voice (alba) if available, else fall back to amy
        model = vera_model if os.path.exists(vera_model) else os.path.expanduser("~/.cache/huggingface/hub/models--rhasspy--piper-voices/"
            "snapshots/834f23262168a7e809179465e4113f23f5a7d1f7/en/en_US/amy/medium/en_US-amy-medium.onnx")
    else:
        model = os.path.expanduser("~/devel/piper-voices/lessac.onnx")
    wav_path = output_path + ".wav"
    try:
        proc = subprocess.run(
            _piper_command() + ["--model", model, "--output_file", wav_path],
            input=text, capture_output=True, text=True, timeout=120
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Piper TTS failed: {proc.stderr[:200]}")
        subprocess.run(
            ["ffmpeg", "-y", "-i", wav_path, "-codec:a", "libmp3lame", "-b:a", "64k", output_path],
            capture_output=True, timeout=60
        )
        return output_path
    finally:
        # Always clean up the intermediate wav, even on ffmpeg failure.
        if os.path.exists(wav_path):
            try:
                os.unlink(wav_path)
            except OSError:
                pass


def sweep_stale_podcast_tmp(max_age_hours=2, tmp_dir=None):
    """Delete stale podcast artifacts from crashed/killed runs.

    Removes:
      - {tmp_dir}/podcast_* directories older than max_age_hours
      - {tmp_dir}/kokoro_tts_*.py and kokoro_out_*.wav older than max_age_hours

    Called at the start of generation so a prior failed run can't
    leave the scratch space full.  Best-effort: failures are logged
    and ignored.  With tmp_dir unset it sweeps the work directory and
    /tmp, where earlier versions of this pipeline left their files.

    The tmp_dir parameter exists so tests can target a pytest-provided
    directory without monkey-patching glob.
    """
    import glob, shutil, time

    if tmp_dir is None:
        return sum(sweep_stale_podcast_tmp(max_age_hours, d)
                   for d in (podcast_work_dir(), "/tmp"))

    cutoff = time.time() - (max_age_hours * 3600)
    removed = 0
    freed_bytes = 0

    # podcast_* directories
    for path in glob.glob(os.path.join(tmp_dir, "podcast_*")):
        try:
            st = os.stat(path)
            if st.st_mtime >= cutoff:
                continue
            if os.path.isdir(path):
                # Estimate freed space before removal
                for root, _dirs, files in os.walk(path):
                    for f in files:
                        try:
                            freed_bytes += os.path.getsize(
                                os.path.join(root, f))
                        except OSError:
                            pass
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
        except OSError:
            pass

    # Stray kokoro artifacts and stale thumb-gen PNGs.  The thumb
    # generator in rss.py downloads cover images to tempfile
    # NamedTemporaryFile(suffix=".png") which produces /tmp/tmp*.png.
    # A try/finally now cleans those on success, but older code
    # left leaks, so sweep any that persist across worker ticks.
    for pattern_suffix in ("kokoro_tts_*.py",
                           "kokoro_out_*.wav",
                           "tmp*.png"):
        for path in glob.glob(os.path.join(tmp_dir, pattern_suffix)):
            try:
                st = os.stat(path)
                if st.st_mtime >= cutoff:
                    continue
                freed_bytes += st.st_size
                os.unlink(path)
                removed += 1
            except OSError:
                pass

    if removed:
        mb = freed_bytes / (1024 * 1024)
        print(f"[Podcast] Cleaned {removed} stale tmp artifacts "
              f"(freed {mb:.1f} MB)", file=sys.stderr)
    return removed


_KOKORO_WORKER = None


def _kokoro_worker():
    """Start (once) a kokoro_worker.py subprocess, or None if unconfigured.

    podcast.kokoro_python (or $KOKORO_PYTHON) names an interpreter that
    can import kokoro; the model then loads once for the whole episode.
    """
    global _KOKORO_WORKER
    import subprocess
    py = os.environ.get("KOKORO_PYTHON") or (
        (_tts_config or {}).get("podcast", {}).get("kokoro_python"))
    if not py:
        return None
    py = os.path.expanduser(py)
    if _KOKORO_WORKER is None or _KOKORO_WORKER.poll() is not None:
        worker = Path(__file__).parent / "kokoro_worker.py"
        _KOKORO_WORKER = subprocess.Popen(
            [py, "-I", str(worker)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1)
        ready = _KOKORO_WORKER.stdout.readline()
        if '"ready"' not in ready:
            raise RuntimeError(f"Kokoro worker failed to start: {ready!r}")
    return _KOKORO_WORKER


def _kokoro_voice(voice_id):
    # Ada Shannon -> American female; VERA -> British female; else male.
    return {"HBQuDIqftrmAQQAHSWnF": "af_kore",
            "21m00Tcm4TlvDq8ikWAM": "bf_emma"}.get(voice_id, "bm_george")


def _tts_kokoro_local(worker, text, voice_id, output_path):
    import subprocess
    wav_path = str(Path(output_path).with_suffix(".wav"))
    worker.stdin.write(json.dumps({"text": text,
                                   "voice": _kokoro_voice(voice_id),
                                   "wav": wav_path}) + "\n")
    worker.stdin.flush()
    reply = json.loads(worker.stdout.readline() or '{"ok": false}')
    if not reply.get("ok"):
        raise RuntimeError(f"Kokoro TTS failed: {reply.get('error')}")
    conv = subprocess.run(
        ["ffmpeg", "-y", "-i", wav_path, "-codec:a", "libmp3lame",
         "-b:a", "64k", output_path], capture_output=True, timeout=120)
    if conv.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed: {conv.stderr[:200]}")
    os.remove(wav_path)
    return output_path


def _tts_kokoro(text, voice_id, output_path):
    """Generate TTS using Kokoro: a local worker if configured, else Docker.

    Kokoro runs in a Docker container with Python 3.12. This function writes
    a temporary Python script, executes it inside the container, and converts
    the resulting wav to mp3.
    """
    worker = _kokoro_worker()
    if worker is not None:
        return _tts_kokoro_local(worker, text, voice_id, output_path)

    import subprocess
    import tempfile
    import uuid

    # Map ElevenLabs voice IDs to Kokoro voices
    # Ada Shannon (HBQuDIqftrmAQQAHSWnF) -> af_kore (American female)
    # VERA (21m00Tcm4TlvDq8ikWAM) -> bf_emma (British female, distinct voice)
    # All others: male default -> bm_george
    if voice_id == "HBQuDIqftrmAQQAHSWnF":
        kokoro_voice = "af_kore"  # Ada uses American female
    elif voice_id == "21m00Tcm4TlvDq8ikWAM":
        kokoro_voice = "bf_emma"  # VERA uses British female (distinct voice)
    else:
        kokoro_voice = "bm_george"  # Default to male

    # Unique scratch paths under the work directory, which the container
    # sees at the same path. A minute of 24 kHz float audio is about 6 MB;
    # ask for a comfortable margin before starting a 2 GB container.
    work = podcast_work_dir()
    _require_free_space(work, 256 * 2**20, "Kokoro TTS")
    script_id = uuid.uuid4().hex[:8]
    script_path = os.path.join(work, f"kokoro_tts_{script_id}.py")
    wav_path = os.path.join(work, f"kokoro_out_{script_id}.wav")

    # Write the Python script for Kokoro
    # Escape backslashes first, then quotes, to avoid double-escaping
    escaped_text = text.replace("\\", "\\\\").replace('"', '\\"')
    script_content = f'''#!/usr/bin/env python3
import soundfile as sf
from kokoro import KPipeline

text = """{escaped_text}"""
voice = "{kokoro_voice}"
output_path = "{wav_path}"

p = KPipeline(lang_code='a')  # American English
audio_chunks = []
for _, _, audio in p(text, voice=voice):
    audio_chunks.append(audio.detach().cpu().numpy())

import numpy as np
full_audio = np.concatenate(audio_chunks)
sf.write(output_path, full_audio, 24000)
print(f"Wrote {{len(full_audio)}} samples to {{output_path}}")
'''

    try:
        # Write the script where the container will read it.
        with open(script_path, "w") as f:
            f.write(script_content)

        # Run Kokoro via Docker, with the work directory bind-mounted at
        # the same path so the script's paths hold inside the container.
        proc = subprocess.run(
            ["sg", "docker", "-c",
             f"docker run --rm --entrypoint python3 -v {work}:{work} kokoro-tts {script_path}"],
            capture_output=True, text=True, timeout=300
        )

        if proc.returncode != 0:
            raise RuntimeError(f"Kokoro TTS failed: {proc.stderr[:200]}")

        if not os.path.exists(wav_path):
            raise RuntimeError(f"Kokoro TTS did not produce output: {wav_path}")

        # Convert wav to mp3
        conv_proc = subprocess.run(
            ["ffmpeg", "-y", "-i", wav_path, "-codec:a", "libmp3lame", "-b:a", "64k", output_path],
            capture_output=True, timeout=60
        )
        if conv_proc.returncode != 0:
            raise RuntimeError(f"ffmpeg conversion failed: {conv_proc.stderr[:200]}")

        return output_path

    finally:
        # Cleanup temp files
        for path in [script_path, wav_path]:
            if os.path.exists(path):
                try:
                    os.unlink(path)
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# Pass 0: Topic Classification
# ---------------------------------------------------------------------------

def _infer_source_metadata(text):
    """Infer publication source and metadata from paper text.

    Checks for known sources:
    - transformer-circuits.pub → Anthropic Interpretability Research
    - arxiv.org → Preprint server (standard)
    - lesswrong.com → LessWrong blog post

    Returns dict with inferred source info (affiliation, source_type, etc).
    """
    source_meta = {}

    # Check for transformer-circuits.pub. Extracted HTML pages usually
    # carry the site header and byline rather than their own URL, so
    # match those content markers too.
    tl = text.lower()
    header = tl[:2000]
    if ("transformer-circuits.pub" in tl or "circuits.pub" in tl
            or "anthropic interpretability team" in tl
            or ("transformer circuits" in header and "anthropic" in tl)):
        source_meta = {
            "source_type": "Anthropic Interpretability Research",
            "affiliation": "Anthropic",
            "likely_authors_affiliation": "Anthropic",
            "pub_venue": "Transformer Circuits",
            "is_anthropic": True
        }
    # Check for LessWrong
    elif "lesswrong.com" in text.lower():
        source_meta = {
            "source_type": "LessWrong blog post",
            "pub_venue": "LessWrong",
        }
    # Standard arXiv
    elif "arxiv.org" in text.lower():
        source_meta = {
            "source_type": "Preprint server",
            "pub_venue": "arXiv",
        }

    return source_meta


def _topic_classification_pass(text, covered_topics, config, backend):
    """Identify key topics in the paper and flag which are new to the podcast."""
    model = config.get("podcast", {}).get("analysis_model", "sonnet")

    covered_list = ", ".join(sorted(covered_topics)) if covered_topics else "(none yet)"

    # Infer source metadata early
    source_meta = _infer_source_metadata(text)
    source_hint = ""
    if source_meta.get("source_type"):
        source_hint = f"\n\nNOTE: This appears to be from {source_meta['source_type']}. "
        if source_meta.get("is_anthropic"):
            source_hint += "This is published research from Anthropic's Interpretability team."

    prompt = f"""You are classifying topics for an AI research podcast.

Given this paper, identify the 3-5 KEY TOPICS it covers (e.g., "Gaussian Processes",
"Spectral Methods", "Kernel Approximation", "Bayesian Inference").

Topics already covered in previous podcast episodes: {covered_list}

For each topic, indicate whether it's NEW (never covered) or RETURNING (covered before).

Also extract the paper's AUTHORS (full names as they appear on the paper), TITLE, and
INSTITUTION(S)/LAB(S) (e.g., "NVIDIA", "Google DeepMind", "MIT").{source_hint}

Output as JSON:
{{
  "topics": [
    {{"name": "...", "is_new": true, "relevance": "one sentence on why this topic matters to the paper"}}
  ],
  "authors": ["First Last", "First Last", ...],
  "title": "Full paper title",
  "institutions": ["NVIDIA", "UT Austin", ...]
}}
Only output JSON.

Paper content:
{text[:6000]}"""

    result = llm_call(backend, model, prompt)

    # Apply source metadata if we detected a known source
    if result and source_meta:
        authors = result.get("authors", [])
        institutions = result.get("institutions", [])

        # For Anthropic research, ALWAYS ensure Anthropic is in institutions
        # (even if individual authors are extracted, the paper is from Anthropic)
        if source_meta.get("is_anthropic"):
            institutions = institutions or []
            if "Anthropic" not in institutions:
                institutions.append("Anthropic")
            result["institutions"] = institutions

            # If authors are empty/unknown, use Anthropic team as fallback
            if not authors or len(authors) == 0 or any("unknown" in str(a).lower() for a in authors):
                result["authors"] = ["Anthropic Interpretability Research Team"]
                print("[Podcast]   ⚠️  Injected Anthropic author metadata (source: transformer-circuits.pub)", file=sys.stderr)
            else:
                # Authors were extracted; just note Anthropic affiliation
                print(f"[Podcast]   ✓ Anthropic affiliation added to institutions", file=sys.stderr)

    return result


def _find_shared_authors(authors, conn):
    """Check if any authors of the current paper also authored prior covered papers.

    Returns a list of dicts:
      [{"author": "Name", "prior_paper": "title", "prior_arxiv": "id"}, ...]
    """
    import json as _json
    if not authors:
        return []

    # Normalize author names to lowercase for matching
    current_authors = {a.lower().strip(): a for a in authors}
    shared = []

    rows = conn.execute("SELECT arxiv_id, title, authors FROM papers").fetchall()
    for row in rows:
        try:
            prior_authors = _json.loads(row["authors"]) if row["authors"] else []
        except (TypeError, _json.JSONDecodeError):
            continue
        for pa in prior_authors:
            pa_lower = pa.lower().strip() if isinstance(pa, str) else ""
            if pa_lower in current_authors:
                shared.append({
                    "author": current_authors[pa_lower],
                    "prior_paper": row["title"],
                    "prior_arxiv": row["arxiv_id"],
                })
    return shared


# ---------------------------------------------------------------------------
# Pass 1: Background Research for New Topics
# ---------------------------------------------------------------------------

def _background_research_pass(text, new_topics, config, backend):
    """For new topics, find surveys, foundational papers, and comparisons."""
    model = config.get("podcast", {}).get("analysis_model", "sonnet")

    topics_str = "\n".join([f"- {t['name']}: {t['relevance']}" for t in new_topics])

    prompt = f"""You are a research librarian preparing background material for an AI podcast.

The podcast has NEVER covered these topics before. The audience is technically literate
(ML engineers, researchers) but may not know these areas well.

NEW TOPICS TO RESEARCH:
{topics_str}

For EACH new topic, provide:

1. WHAT IT IS: Plain-language explanation with comparison to more familiar approaches.
   For example, if the topic is "Gaussian Processes", explain:
   - What a GP is vs a neural network (key structural differences)
   - Why GPs never dominated like NNs did (scaling O(N³), fixed kernels vs learned features,
     GPU/SGD revolution favoring NNs)
   - Where GPs still shine (uncertainty quantification, small data, Bayesian optimization)

2. KEY SURVEY/COMPARISON PAPERS: For each topic, list 2-4 important papers that help
   contextualize it. For each paper provide:
   - Full title
   - Authors (main ones)
   - Year of publication
   - One paragraph on what it showed and why it matters
   - Whether anyone in industry adopted the ideas

3. INDUSTRY ADOPTION: Has this topic been adopted at scale? By whom? If not, why not?

4. RELATIONSHIP TO NEURAL NETWORKS: How does this topic connect to or diverge from
   mainstream deep learning? This is critical — our audience thinks in terms of
   transformers, SGD, and GPUs.

Output as JSON:
{{
  "background": [
    {{
      "topic": "...",
      "explanation": "multi-paragraph explanation...",
      "vs_neural_networks": "specific comparison...",
      "why_not_mainstream": "why this hasn't dominated...",
      "industry_adoption": "who uses it and how...",
      "key_papers": [
        {{
          "title": "...",
          "authors": "...",
          "year": "...",
          "summary": "paragraph summary...",
          "industry_impact": "..."
        }}
      ]
    }}
  ]
}}
Only output JSON.

Paper being discussed (for context):
{text[:6000]}"""

    return llm_call(backend, model, prompt)


# ---------------------------------------------------------------------------
# Pass 2: Concept Analysis + Critical Questions
# ---------------------------------------------------------------------------

def _concept_analysis_pass(text, background_context, config, backend):
    """Identify concepts needing explanation and critical questions, informed by background."""
    model = config.get("podcast", {}).get("analysis_model", "sonnet")

    bg_text = ""
    if background_context:
        for bg in background_context.get("background", []):
            bg_text += f"\n### {bg['topic']}\n{bg['explanation']}\n"
            bg_text += f"vs NNs: {bg.get('vs_neural_networks', '')}\n"

    prompt = f"""You are a research analyst preparing a podcast about an AI/ML paper or report.

BACKGROUND RESEARCH already done on new topics:
{bg_text if bg_text else "(all topics previously covered)"}

Now analyze the specific paper/report and identify:

1. CRITICAL QUESTIONS a skeptical, well-informed reader should ask.
   Generate questions that are SPECIFIC and RELEVANT to this particular work.
   
   DO NOT ask generic boilerplate questions. In particular:
   - Do NOT ask "has anyone adopted this?" for technologies that are ALREADY widely
     deployed (e.g., LLM reasoning, transformers, attention mechanisms, fine-tuning,
     RLHF, chain-of-thought). Only ask about adoption for genuinely niche or
     unproven methods.
   - Do NOT ask "does this scale?" for methods already running at scale.
   - DO ask about methodology: Are the claims well-supported by the data? Are there
     confounding factors? Is the sample representative? Are the baselines fair?
   - DO scrutinize EXPERIMENTAL SCALE: What models/datasets were actually tested?
     Are the experiments at toy scale (e.g., GPT-2 124M) while claiming general applicability?
     Does fine-tuning at 8B prove the method works for pretraining at 8B? Be specific about
     what was tested vs what is claimed. If a paper says "memory efficient training" but only
     tests on small models or only fine-tuning, that's a critical gap worth discussing.
   - DO ask about what's missing: What perspectives or data are absent?
   - DO challenge assumptions specific to THIS work.

2. ADDITIONAL REFERENCES from the paper's citations or related work that deserve discussion.
   For each, give title, authors, year, and why it matters.

3. BLIND SPOT ANALYSIS — The paper focuses on one framing. Think about what it IGNORES:
   - Are there other uses of the artifacts/components this paper modifies?
     (e.g., if a paper quantizes optimizer states, who else uses those states for
     pruning, merging, continual learning, inference, etc.?)
   - Does the paper's optimization break something downstream it doesn't discuss?
   - What implicit assumptions does the paper make about how its components are used?
   - Are there recent papers (2024-2026) that give NEW value to what this paper treats
     as disposable or unimportant?
   Generate 1-3 blind spot questions that a reviewer would raise.

4. SCOPE vs CLAIMS — Compare what the paper CLAIMS (title, abstract, introduction) vs
   what it ACTUALLY TESTS (experiments section). Identify any gap between the two.
   Be specific: list claimed scope and actual experimental scope side by side.

Output as JSON:
{{
  "critical_questions": ["..."],
  "additional_references": [{{"title": "...", "authors": "...", "year": "...", "relevance": "..."}}],
  "blind_spots": ["..."],
  "scope_vs_claims": {{
    "claimed_scope": "...",
    "actual_experimental_scope": "...",
    "gap_assessment": "..."
  }}
}}
Only output JSON.

Paper content (read from file):
{text[:8000]}"""

    import uuid
    from pathlib import Path as _Path
    paper_context_dir = _Path.cwd() / ".claude" / "paper-context"
    paper_context_dir.mkdir(parents=True, exist_ok=True)
    paper_file = str(paper_context_dir / f"pass2-{uuid.uuid4().hex[:8]}.txt")
    with open(paper_file, 'w', errors="replace") as f:
        f.write(text)

    prompt = f"""You are a research analyst preparing a podcast about an AI/ML paper or report.

BACKGROUND RESEARCH already done on new topics:
{bg_text if bg_text else "(all topics previously covered)"}

Now analyze the specific paper/report and identify:

1. CRITICAL QUESTIONS a skeptical, well-informed reader should ask.
   Generate questions that are SPECIFIC and RELEVANT to this particular work.

   DO NOT ask generic boilerplate questions. In particular:
   - Do NOT ask "has anyone adopted this?" for technologies that are ALREADY widely
     deployed (e.g., LLM reasoning, transformers, attention mechanisms, fine-tuning,
     RLHF, chain-of-thought). Only ask about adoption for genuinely niche or
     unproven methods.
   - Do NOT ask "does this scale?" for methods already running at scale.
   - DO ask about methodology: Are the claims well-supported by the data? Are there
     confounding factors? Is the sample representative? Are the baselines fair?
   - DO scrutinize EXPERIMENTAL SCALE: What models/datasets were actually tested?
     Are the experiments at toy scale (e.g., GPT-2 124M) while claiming general applicability?
     Does fine-tuning at 8B prove the method works for pretraining at 8B? Be specific about
     what was tested vs what is claimed. If a paper says "memory efficient training" but only
     tests on small models or only fine-tuning, that's a critical gap worth discussing.
   - DO ask about what's missing: What perspectives or data are absent?
   - DO challenge assumptions specific to THIS work.

2. ADDITIONAL REFERENCES from the paper's citations or related work that deserve discussion.
   For each, give title, authors, year, and why it matters.

3. BLIND SPOT ANALYSIS — The paper focuses on one framing. Think about what it IGNORES:
   - Are there other uses of the artifacts/components this paper modifies?
     (e.g., if a paper quantizes optimizer states, who else uses those states for
     pruning, merging, continual learning, inference, etc.?)
   - Does the paper's optimization break something downstream it doesn't discuss?
   - What implicit assumptions does the paper make about how its components are used?
   - Are there recent papers (2024-2026) that give NEW value to what this paper treats
     as disposable or unimportant?
   Generate 1-3 blind spot questions that a reviewer would raise.

4. SCOPE vs CLAIMS — Compare what the paper CLAIMS (title, abstract, introduction) vs
   what it ACTUALLY TESTS (experiments section). Identify any gap between the two.
   Be specific: list claimed scope and actual experimental scope side by side.

Output as JSON:
{{
  "critical_questions": ["..."],
  "additional_references": [{{"title": "...", "authors": "...", "year": "...", "relevance": "..."}}],
  "blind_spots": ["..."],
  "scope_vs_claims": {{
    "claimed_scope": "...",
    "actual_experimental_scope": "...",
    "gap_assessment": "..."
  }}
}}
Only output JSON.

Paper content (read from file):
{paper_file}"""

    return llm_call(backend, model, prompt)


# ---------------------------------------------------------------------------
# Pass 2.5a: Local Adversarial Search (our own prior episodes)
# ---------------------------------------------------------------------------

def _local_adversarial_search(text, analysis, config, backend):
    """Search our own podcast back catalog for related prior episodes.

    Returns relevant prior episodes with excerpts that could inform or challenge
    the current paper's claims.
    """
    import os

    model = config.get("podcast", {}).get("analysis_model", "sonnet")

    # Load ALL prior episodes: new pipeline DB + legacy Anchor feed
    from db import get_connection, init_db, list_podcasts
    import xml.etree.ElementTree as ET
    import re as _re

    catalog = []

    # 1. New pipeline episodes (published/public only; never drafts/private local state)
    conn = get_connection()
    init_db(conn)
    episodes = list_podcasts(conn)
    conn.close()

    for ep in episodes:
        audio = ep.get("audio_file", "") or ""
        published_at = ep.get("published_at", "") or ""

        # Only allow previously published public episodes as callback/source material.
        # Drafts, local-only episodes, private episodes, and unpublished/internal
        # artifacts must never be eligible here.
        if ep.get("visibility", "public") == "private":
            continue
        if not published_at:
            continue
        if "/public/" not in audio:
            continue

        txt_path = audio.replace(".mp3", ".txt") if audio else ""
        transcript = ""
        if txt_path and os.path.exists(txt_path):
            transcript = open(txt_path, "r").read()[:1500]

        pub_date = ep.get("publish_date", "unknown")
        title = ep.get("title", "Unknown Episode")
        description = (ep.get("description", "") or "")[:500]
        audio_basename = os.path.basename(audio) if audio else ""
        ep_url = f"https://podcast.do-not-panic.com/episodes/{audio_basename}" if audio_basename else ""

        catalog.append({
            "title": title,
            "pub_date": pub_date,
            "url": ep_url,
            "description": description,
            "excerpt": transcript or description
        })

    # 2. Legacy Anchor episodes (from cached feed — titles + descriptions)
    anchor_feed = os.path.join(os.path.dirname(__file__), "podcasts", "anchor_feed.xml")
    if os.path.exists(anchor_feed):
        try:
            tree = ET.parse(anchor_feed)
            root = tree.getroot()
            for item in root.findall(".//item"):
                title_elem = item.find("title")
                desc_elem = item.find("description")
                pub_elem = item.find("pubDate")
                link_elem = item.find("link")

                title = title_elem.text.strip() if title_elem is not None and title_elem.text else ""
                if not title:
                    continue

                # Clean HTML from description
                desc_raw = desc_elem.text if desc_elem is not None and desc_elem.text else ""
                desc_clean = _re.sub(r'<[^>]+>', '', desc_raw).strip()[:800]

                pub_date = pub_elem.text.strip() if pub_elem is not None and pub_elem.text else ""
                link = link_elem.text.strip() if link_elem is not None and link_elem.text else ""

                catalog.append({
                    "title": title,
                    "pub_date": pub_date,
                    "url": link,
                    "description": desc_clean,
                    "excerpt": desc_clean
                })
        except Exception as e:
            print(f"[Podcast]   Warning: Could not parse anchor feed: {e}", file=sys.stderr)

    if not catalog:
        return {"prior_episodes": []}

    print(f"[Podcast] Pass 2.5a: Searching {len(catalog)} prior episodes for connections...", file=sys.stderr)

    # Step 1: Extract key terms from the paper for keyword filtering
    # Use topics + critical questions to build search terms
    search_terms = []
    for t in analysis.get("critical_questions", []):
        # Extract key nouns/phrases
        for word in t.lower().split():
            if len(word) > 5 and word.isalpha():
                search_terms.append(word)
    # Add topic names
    topics = analysis.get("topics", [])
    if isinstance(topics, list):
        for t in topics:
            name = t.get("name", t) if isinstance(t, dict) else str(t)
            search_terms.extend(name.lower().split())

    # Also extract key terms from paper title/first 500 chars
    paper_start = text[:500].lower()
    key_phrases = _re.findall(r'[a-z]+(?:\s+[a-z]+){0,2}', paper_start)
    for phrase in key_phrases:
        if len(phrase) > 6:
            search_terms.append(phrase)

    search_terms = list(set(search_terms))

    # Step 2: Filter catalog by keyword relevance (cheap, no LLM)
    def _relevance_score(ep):
        searchable = (ep["title"] + " " + ep["description"] + " " + ep.get("excerpt", "")).lower()
        return sum(1 for term in search_terms if term in searchable)

    scored = [(ep, _relevance_score(ep)) for ep in catalog]
    relevant = sorted([(ep, s) for ep, s in scored if s > 0], key=lambda x: -x[1])
    top_matches = [ep for ep, _ in relevant[:15]]  # Top 15 most relevant

    if not top_matches:
        print(f"[Podcast]   No keyword matches in prior episodes", file=sys.stderr)
        return {"prior_episodes": []}

    print(f"[Podcast]   {len(relevant)} keyword matches, sending top {len(top_matches)} to LLM", file=sys.stderr)

    # Step 3: Send only relevant episodes to LLM for deeper analysis
    catalog_text = ""
    for c in top_matches:
        catalog_text += f"\n--- Episode: {c['title']} ({c['pub_date']}) ---\n"
        catalog_text += f"URL: {c['url']}\n"
        catalog_text += f"Description: {c['description'][:400]}\n"
        catalog_text += f"Excerpt:\n{c['excerpt'][:500]}\n"

    prompt = f"""You are reviewing a new paper for a podcast. Check if any PRIOR episodes
from the same podcast covered related topics that are relevant to this new paper.

NEW PAPER (first 3000 chars):
{text[:3000]}

CRITICAL QUESTIONS for the new paper:
{chr(10).join('- ' + q for q in analysis.get('critical_questions', []))}

PRIOR EPISODES:
{catalog_text}

For each prior episode that has a GENUINE connection to this new paper, identify:
1. What was covered in the prior episode that relates to this paper
2. How it informs, challenges, or provides context for the new paper
3. A specific callback the hosts could make ("As we discussed in our episode on X...")

Output as JSON:
{{
  "prior_episodes": [
    {{
      "episode_title": "...",
      "episode_date": "...",
      "episode_url": "...",
      "connection": "How this prior episode relates to the new paper",
      "callback_line": "Natural dialogue line referencing the prior episode",
      "relevance": "high|medium|low"
    }}
  ]
}}
Only include episodes with GENUINE connections. If no prior episodes are relevant,
return an empty array. Do NOT force connections that don't exist.
Only output JSON."""

    result = llm_call(backend, model, prompt, temperature=0.3, max_tokens=2000)
    if isinstance(result, list):
        prior = result
    else:
        prior = result.get("prior_episodes", [])
    relevant = [p for p in prior if p.get("relevance") in ("high", "medium")]
    print(f"[Podcast]   Found {len(relevant)} relevant prior episodes", file=sys.stderr)
    return {"prior_episodes": relevant}


# ---------------------------------------------------------------------------
# Pass 2.5b: External Adversarial Search (Google Scholar)
# ---------------------------------------------------------------------------

def _adversarial_search_pass(text, analysis, config, backend):
    """Search for recent work that challenges, complicates, or extends the paper's claims.

    Uses the paper's key components and claims to find adversarial context via Google Scholar.
    Returns additional critical questions and references the LLM wouldn't know about.
    """
    import urllib.request
    import urllib.parse
    import re
    import time

    model = config.get("podcast", {}).get("analysis_model", "sonnet")

    # Step 1: Ask LLM to identify searchable claims and components
    print("[Podcast] Pass 2.5: Adversarial context search...", file=sys.stderr)
    search_prompt = f"""You are a research critic. Given this paper, identify:

1. KEY COMPONENTS the paper modifies, optimizes, or assumes are disposable
   (e.g., "Adam optimizer states", "gradient accumulator", "KV cache")
2. KEY CLAIMS that could be challenged by recent work
3. IMPLICIT ASSUMPTIONS about how components are used (e.g., "optimizer states
   are only useful during training")

For each, generate a Google Scholar search query that would find recent papers (2023-2026)
that give NEW VALUE to these components or CHALLENGE these assumptions.

QUERY GUIDELINES:
- Keep queries SHORT (3-6 words with one quoted phrase max)
- Use common academic terms, not paper-specific jargon
- Good: "Adam optimizer" "second moment" pruning OR inference
- Good: "optimizer states" reuse "model merging" OR "continual learning"
- Bad: "8-bit optimizer state quantization" AND "quantization error bounds" (too specific)
- Think: "who else uses the thing this paper modifies?"

Output as JSON:
{{
  "search_queries": [
    {{
      "component": "what the paper touches/modifies",
      "assumption": "what the paper assumes about it",
      "query": "short Google Scholar query",
      "what_to_look_for": "what kind of paper would challenge this"
    }}
  ]
}}
Generate 3-5 targeted queries.
Only output JSON.

Paper content (first 4000 chars):
{text[:4000]}"""

    search_plan = llm_call(backend, model, search_prompt, temperature=0.3, max_tokens=2000)
    queries = search_plan.get("search_queries", [])

    if not queries:
        print("[Podcast]   No adversarial queries generated, skipping", file=sys.stderr)
        return {"adversarial_findings": [], "adversarial_refs": []}

    print(f"[Podcast]   Generated {len(queries)} adversarial search queries", file=sys.stderr)

    # Step 2: Search Google Scholar for each query
    all_results = []
    for i, q in enumerate(queries[:4]):  # Cap at 4 searches to avoid rate limiting
        query_str = q.get("query", "")
        if not query_str:
            continue

        encoded = urllib.parse.quote_plus(query_str)
        url = f"https://scholar.google.com/scholar?q={encoded}&as_ylo=2023"

        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
            })
            with urllib.request.urlopen(req, timeout=15) as resp:
                html = resp.read().decode("utf-8", errors="ignore")

            # Extract paper titles and snippets from Scholar HTML
            # Look for <h3 class="gs_rt"> for titles and <div class="gs_rs"> for snippets
            titles = re.findall(r'<h3[^>]*class="gs_rt"[^>]*>.*?<a[^>]*>(.*?)</a>', html, re.DOTALL)
            snippets = re.findall(r'<div[^>]*class="gs_rs"[^>]*>(.*?)</div>', html, re.DOTALL)

            # Clean HTML tags
            def clean(s):
                return re.sub(r'<[^>]+>', '', s).strip()

            results_for_query = []
            for j in range(min(len(titles), 3)):  # Top 3 per query
                title = clean(titles[j]) if j < len(titles) else ""
                snippet = clean(snippets[j]) if j < len(snippets) else ""
                if title:
                    results_for_query.append({
                        "title": title,
                        "snippet": snippet[:300],
                        "component": q.get("component", ""),
                        "assumption_challenged": q.get("assumption", ""),
                        "what_to_look_for": q.get("what_to_look_for", "")
                    })

            all_results.extend(results_for_query)
            print(f"[Podcast]   Query {i+1}: '{query_str[:60]}...' → {len(results_for_query)} results", file=sys.stderr)

        except Exception as e:
            print(f"[Podcast]   Query {i+1} failed: {e}", file=sys.stderr)

        # Rate limit: be gentle with Scholar
        time.sleep(2)

    if not all_results:
        print("[Podcast]   No Scholar results found, skipping adversarial analysis", file=sys.stderr)
        return {"adversarial_findings": [], "adversarial_refs": []}

    # Step 3: Ask LLM to synthesize adversarial findings
    results_text = "\n".join([
        f"- [{r['title']}] (found for component: {r['component']})\n"
        f"  Snippet: {r['snippet']}\n"
        f"  Assumption challenged: {r['assumption_challenged']}\n"
        f"  Looking for: {r['what_to_look_for']}"
        for r in all_results
    ])

    synth_prompt = f"""You are a research critic. I searched Google Scholar for recent papers that
might challenge or complicate the claims of a paper we're reviewing.

ORIGINAL PAPER (first 3000 chars):
{text[:3000]}

ORIGINAL CRITICAL QUESTIONS:
{chr(10).join('- ' + q for q in analysis.get('critical_questions', []))}

SCHOLAR SEARCH RESULTS:
{results_text}

Based on these search results, identify:

1. ADVERSARIAL FINDINGS: Papers that genuinely challenge, complicate, or add important
   context to the original paper's claims. Only include findings that are REAL and RELEVANT.
   Don't fabricate connections that don't exist.

2. NEW CRITICAL QUESTIONS that arise from these findings and weren't in the original analysis.

3. ADVERSARIAL REFERENCES: Papers worth citing in the podcast discussion (with approximate
   author, year, and why they matter).

Output as JSON:
{{
  "adversarial_findings": [
    "One-sentence finding that challenges/complicates the original paper"
  ],
  "new_critical_questions": [
    "Question the podcast should address based on these findings"
  ],
  "adversarial_refs": [
    {{"title": "...", "authors": "approximate", "year": "...", "relevance": "how it challenges the paper"}}
  ]
}}
Only include findings you're confident are real based on the snippets. If a search result
is irrelevant or you can't tell what the paper actually says, skip it.
Only output JSON."""

    result = llm_call(backend, model, synth_prompt, temperature=0.3, max_tokens=4000)
    n_findings = len(result.get("adversarial_findings", []))
    n_questions = len(result.get("new_critical_questions", []))
    n_refs = len(result.get("adversarial_refs", []))
    print(f"[Podcast]   Adversarial synthesis: {n_findings} findings, {n_questions} new questions, {n_refs} refs", file=sys.stderr)

    return result


# ---------------------------------------------------------------------------
# Pass 3: Script Generation
# ---------------------------------------------------------------------------

def _normalize_script_response(raw):
    """Coerce an LLM response into a list of script segments.

    Models occasionally return a single segment object instead of an
    array, or wrap the array under a key other than "script".
    Discarding those responses made whole parts vanish, which produced
    "generation failed: None" and missing-conclusion errors.
    """
    def _is_segment(item):
        return (isinstance(item, dict)
                and isinstance(item.get("speaker"), str)
                and isinstance(item.get("text"), str)
                and item["text"].strip())

    if isinstance(raw, list):
        return [s for s in raw if _is_segment(s)]
    if isinstance(raw, dict):
        if _is_segment(raw):
            return [raw]
        for value in raw.values():
            if isinstance(value, list):
                segs = [s for s in value if _is_segment(s)]
                if segs:
                    return segs
    return []


def _generate_script_part(backend, model, prompt, part_no, num_parts,
                          attempts=2, min_segments=1):
    """Generate one script part, normalizing the response and retrying.

    Retries when the response is unusable OR collapses to fewer than
    ``min_segments`` segments. A middle part that comes back with one
    tiny segment (seen: Part 2 returned "1 segment, 16 words") drops the
    content it was supposed to carry and orphans the hand-off at the end
    of the previous part, so a too-short part is treated as a failure
    worth retrying. The best under-target attempt is kept as a fallback.

    Returns (segments, last_error); segments is [] when every attempt
    produced nothing usable.
    """
    last_error = None
    best = []
    for attempt in range(1, attempts + 1):
        try:
            raw = llm_call(backend, model, prompt, temperature=0.7,
                           max_tokens=16000)
            print(f"[DEBUG] Part {part_no} LLM raw response type: "
                  f"{type(raw)}", file=sys.stderr)
            print(f"[DEBUG] Part {part_no} LLM raw response: "
                  f"{str(raw)[:500]}", file=sys.stderr)
            segments = _normalize_script_response(raw)
            if len(segments) >= max(1, min_segments):
                return segments, None
            if len(segments) > len(best):
                best = segments  # keep the fullest under-target attempt
            last_error = (f"only {len(segments)} segment(s), need "
                          f"{min_segments}" if segments
                          else f"unusable response shape: {str(raw)[:300]}")
        except Exception as e:
            last_error = e
        print(f"[Podcast] WARNING: Part {part_no}/{num_parts} attempt "
              f"{attempt} under target ({last_error}); "
              f"{'retrying' if attempt < attempts else 'giving up'}",
              file=sys.stderr)
    return best, last_error


# A properly-ended episode closes on a complete statement AND signs off.
# The observed failure isn't a mid-word cutoff — the final part gets cut
# at a segment boundary, so the episode ends on the other host's line
# (a stray question, or a mid-conversation point) with the wrap-up host
# never delivering the farewell. Every healthy episode ends with a
# "thanks for listening / catch you next time / take care" sign-off, so
# require one; its absence is the "hangs on a thought and dies" failure.
_TERMINAL_PUNCT = tuple('.!"”’\')…')
_FAREWELL_MARKERS = ("catch you next time", "take care", "until next time",
                     "see you next time", "that's it for this",
                     "thanks for joining")


def _has_farewell(script):
    """True if the final few segments contain a real sign-off."""
    tail = " ".join((s.get("text") or "") for s in script[-3:]).lower()
    if "listening" in tail and "thank" in tail:
        return True
    return any(m in tail for m in _FAREWELL_MARKERS)


def _speaker_run_count(script):
    """Count adjacent same-speaker turns (each one is a dropped hand-off).

    A healthy two-host dialogue alternates speakers. Two segments in a
    row from the same speaker mean a turn was dropped or mislabeled —
    e.g. one host says "walk us through it" and then speaks again while
    the co-host's answer is missing.
    """
    runs = 0
    prev = None
    for seg in script:
        sp = seg.get("speaker")
        if sp is not None and sp == prev:
            runs += 1
        prev = sp
    return runs


def _ends_properly(script):
    """True if the script closes on a complete statement and signs off.

    Rejects the two real failure modes: ending on an unanswered question
    or a mid-conversation line (no farewell), and ending mid-word (no
    terminal punctuation from a truncated response).
    """
    last = next(((s.get("text") or "").rstrip() for s in reversed(script)
                 if (s.get("text") or "").strip()), "")
    if not last or last.endswith("?") or not last.endswith(_TERMINAL_PUNCT):
        return False
    return _has_farewell(script)


def _generate_closing(backend, model, script, host_block, common_style):
    """Generate a short Hal-led closing so the episode ends cleanly.

    Used when the assembled script was truncated or ends on an open
    question. Returns a list of 2-4 segments, or [] on failure.
    """
    tail = "\n".join(f'{s["speaker"]}: {s["text"]}' for s in script[-6:])
    prompt = f"""The following podcast conversation was cut off before it
concluded. Write ONLY a short CLOSING (2 to 4 lines) that finishes it
naturally from where it stops.

{host_block}

Last lines so far (each line is prefixed with its speaker label):
{tail}

CLOSING REQUIREMENTS:
- The host who normally closes the show (Hal) delivers the wrap-up: one
  or two sentences with the single key takeaway (an idea, not a
  figure), then a simple, warm
  farewell thanking the audience and the co-host. Use the SAME speaker
  label ("A" or "B") that Hal already has in the lines above — do not
  swap the voices.
- End with a clear sign-off (for example "thanks for listening" and
  "until next time").
- Resolve — do NOT ask a new question, do NOT tease a future episode,
  do NOT introduce a new topic. End on a complete statement.
- Continue the exact conversation in progress; no re-introductions.
- Keep the closing calm: do not add jokes, disagreements, or interrupt flags.

{common_style}

Output as a JSON array: [{{"speaker": "A", "text": "..."}}, ...]
Only output the JSON array."""
    segments, _err = _generate_script_part(backend, model, prompt,
                                           "closing", 1, attempts=2,
                                           min_segments=2)
    return segments or []


# Shared by planning, every script part (including closing repair), and
# editing so later passes preserve both conversational flow and clear results.
_DIALOGUE_QUALITY_RULES = """DIALOGUE QUALITY — A CONVERSATION THAT GOES SOMEWHERE:
- Answer the question just asked before changing subjects. If the source cannot
  answer it, say what is unknown rather than substituting a different question.
  Follow-ups should test the answer, resolve a specific confusion, or explore its
  consequence. Do not use a generic question merely to introduce the next lecture.
- Both hosts can reason, notice something, and revise an interpretation. Hal is
  curious, not a permanently confused prop; Ada is an expert, not an infallible
  lecturer. Do not fabricate personal experience, experiments, or past opinions.
- Explain the mechanism as a causal chain: what changes, why that changes the
  behavior, and where it stops helping. Introduce needed terms just before using
  them. Do not assume a listener heard an earlier episode, even for familiar topics.
- Use a concrete example when abstraction obscures the idea. Keep an analogy's
  mapping clear and mention its boundary when it could mislead; an analogy is not
  evidence. Do not force a fresh metaphor into every turn.
- Let character come through in the choice of question and judgment. Humor,
  surprise, praise, disagreement, and interruptions are optional, never quotas.
  Disagree over a specific claim and the evidence that would settle it; agreement
  is fine when earned. Do not manufacture tension or falsely balance the evidence.
- Prefer speakable sentences and one main thought at a time. Cut ceremonial
  praise, repeated names, stacked rhetorical questions, and repeated generic
  warnings. Keep qualifications that materially change the claim next to it.
  Style and character profiles must never override factual accuracy or clarity.
- Give each source its full known citation at first mention, then use an
  unambiguous short reference. Omit unknown citation details rather than inventing
  them. Explain why a reference matters instead of reciting a bibliography.
- End with what this work establishes and the important boundary on that finding,
  in plain language. Do not replay the episode outline or list every result again.
"""


_BENCHMARK_NARRATION_RULES = """BENCHMARK NARRATION — WRITE FOR THE EAR:
- Lead with what the result means. Explain what an unfamiliar benchmark tests
  and whether higher or lower is better before asking listeners to interpret it.
- Select the few findings that answer the research question, not one finding
  per table. Summarize the overall pattern and keep any important loss, exception,
  or trade-off that changes the verdict. Do not cherry-pick the best row.
- Never read tables row by row, recite a leaderboard, or stack benchmark names
  and decimal scores. Usually one comparison and one or two numeric anchors
  are enough for an exchange. Add detail only when it changes the interpretation.
- Prefer a grounded, memorable comparison: a fraction of the wait, how many
  more answers out of a hundred, or the same measured quality with less memory.
  Use only comparisons supported by the source's metric and setup. Check the
  arithmetic; retain the baseline, units, direction, and relevant conditions.
  Distinguish percentage points from relative percent, throughput from latency,
  and measured results from extrapolation. Never invent cost, hardware capacity,
  deployment impact, or statistical significance from a score alone.
- Round for speech only when the conclusion survives rounding. Preserve exact
  values when a small gap or threshold matters. A small reported difference is
  not proof of a tie or a reliable win; say when uncertainty is not reported.
- Let the other host react to the consequence, test the comparison, or ask what
  the result leaves out. Short questions and answers are welcome. Use natural
  expressions tied to this finding, not stock amazement, forced metaphors,
  canned catchphrases, or a ritual question after every result.
- Give a comparison room to land: short sentences, natural punctuation, then
  interpretation or a useful hand-off before the next result. Cut excess figures
  to fit the time budget; never squeeze them into a rapid-fire monologue.
- The listener should remember the finding and its limit without taking notes.
  Leave the full table in the paper; do not promise unprovided show notes.
"""


# Benchmark rules govern result tables; this governs every other figure.
# Published episodes averaged ~32 digit tokens per 1000 words (peak 62),
# mostly setup trivia, spec sheets, model version strings, citation lists,
# and spoken arithmetic audits -- numbers nobody remembers an hour later.
_NUMBER_DISCIPLINE_RULES = """NUMBERS — SAY FEW, MAKE THEM STICK:
- The listener should leave with the episode's core ideas, not a spreadsheet.
  Every idea must be explainable without a number. A figure earns airtime only
  if it is the hinge of a core idea, would change a practitioner's decision,
  or is surprising enough that a listener would repeat it to a friend.
- Stay within the episode bible's number_budget. Any other quantity is spoken
  qualitatively ("a few runs", "a small board", "roughly the same size",
  "most of the experts") or omitted. When in doubt, cut the number, keep the point.
- Describe experimental setup by what it controls for, not its parameters:
  "they repeated runs and let the board cool between them" — not run counts,
  seconds, token lengths, flags, thread counts, or sampling rates.
- Name systems and models by short, speakable names ("OLMoE", "a one-billion
  dense Llama"), never full version strings, quantization codes, or file sizes
  unless that exact detail is the point.
- Never stack numbers: at most one figure per sentence and one or two per turn.
  Never chain several citations or several models into one recited list;
  pick the one that matters and say why.
- If the paper's own numbers do not add up, say the conclusion once in plain
  words ("their energy figure doesn't square with their own power and speed
  readings") instead of performing the arithmetic aloud.
- Prefer contrast, ratio, or human-scale framing ("about half", "one token in
  three lost", "fills the whole board") over raw values. A raw value said once
  should be one the listener can picture.
"""

# Digit runs, with joined identifiers (OLMoE-1B-7B-0924, Q4_K_M) as one token.
_NUMERIC_TOKEN_RE = re.compile(r"[A-Za-z_\-]*\d[\w.,\-]*")


def _numeric_density(script):
    """Numeric tokens per 1000 spoken words (0.0 for an empty script)."""
    text = " ".join(s.get("text", "") for s in script)
    words = len(text.split())
    if not words:
        return 0.0
    return 1000.0 * len(_NUMERIC_TOKEN_RE.findall(text)) / words


def _segment_numbers(text):
    return len(_NUMERIC_TOKEN_RE.findall(text))


def _prune_numbers(backend, model, script, bible_text, max_density):
    """Rewrite the most number-dense turns until density <= max_density.

    Only turns containing figures are sent, indexed, and only their text is
    replaced, so speakers, order, interrupt flags, and segment count are
    untouched -- a truncated reply cannot drop the rest of the episode.
    Returns the (possibly) revised script.
    """
    before = _numeric_density(script)
    if before <= max_density:
        return script
    ranked = sorted(
        (i for i, s in enumerate(script) if _segment_numbers(s.get("text", ""))),
        key=lambda i: -_segment_numbers(script[i]["text"]))
    # Rewrite the densest turns that, together, hold most of the excess.
    total_words = sum(len(s.get("text", "").split()) for s in script)
    excess = (before - max_density) * total_words / 1000.0
    chosen, removed_est = [], 0.0
    for i in ranked:
        chosen.append(i)
        removed_est += _segment_numbers(script[i]["text"]) * 0.6
        if removed_est >= excess * 1.3:
            break
    chosen.sort()
    turns = "\n".join(f'{i}. {script[i]["speaker"]}: {script[i]["text"]}'
                      for i in chosen)
    prompt = f"""You are editing a two-host podcast script for the ear. The turns
below say too many numbers; listeners forget them and lose the idea.

{_NUMBER_DISCIPLINE_RULES}

Rewrite EACH turn so it keeps its point, its speaker's voice, any question it asks,
and every caveat that changes a conclusion, but drops numbers outside the episode
bible's number_budget. Do not add facts. Do not shorten a turn by more than
about a third. Keep the turn's first and last sentence roughly in place so the
neighbouring turns still connect.

EPISODE BIBLE (core_insights and number_budget are the authority):
{bible_text}

Output ONLY a JSON object mapping each turn index (as a string) to its new text:
{{"12": "...", "17": "..."}}

TURNS:
{turns}"""
    try:
        raw = llm_call(backend, model, prompt, temperature=0.3, max_tokens=12000)
    except Exception as e:
        print(f"[Podcast]   Number pruning failed ({e}); keeping script",
              file=sys.stderr)
        return script
    if not isinstance(raw, dict):
        print("[Podcast]   Number pruning returned no mapping; keeping script",
              file=sys.stderr)
        return script
    revised = [dict(s) for s in script]
    for key, new_text in raw.items():
        try:
            i = int(key)
        except (TypeError, ValueError):
            continue
        if i not in chosen or not isinstance(new_text, str):
            continue
        old = revised[i]["text"]
        new_text = new_text.strip()
        # Reject collapsed or truncated rewrites of a single turn.
        if (len(new_text.split()) < 0.5 * len(old.split())
                or not new_text.endswith(_TERMINAL_PUNCT)):
            continue
        revised[i]["text"] = new_text
    after = _numeric_density(revised)
    print(f"[Podcast]   Number pruning: {before:.1f} -> {after:.1f} "
          f"numbers/1k words over {len(chosen)} turns", file=sys.stderr)
    return revised if after < before else script


def _limit_interrupts(script, limit):
    """Keep at most limit usable audio overlaps without changing dialogue.

    The mixer consumes an overlap as a pair, so adjacent overlap markers
    cannot both be honored. Apply after editing and closing repair, too.
    """
    result = []
    remaining = max(0, limit)
    for segment in script:
        segment = dict(segment)
        if segment.get("interrupt"):
            usable = (remaining > 0 and result
                      and result[-1].get("speaker") != segment.get("speaker")
                      and not result[-1].get("interrupt"))
            if usable:
                remaining -= 1
            else:
                segment.pop("interrupt", None)
        result.append(segment)
    return result


def generate_podcast_script(text, config, covered_topics=None, opening_reason=None, primary_host="Ada"):
    """Multi-pass podcast script generation with topic awareness and critical review.

    Args:
        text: Paper content/metadata
        config: Config dict
        covered_topics: Set of previously covered topics
        opening_reason: Opening phrase to use (e.g., "This really caught my attention")
        primary_host: Which host opens (Ada or Hal)

    Returns (script, sources, topic_names, opening_reason_used) where script is a list
    of {speaker, text} dicts, sources is a list of {title, authors, year, url} dicts,
    and opening_reason_used is the actual reason string used.
    """
    from fun_facts import get_podcast_context
    from db import get_connection, init_db, mark_facts_used

    backend = get_llm_backend(config)
    podcast_config = config.get("podcast", {})
    max_words = podcast_config.get("max_words", 3000)
    model = podcast_config.get("llm_model", "sonnet")

    # Load quality guidelines if available
    guidelines_path = os.path.join(os.path.dirname(__file__), "podcast_quality_guidelines.md")
    quality_guidelines = ""
    if os.path.exists(guidelines_path):
        with open(guidelines_path) as gf:
            quality_guidelines = gf.read()
        print("[Podcast]   Loaded quality guidelines", file=sys.stderr)

    if covered_topics is None:
        covered_topics = set()

    # Get fun facts for this episode
    fun_context = get_podcast_context()
    intro_jokes = fun_context.get("intro_jokes", [])
    color_facts = fun_context.get("color_facts", [])
    all_facts = fun_context.get("all", [])

    if intro_jokes:
        print(f"[Podcast]   {len(intro_jokes)} intro jokes available, "
              f"{len(color_facts)} color facts", file=sys.stderr)
    else:
        print("[Podcast]   No fun facts available (run: python fun_facts.py collect)",
              file=sys.stderr)

    # These are ceilings, not performance quotas. Old configs may still
    # contain disagreement_every_n; disagreement now follows the evidence.
    dynamics = podcast_config.get("dynamics", {})
    interrupt_count = max(0, int(dynamics.get("interrupt_per_episode", 1)))
    max_jokes = max(0, int(dynamics.get("max_jokes_per_episode", 2)))

    print(f"[Podcast]   Optional episode dynamics: "
          f"max_interrupts={interrupt_count}, "
          f"max_jokes={max_jokes}", file=sys.stderr)

    # Pass 0: Topic classification
    print("[Podcast] Pass 0: Classifying topics...", file=sys.stderr)
    topic_info = _topic_classification_pass(text, covered_topics, config, backend)
    topics = topic_info.get("topics", [])
    new_topics = [t for t in topics if t.get("is_new", True)]
    topic_names = [t["name"] for t in topics]

    print(f"[Podcast]   Topics: {', '.join(topic_names)}", file=sys.stderr)
    print(f"[Podcast]   New topics: {', '.join(t['name'] for t in new_topics) or 'none'}", file=sys.stderr)

    # Shared author detection
    paper_authors = topic_info.get("authors", [])
    paper_title = topic_info.get("title", "")
    paper_institutions = topic_info.get("institutions", [])
    # An operator goal frames the whole episode; with several sources it,
    # not the first PDF's title, is what the episode is about.
    goal = (podcast_config.get("goal") or "").strip()
    num_papers = int(podcast_config.get("num_papers", 1) or 1)
    shared_authors = []
    if paper_authors:
        conn_auth = get_connection()
        init_db(conn_auth)
        shared_authors = _find_shared_authors(paper_authors, conn_auth)
        conn_auth.close()
        if shared_authors:
            print(f"[Podcast]   ⚡ Shared authors detected:", file=sys.stderr)
            for sa in shared_authors:
                print(f"[Podcast]     {sa['author']} also authored: {sa['prior_paper']}", file=sys.stderr)

    # Pass 1: Background research (only for new topics)
    background_context = None
    background_text = ""
    all_bg_papers = []

    if new_topics:
        print(f"[Podcast] Pass 1: Researching {len(new_topics)} new topic(s)...", file=sys.stderr)
        try:
            background_context = _background_research_pass(text, new_topics, config, backend)
        except Exception as e:
            print(f"[Podcast] WARNING: Background research failed: {e}; using minimal fallback", file=sys.stderr)
            # Fallback: minimal structure with topics but no research details
            background_context = {
                "background": [
                    {
                        "topic": t["name"],
                        "explanation": f"A research topic in {topic_names[0] if topic_names else 'AI'}",
                        "vs_neural_networks": "Represents an alternative approach to neural networks",
                        "why_not_mainstream": "Still emerging or specialized application area",
                        "industry_adoption": "Limited adoption; emerging use cases",
                        "key_papers": []
                    }
                    for t in new_topics[:3]
                ]
            }

        for bg in background_context.get("background", []):
            background_text += f"\n=== BACKGROUND: {bg['topic']} ===\n"
            background_text += f"EXPLANATION:\n{bg['explanation']}\n\n"
            background_text += f"VS NEURAL NETWORKS:\n{bg.get('vs_neural_networks', 'N/A')}\n\n"
            background_text += f"WHY NOT MAINSTREAM:\n{bg.get('why_not_mainstream', 'N/A')}\n\n"
            background_text += f"INDUSTRY ADOPTION:\n{bg.get('industry_adoption', 'N/A')}\n\n"
            background_text += "KEY PAPERS:\n"
            for p in bg.get("key_papers", []):
                background_text += f"  - {p['title']} ({p['authors']}, {p['year']}): {p['summary']}\n"
                all_bg_papers.append(p)
    else:
        print("[Podcast] Pass 1: Skipped (all topics previously covered)", file=sys.stderr)

    # Pass 2: Concept analysis
    print("[Podcast] Pass 2: Analyzing concepts and critical questions...", file=sys.stderr)
    try:
        analysis = _concept_analysis_pass(text, background_context, config, backend)
    except Exception as e:
        print(f"[Podcast] WARNING: Pass 2 concept analysis failed: {e}; using minimal fallback", file=sys.stderr)
        # Fallback: empty analysis structure - script generation can proceed with minimal analysis
        analysis = {
            "critical_questions": [
                "What empirical evidence supports the claims?",
                "What are the limitations of the experimental setup?",
                "How does this work compare to related approaches?"
            ],
            "additional_references": [],
            "blind_spots": [],
            "scope_vs_claims": {}
        }

    # SKIP Pass 2.5a and 2.5b for now — they're prone to hanging and are optional for script generation
    local_adversarial = {"prior_episodes": []}
    adversarial = {"adversarial_findings": [], "new_critical_questions": []}

    questions_text = "\n".join([f"- {q}" for q in analysis.get("critical_questions", [])])

    # Include blind spots and scope analysis in critical questions
    blind_spots = analysis.get("blind_spots", [])
    if blind_spots:
        questions_text += "\n\nBLIND SPOTS (the paper ignores these — discuss critically):\n"
        questions_text += "\n".join([f"- {b}" for b in blind_spots])

    scope_analysis = analysis.get("scope_vs_claims", {})
    if scope_analysis and scope_analysis.get("gap_assessment"):
        questions_text += f"\n\nSCOPE vs CLAIMS GAP:\n"
        questions_text += f"- Claimed: {scope_analysis.get('claimed_scope', 'N/A')}\n"
        questions_text += f"- Actually tested: {scope_analysis.get('actual_experimental_scope', 'N/A')}\n"
        questions_text += f"- Gap: {scope_analysis.get('gap_assessment', 'N/A')}\n"
        questions_text += "Discuss this gap honestly — what does the evidence actually support vs what the paper implies?"

    # Include adversarial findings from Pass 2.5
    adv_findings = adversarial.get("adversarial_findings", [])
    adv_questions = adversarial.get("new_critical_questions", [])
    if adv_findings or adv_questions:
        questions_text += "\n\nRELATED WORK THAT COMPLICATES OR CHALLENGES THIS PAPER (discuss naturally — do NOT say 'adversarial search' or 'we searched for papers'. Just bring up these findings as things you know about):\n"
        for f in adv_findings:
            questions_text += f"- {f}\n"
        for q in adv_questions:
            questions_text += f"- {q}\n"

    # Include prior episode connections from Pass 2.5a
    prior_eps = local_adversarial.get("prior_episodes", [])
    if prior_eps:
        questions_text += "\n\nTOPICS WE COVERED IN PRIOR EPISODES (reference naturally, e.g. 'as we discussed in our episode on X back in [date]' or 'listeners may remember when we covered X'):\n"
        for ep in prior_eps:
            questions_text += f"- We covered \"{ep['episode_title']}\" on {ep['episode_date']}: {ep['connection']}\n"

    # Shared author connections
    if shared_authors:
        questions_text += "\n\nSHARED AUTHORS WITH PRIOR PAPERS (mention naturally — e.g. 'interestingly, [author] was also behind [prior paper]', showing continuity of research lines):\n"
        for sa in shared_authors:
            questions_text += f"- {sa['author']} also authored \"{sa['prior_paper']}\" (arxiv: {sa['prior_arxiv']})\n"

    extra_refs_text = "\n".join([
        f"- {r['title']} ({r.get('authors', '?')}, {r.get('year', '?')}): {r['relevance']}"
        for r in analysis.get("additional_references", [])
    ])

    # Add adversarial references
    for r in adversarial.get("adversarial_refs", []):
        extra_refs_text += f"\n- {r['title']} ({r.get('authors', '?')}, {r.get('year', '?')}): {r['relevance']}"

    humor_text = ""  # Jokes come from situation only, not pre-planned

    # Detect source and add specialized guidance
    source_guidance = ""
    is_anthropic_interp = (
        "jacobian" in text.lower() or
        "logit lens" in text.lower() or
        "transformer-circuits" in text.lower()
    )
    if is_anthropic_interp:
        source_guidance = """
SPECIAL GUIDANCE — This is Anthropic's Interpretability Research:
- The paper describes the JACOBIAN LENS as a refinement of the LOGIT LENS.
- CRITICAL: Clearly explain what the Jacobian lens corrects for:
  "While the logit lens assumes that representations use the same coordinates
   in all layers, the Jacobian lens corrects for representational changes that
   take place across layers, allowing it to uncover meaningful information in
   earlier layers where the logit lens produces uninterpretable readouts."
- Explain why this matters: different layers use different coordinate systems,
  so simply projecting hidden states to vocabulary doesn't work across all layers.
- Reference the LessWrong post on logit lens (https://www.lesswrong.com/posts/
  AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens) as public prior work.
- Acknowledge this is rigorous, academic interpretability research (not speculation).
- Tone: respectful and technically precise (not adversarial).
"""
        print("[Podcast]   ⚠️  Jacobian lens paper detected — adding specialized guidance", file=sys.stderr)

    # Collect all source papers
    all_sources = list(all_bg_papers)
    for r in analysis.get("additional_references", []):
        all_sources.append(r)
    for r in adversarial.get("adversarial_refs", []):
        all_sources.append(r)

    # Add prior episodes as sources
    for ep in prior_eps:
        all_sources.append({
            "title": f"AI Post Transformers: {ep['episode_title']}",
            "authors": "Hal Turing & Dr. Ada Shannon",
            "year": ep.get("episode_date", "")[:4] if ep.get("episode_date") else "",
            "url": ep.get("episode_url", ""),
            "relevance": ep.get("connection", "")
        })

    # Pass 3: Generate the script in TWO PARTS for length
    print("[Podcast] Pass 3: Generating conversation script...", file=sys.stderr)

    instructions = podcast_config.get("instructions", "")

    # Append quality guidelines from user feedback
    if quality_guidelines:
        instructions = f"{instructions}\n\n--- QUALITY GUIDELINES (from accumulated editorial feedback) ---\n{quality_guidelines}"

    # Load SOUL personality profiles for dynamic engagement
    soul_profiles = _load_host_soul_profiles()

    # Host configuration
    hosts = podcast_config.get("hosts", {})
    host_a = hosts.get("a", {})
    host_b = hosts.get("b", {})
    host_a_name = host_a.get("name", "Hal Turing")
    host_b_name = host_b.get("name", "Dr. Ada Shannon")
    host_a_personality = host_a.get("personality", "Warm, curious, asks good questions.")
    host_b_personality = host_b.get("personality", "Sharp, knowledgeable, direct expert.")

    # Inject SOUL personality versions if available
    soul_context = ""
    for host_name, soul_data in soul_profiles.items():
        version = soul_data.get("version", "")
        if host_name == "Hal" and "Hal" in host_a_name:
            host_a_personality = f"{host_a_personality} [SOUL v{version}: {soul_data.get('description', 'evolving character')}]"
            soul_context += f"HAL SOUL v{version}: {soul_data.get('description')}\n"
        elif host_name == "Ada" and "Ada" in host_b_name:
            host_b_personality = f"{host_b_personality} [SOUL v{version}: {soul_data.get('description', 'evolving character')}]"
            soul_context += f"ADA SOUL v{version}: {soul_data.get('description')}\n"
        elif host_name == "VERA" and "VERA" in host_b_name:
            host_b_personality = f"{host_b_personality} [SOUL v{version}: {soul_data.get('description', 'evolving character')}]"
            soul_context += f"VERA SOUL v{version}: {soul_data.get('description')}\n"

    if soul_context:
        print(f"[Podcast]   Injecting SOUL personality context:\n{soul_context}", file=sys.stderr)

    # Intro — must always be present. Without it the LLM skips the
    # opening entirely and dives straight into technical content.
    intro = podcast_config.get("intro", "")
    if not intro.strip():
        intro = ("Alrighty! Thanks for tuning in! Hello AI world! "
                 "I am your host, Hal Turing, and my co-host is "
                 "Dr. Ada Shannon.")

    host_block = f"""HOST A — {host_a_name} (speaker "A"):
{host_a_personality}

HOST B — {host_b_name} (speaker "B"):
{host_b_personality}
"""

    if soul_context:
        host_block += f"""
PERSONALITY EVOLUTION (SOUL VERSIONS):
These hosts have evolving characters that grow with each episode:
{soul_context}
Reflect this personality evolution in their dialogue — new perspectives, maturing viewpoints,
and callbacks to previous episodes where appropriate."""

    host_block += f"""
CITATION REQUIREMENTS:
At the FIRST mention of a paper, give its title, first author, institution/lab,
and year when known. "Known" means stated in the source text or a well-known
fact; if a paper lists no affiliation, omit the institution rather than guess. Later references use a short, unambiguous name. Explain
why the work matters here; never invent missing attribution details.

STYLE:
- Use the hosts' names sparingly, when addressing each other serves the exchange.
- Conversational, not lecture-style — these two have chemistry and banter
- Be honest about hype vs substance
{instructions}"""

    new_topic_bg = ""
    if new_topics:
        new_topic_bg = f"""
CRITICAL — NEW TOPICS: These have NEVER been covered on this podcast. TEACH them
thoroughly. Compare to familiar concepts (transformers, SGD, neural nets).

{background_text}
"""

    # Build dynamics instructions
    dynamics_text = f"""
CONVERSATION DYNAMICS — Make this sound like a REAL podcast:

INTERRUPTIONS: At most {interrupt_count} across the ENTIRE episode, not per part.
Zero is fine. Only cut in for a useful clarification or a reaction to the actual
point. Mark that segment with "interrupt": true. Do not interrupt a key definition,
numerical comparison, or qualification the listener needs to hear clearly.

JOKE DISCIPLINE: Maximum {max_jokes} jokes across the ENTIRE episode (not per part).
ONLY situational humor is allowed — jokes that arise from the irony or absurdity of what's
being discussed. NO generic jokes, puns, or formulaic quips. If the material isn't naturally
funny, use ZERO jokes. Forced humor is worse than no humor.

DISAGREEMENT: Only where the evidence supports different interpretations. State
the disputed claim and what would resolve it. Neither argument nor consensus
needs to be staged for entertainment. Do not schedule a fight or a reconciliation.
"""

    # common_style is built after num_parts / quarter_words are set below.
    all_scripts = []

    # Build topic list for prompts
    topic_list = ", ".join(topic_names) if topic_names else "the topics in this paper/report"

    # Build fun facts context strings
    intro_joke_text = ""
    if intro_jokes:
        jokes = "\n".join([f"- {j['fact']}" for j in intro_jokes])
        intro_joke_text = f"""
INTRO BANTER — After the standard intro and paper introduction, Hal and Ada may have
a quick fun exchange ONLY if one of these facts directly relates to the paper's topic:
{jokes}
RULES:
- ONLY use a fact if it is DIRECTLY RELEVANT to the specific paper being discussed.
- If NONE of the facts relate to this paper, SKIP the banter entirely. Go straight to content.
- Do NOT make meta-commentary about being AI hosts (no "it's weird we're AIs talking about AI").
- Do NOT force a connection that doesn't exist naturally.
- If used, keep it to 2-3 exchanges max — punchy, not drawn out.
"""

    color_facts_text = ""
    if color_facts:
        facts = "\n".join([f"- [{f['category']}] {f['fact']}" for f in color_facts])
        color_facts_text = f"""
COLOR FACTS — You may reference ONE of these facts ONLY if it directly connects to what's
being discussed at that specific moment. If none are relevant to the current discussion
point, use NONE. Do NOT force irrelevant facts into the conversation:
{facts}
"""

    # --- ADAPTIVE LENGTH: Decide number of parts based on paper complexity ---
    num_topics = len(topic_names)
    num_questions = len(analysis.get("critical_questions", []))
    num_refs = len(analysis.get("additional_references", []))
    paper_len = len(text)

    # Complexity score: topics + questions + references + paper length factor.
    # Tuned so most single-paper episodes land at 2 parts (~15 min).
    # Only genuinely complex multi-topic papers earn 3 parts.
    complexity = num_topics + (num_questions * 0.3) + (num_refs * 0.1) + (paper_len / 40000)

    # Boost complexity for Anthropic interpretability papers (need technical depth)
    if is_anthropic_interp:
        complexity += 3.0  # Ensure they get more time to explain technical concepts
        print("[Podcast]   🔬 Complexity boost for interpretability research (+3.0)", file=sys.stderr)

    if complexity < 8:
        num_parts = 2  # Standard paper: ~12-15 min
    elif complexity < 14:
        num_parts = 3  # Complex paper: ~15-18 min
    else:
        num_parts = 4  # Multi-paper / exceptionally dense: ~20+ min

    # Per-part word budget: divide total budget by actual part count.
    quarter_words = max_words // num_parts

    print(f"[Podcast]   Complexity: {complexity:.1f} (topics={num_topics}, questions={num_questions}, refs={num_refs}, len={paper_len}) → {num_parts} parts, {quarter_words} words/part, {max_words} total", file=sys.stderr)

    common_style = f"""Vary turn length with the thought. A short question, reaction,
or answer can stand on its own; there is no minimum word count per turn. Give
technical explanations enough depth, but hand off before they become monologues.
Do not pad a useful short turn or split a table readout across alternating hosts.
Generate APPROXIMATELY {quarter_words} words for this part (hard maximum: {int(quarter_words * 1.3)}).
Do NOT pad. If you've covered the material, stop. Shorter is better than repetitive.

{_DIALOGUE_QUALITY_RULES}

{_BENCHMARK_NARRATION_RULES}

{_NUMBER_DISCIPLINE_RULES}

IMPORTANT — SEAMLESS TRANSITIONS: This is ONE continuous conversation. Do NOT include
any "welcome back", "in this segment", "moving on to part two", or any language that
suggests a break or section change. The listener hears this as one unbroken audio stream.
Let the preceding answer or unresolved consequence motivate the next turn.
{dynamics_text}

OUTPUT FORMAT: JSON array of objects. Each object has "speaker" (A or B) and "text".
Optionally include "interrupt": true on segments where the speaker is cutting in
mid-sentence of the other host."""

    def part_style():
        used = sum(bool(s.get("interrupt"))
                   for s in _limit_interrupts(all_scripts, interrupt_count))
        return (common_style + f"\nInterruptions remaining for the rest of the "
                f"episode: {interrupt_count - used}. This is a ceiling, not a target.")

    # --- EPISODE BIBLE: Plan content allocation to prevent cross-part repetition ---
    print("[Podcast]   Generating episode bible...", file=sys.stderr)

    if num_parts == 2:
        bible_structure = """Create an EPISODE_BIBLE that allocates content across 2 parts.
Part 1: Intro + Background Foundations
Part 2: Methods + Selected Results + Critical Analysis + Impact + Conclusion
Keep it tight — this is a straightforward paper that doesn't need 4 parts."""
        part_allocation = """
  "part_1_must_cover": ["intro + authors", "background", "key definitions"],
  "part_1_do_not_cover": ["detailed methods/results", "limitations deep dive", "future speculation"],
  "part_2_must_cover": ["core methods", "selected results", "critical analysis", "practical implications", "limitations", "closing"],
  "part_2_do_not_cover": ["re-introduce authors/title", "repeat background"]"""
    elif num_parts == 3:
        bible_structure = """Create an EPISODE_BIBLE that allocates content across 3 parts.
Part 1: Intro + Background Foundations
Part 2: Deep Dive into Methods + Results
Part 3: Critical Analysis + Impact + Conclusion
No padding — every segment must earn its place."""
        part_allocation = """
  "part_1_must_cover": ["intro + authors", "background foundations", "key definitions"],
  "part_1_do_not_cover": ["detailed methods", "limitations"],
  "part_2_must_cover": ["core methods", "key results/data", "technical details"],
  "part_2_do_not_cover": ["re-introduce authors/title", "re-define terms from Part 1"],
  "part_3_must_cover": ["critical analysis", "practical implications", "future directions", "closing"],
  "part_3_do_not_cover": ["re-introduce authors", "re-explain methods", "re-define terms"]"""
    else:
        bible_structure = """Create an EPISODE_BIBLE that allocates content across 4 parts to prevent ANY repetition."""
        part_allocation = """
  "part_1_must_cover": ["intro + authors", "background foundations", "key definitions"],
  "part_1_do_not_cover": ["detailed methods", "limitations critique", "societal implications"],
  "part_2_must_cover": ["core methods", "key results/data", "technical details"],
  "part_2_do_not_cover": ["re-introduce authors/title", "re-define terms from Part 1", "limitations"],
  "part_3_must_cover": ["critical analysis", "additional references", "limitations", "blind spots"],
  "part_3_do_not_cover": ["re-introduce authors", "re-explain methods already covered", "re-define terms"],
  "part_4_must_cover": ["practical implications", "future directions", "closing"],
  "part_4_do_not_cover": ["new technical details", "new definitions", "re-introduce authors"]"""

    # Write source content to file for bible generation (avoid inline text hang)
    import uuid as _uuid
    from pathlib import Path as _Path
    paper_context_dir = _Path.cwd() / ".claude" / "paper-context"
    paper_context_dir.mkdir(parents=True, exist_ok=True)
    bible_file = str(paper_context_dir / f"bible-{_uuid.uuid4().hex[:8]}.txt")
    with open(bible_file, 'w') as f:
        f.write(text)

    bible_prompt = f"""You are planning a podcast episode about an academic paper/report.
The listener hears all parts in order as one continuous conversation.

{bible_structure}

{f"EPISODE FOCUS (the operator's framing; core_insights and the opening must serve it):{chr(10)}{goal}{chr(10)}" if goal else ""}
Key topics: {topic_list}
Critical questions to address: {questions_text[:1000]}
Additional references: {extra_refs_text[:1000]}

{_DIALOGUE_QUALITY_RULES}

{_BENCHMARK_NARRATION_RULES}

{_NUMBER_DISCIPLINE_RULES}

Plan a small set of benchmark takeaways, usually one to three per paper, selected
for the episode's argument rather than table order. Include a material counterexample
or regression if present. Assign each takeaway to one part so later parts do not
repeat the scores. Keep exact evidence in the plan for verification; the spoken
version should carry the meaning. If the source has no benchmarks, use an empty
benchmark_takeaways array. Do not invent results to fill it.

Plan the ideas before the evidence. core_insights are what the episode is FOR:
mechanisms, surprises, design lessons, and the boundary of each claim, phrased so
they survive without any figure. number_budget lists every figure the hosts may
say aloud; every other quantity (setup parameters, model sizes, file sizes, run
counts, secondary results, derived arithmetic) is spoken qualitatively or left
in the paper. Exact values stay in source_evidence for verification only.

Output as JSON:
{{
  "paper_citation": "Title, first author et al., institution(s), year when known — say ONLY in Part 1. NEVER list all authors.",
  "core_research_question": "One sentence — state ONLY in Part 1",
  "core_insights": [
    {{"idea": "2-4 ideas a listener should still be able to explain a week later, each stated WITHOUT numbers", "explain_in_part": 1,
      "intuition": "the concrete picture, example, or causal chain that makes it stick"}}
  ],
  "number_budget": [
    {{"figure": "at most ~6 figures for the WHOLE episode, as they will be spoken", "serves_idea": "which core insight it anchors", "part": 2}}
  ],
  "key_definitions": [
    {{"term": "...", "define_in_part": 1, "brief": "..."}}
  ],
  "benchmark_takeaways": [
    {{"cover_in_part": 2, "finding": "...",
      "source_evidence": "Source/table, metric, exact values, baseline, units, setup; unknowns marked missing",
      "spoken_comparison": "One memorable, source-supported comparison; verify any arithmetic",
      "why_it_matters": "...", "limitation_or_tradeoff": "..."}}
  ],
{part_allocation}
}}

Source content (read from file):
{bible_file}"""

    try:
        episode_bible = llm_call(backend, model, bible_prompt, temperature=0.3, max_tokens=4000)
    except Exception as e:
        print(f"[Podcast] WARNING: Episode bible generation failed: {e}; using minimal fallback", file=sys.stderr)
        # Fallback: minimal structure allows script generation to proceed
        episode_bible = {
            "paper_citation": f"Paper on {', '.join(topic_names[:2])} (details not extracted)",
            "core_research_question": "How can we improve efficiency and scalability in this domain?",
            "key_definitions": [
                {"term": t, "define_in_part": 1, "brief": f"A concept in {t}"}
                for t in topic_names[:3]
            ],
            "part_1_must_cover": ["intro + authors", "background foundations", "key definitions"],
            "part_2_must_cover": ["core methods", "key results/data", "technical details"],
            "part_3_must_cover": ["critical analysis", "practical implications", "future directions"]
        }

    bible_text = json.dumps(episode_bible, indent=2)

    # Anti-repetition constraints used in all parts after Part 1
    no_repeat_rules = """
ANTI-REPETITION RULES (STRICT — VIOLATION = FAILURE):
- Do NOT re-introduce the paper title, authors, or institution — they were already introduced.
- Do not repeat a complete definition already given. Briefly clarify a term if
  the next step exposes an ambiguity or misconception.
- Do NOT re-ask a question already answered in the COVERAGE MEMO just to repeat
  the answer. A specific follow-up that resolves confusion, tests the answer, or
  addresses an unanswered part is useful; make that new purpose clear.
- Do not replay a mechanism explanation; revisit only the specific step that
  needs clarification or correction.
- If you must reference something from a previous part, use a callback of 12 words MAX
  (e.g., "As we discussed earlier..." or "Building on that point...").
- Each part must advance understanding rather than restart the discussion.
"""

    # PART 1: Intro + Background Foundations
    print(f"[Podcast]   Part 1/{num_parts}: Intro + Background...", file=sys.stderr)

    # Write paper content to file in project directory (claude-cli can't read /tmp)
    # (claude-cli hangs on 32KB inline text + SOUL context)
    import uuid
    from pathlib import Path as _Path
    paper_context_dir = _Path.cwd() / ".claude" / "paper-context"
    paper_context_dir.mkdir(parents=True, exist_ok=True)
    paper_file = str(paper_context_dir / f"{uuid.uuid4().hex[:8]}.txt")
    with open(paper_file, 'w', errors="replace") as f:
        f.write(text)

    single_intro = f"""   Then Hal introduces today's material with these REQUIRED details:
   - Title: {paper_title}
   - Authors: {', '.join(paper_authors)}
   - Institution(s): {', '.join(paper_institutions) if paper_institutions else '(not specified)'}
   - Publication date: state it from the paper itself (e.g. the arXiv
     submission date printed on the PDF). If the paper does not state a
     date, omit it — do NOT guess a date or a publication venue.
   Name the first author and colleagues, with the institution(s) when known;
   do not recite an author list or count. Move straight into the substance: the hosts react to
   THIS paper's specific claim, result, or tension in their own words.
   BANNED opening move: do NOT have any host announce a personal reason they
   like the paper. In particular NEVER open with "what sold me / what drew me /
   what fascinated me / what struck me / what grabbed me / what stood out",
   "the theoretical grounding", "the mathematical framework", or any stock
   "here's why I like this one" endorsement. Every episode using that beat sounds
   identical. The hook must come from the concrete paper — a surprising finding, a
   bold claim, a real tension — not a reusable phrase about how much a host likes it.
"""
    multi_intro = f"""   Then Hal opens on the EPISODE FOCUS below, not on any single paper. Use
   the focus's concrete hook (an announcement, a tension, a question) in the
   hosts' own words, then name the source works that will answer it: for each,
   its short title, first author and colleagues, lab or institution ONLY if the
   source text states it, and year. Never call one of them "today's paper".
   EPISODE FOCUS:
   {goal}
   Facts in the focus are the only facts allowed about things that have no
   source paper; do not embellish them.
"""
    intro_details = (multi_intro if (goal and num_papers > 1)
                     else single_intro)

    p1 = f"""Generate PART 1 of {num_parts} of a podcast conversation.

{host_block}

EPISODE BIBLE (follow this allocation strictly):
{bible_text}

PART 1 COVERS — INTRO AND BACKGROUND FOUNDATIONS:
1. INTRO: Speaker A delivers this intro VERBATIM as the FIRST line:
   "{intro}"
{intro_details}   This is the ONLY time authors and full title should be stated.
{intro_joke_text}

2. FOUNDATIONAL BACKGROUND: The key topics are: {topic_list}.
   For any topic that's new to the audience, explain it thoroughly. Compare with more
   familiar concepts. Give foundational works their known citation details on
   first mention; later references use a short name.
{new_topic_bg}{source_guidance}
{color_facts_text}

{part_style()}

Output as JSON array: [{{"speaker": "A", "text": "..."}}, ...]
Only output the JSON array.

Source paper (read from file):
{paper_file}"""

    # The intro sets up the whole episode: title, authors, opening
    # angle, and any goal-directed framing (e.g. a prior-episode
    # reference requested via --goal). A canned fallback intro can't
    # do that job, so Part 1 gets one retry and then fails the whole
    # generation loudly rather than shipping a degraded episode.
    part_seg_counts = []
    p1_script, p1_error = _generate_script_part(
        backend, model, p1, 1, num_parts, attempts=3, min_segments=4)
    if not p1_script:
        raise RuntimeError(
            f"Part 1 (intro) generation failed after 2 attempts: {p1_error}")
    p1_words = sum(len(s["text"].split()) for s in p1_script)
    print(f"[Podcast]     {len(p1_script)} segments, {p1_words} words", file=sys.stderr)

    all_scripts.extend(p1_script)
    part_seg_counts.append(len(p1_script))

    # Extract questions and key concepts from a script part for the coverage memo
    def _extract_questions(segs):
        questions = []
        for s in segs:
            txt = s.get("text", "")
            # Find sentences ending with '?'
            for sentence in txt.replace("?", "?\n").split("\n"):
                sentence = sentence.strip()
                if sentence.endswith("?") and len(sentence) > 20:
                    questions.append(sentence)
        return questions

    def _extract_topics_discussed(segs):
        # Get a compact summary of what was discussed
        return "\n".join([f'- {s["speaker"]}: {s["text"][:150]}' for s in segs[:8]])

    # Build coverage memo from Part 1
    p1_questions = _extract_questions(p1_script)
    p1_topics = _extract_topics_discussed(p1_script)
    coverage_memo = f"""COVERAGE MEMO — Questions and excerpts from Part 1:
Use this partial record to avoid repeated answers, not as proof that every
planned concept was explained or understood. Useful clarifying follow-ups are
allowed. Do not repeat the opening citation or restart the background.

QUESTIONS ASKED IN PART 1 (avoid duplicate answers; address unresolved details):
{chr(10).join('- ' + q for q in p1_questions) if p1_questions else '- (none)'}

Topics discussed:
{p1_topics}
"""

    def _recap(segs):
        last = segs[-2:] if len(segs) >= 2 else segs
        return "\n".join([f'{s["speaker"]}: {s["text"][:300]}' for s in last])

    # PART 2: Deep Dive (or Deep Dive + Critical Analysis + Conclusion for 2-part)
    if num_parts == 2:
        p2_label = "Deep Dive + Critical Analysis + Conclusion"
        p2_content = f"""PART 2 COVERS — DEEP DIVE, CRITICAL ANALYSIS, AND CONCLUSION (FINAL PART):
1. Explain the core method, contribution, and selected findings. Lead with their meaning,
   then a memorable comparison and its limit; do not walk through result tables.
2. Technical concepts the audience needs, with analogies.{source_guidance}
3. Critical analysis: address these questions naturally:
{questions_text}
4. Additional references: {extra_refs_text}
5. What's genuinely novel vs incremental? Limitations? Blind spots?
6. PRACTICAL IMPLICATIONS: Who does this affect?
7. CLOSING: Hal summarizes key takeaways. End with a simple farewell.
   Do NOT tease any "next episode" topic."""
    else:
        p2_label = "Deep dive into content"
        p2_content = f"""PART 2 COVERS — DEEP DIVE INTO THE CONTENT (only items from part_2_must_cover):
1. Explain the core method, contribution, and selected findings presented in this work.
   What should listeners remember, and which comparison makes that clear?
   Summarize patterns across benchmarks instead of touring tables or scores.
2. Explain any technical concepts that the audience needs to understand.
   Use analogies and comparisons to make complex ideas accessible.
3. Reference related works that provide context — give known citation details
   on first mention, then use a short unambiguous name."""

    print(f"[Podcast]   Part 2/{num_parts}: {p2_label}...", file=sys.stderr)

    # Write paper content to file for Part 2 (avoid inline text hang)
    import uuid as _uuid_p2
    from pathlib import Path as _Path_p2
    p2_context_dir = _Path_p2.cwd() / ".claude" / "paper-context"
    p2_context_dir.mkdir(parents=True, exist_ok=True)
    p2_paper_file = str(p2_context_dir / f"part2-{_uuid_p2.uuid4().hex[:8]}.txt")
    with open(p2_paper_file, 'w') as f:
        f.write(text)

    p2 = f"""Generate PART 2 of {num_parts} of a podcast conversation.{' This is the FINAL part.' if num_parts == 2 else ''} Continues from Part 1.
Last lines from Part 1:
{_recap(p1_script)}

{host_block}

EPISODE BIBLE (follow this allocation strictly):
{bible_text}

{coverage_memo}

{no_repeat_rules}

{p2_content}

HUMOR POLICY — STRICT:
Do NOT insert generic jokes, puns, or formulaic humor.
The ONLY acceptable humor is SITUATIONAL — arising naturally from the material.
If nothing is genuinely funny in context, use ZERO jokes.
{color_facts_text}

{part_style()}

Output as JSON array: [{{"speaker": "A", "text": "..."}}, ...]
Only output the JSON array.

Source content (read from file):
{p2_paper_file}"""

    p2_script, _p2_error = _generate_script_part(
        backend, model, p2, 2, num_parts, attempts=3, min_segments=4)
    p2_words = sum(len(s["text"].split()) for s in p2_script)
    print(f"[Podcast]     {len(p2_script)} segments, {p2_words} words", file=sys.stderr)
    all_scripts.extend(p2_script)
    part_seg_counts.append(len(p2_script))

    # Update coverage memo
    p2_questions = _extract_questions(p2_script)
    p2_topics = _extract_topics_discussed(p2_script)
    coverage_memo += f"""
QUESTIONS ASKED IN PART 2 (avoid duplicate answers; address unresolved details):
{chr(10).join('- ' + q for q in p2_questions) if p2_questions else '- (none)'}

Topics discussed in Part 2:
{p2_topics}
"""

    # PART 3: Critical Analysis + References (skip for 2-part episodes)
    if num_parts >= 3:
      print(f"[Podcast]   Part 3/{num_parts}: Critical analysis...", file=sys.stderr)

      # Write paper content to file for Part 3 (avoid inline text hang)
      import uuid as _uuid_p3
      from pathlib import Path as _Path_p3
      p3_context_dir = _Path_p3.cwd() / ".claude" / "paper-context"
      p3_context_dir.mkdir(parents=True, exist_ok=True)
      p3_paper_file = str(p3_context_dir / f"part3-{_uuid_p3.uuid4().hex[:8]}.txt")
      with open(p3_paper_file, 'w', errors="replace") as f:
          f.write(text)

      p3 = f"""Generate PART 3 of {num_parts} of a podcast conversation.{' This is the FINAL part.' if num_parts == 3 else ''} Continues from Part 2.
Last lines from Part 2:
{_recap(p2_script)}

{host_block}

EPISODE BIBLE (follow this allocation strictly):
{bible_text}

{coverage_memo}

{no_repeat_rules}

PART 3 COVERS — CRITICAL ANALYSIS (only items from part_3_must_cover):
1. Address these critical questions naturally:
{questions_text}

2. Discuss relevant additional references. Give known citation details on first
   mention only, and explain why each matters here:
{extra_refs_text}

3. What's genuinely novel vs incremental? What are the limitations or blind spots?
   What's missing? Be honest and specific.
{"" if num_parts > 3 else """
4. PRACTICAL IMPLICATIONS: Who does this affect? What should practitioners do differently?
5. FUTURE DIRECTIONS: Where is this heading? Open questions?
6. CLOSING: Hal summarizes key takeaways. End with a simple farewell.
   Do NOT tease any next episode topic."""}

HUMOR POLICY — STRICT:
Do NOT insert generic jokes, puns, or formulaic humor.
The ONLY acceptable humor is SITUATIONAL — arising naturally from the material.
If nothing is genuinely funny in context, use ZERO jokes.
{color_facts_text}

{part_style()}

Output as JSON array: [{{"speaker": "A", "text": "..."}}, ...]
Only output the JSON array.

Source content (read from file):
{p3_paper_file}"""

      p3_script, _p3_error = _generate_script_part(
          backend, model, p3, 3, num_parts, attempts=3, min_segments=4)
      p3_words = sum(len(s["text"].split()) for s in p3_script)
      print(f"[Podcast]     {len(p3_script)} segments, {p3_words} words", file=sys.stderr)
      all_scripts.extend(p3_script)
      part_seg_counts.append(len(p3_script))

      # Update coverage memo
      p3_questions = _extract_questions(p3_script)
      coverage_memo += f"""
QUESTIONS ASKED IN PARTS 1-3 (avoid duplicate answers; address unresolved details):
{chr(10).join('- ' + q for q in (p1_questions + p2_questions + p3_questions)) if (p1_questions + p2_questions + p3_questions) else '- (none)'}
"""

    # PART 4: Real-World Impact + Conclusion (only for 4-part episodes)
    if num_parts >= 4:
      print(f"[Podcast]   Part 4/{num_parts}: Impact + conclusion...", file=sys.stderr)
      p4 = f"""Generate PART 4 of 4 (the FINAL part) of a podcast conversation. Continues from Part 3.
Last lines from Part 3:
{_recap(p3_script)}

{host_block}

EPISODE BIBLE (follow this allocation strictly):
{bible_text}

{coverage_memo}

{no_repeat_rules}

PART 4 COVERS — REAL-WORLD IMPACT AND CONCLUSION (only items from part_4_must_cover):
1. PRACTICAL IMPLICATIONS: Who does this affect? What should practitioners,
   companies, or researchers do differently based on this work?

2. FUTURE DIRECTIONS: Where is this heading? What are the open questions?

3. CLOSING: Hal summarizes key takeaways for the audience. What should the listener
   remember? End with a simple farewell — Hal thanks the audience and Ada.
   Do NOT tease or mention any "next episode" topic. Do NOT invent future episode
   subjects. Just say goodbye naturally.
{color_facts_text}

{part_style()}

Output as JSON array: [{{"speaker": "A", "text": "..."}}, ...]
Only output the JSON array.

Source content:
{text[:10000]}"""

      p4_script, _p4_error = _generate_script_part(
          backend, model, p4, 4, num_parts, attempts=3, min_segments=4)
      p4_words = sum(len(s["text"].split()) for s in p4_script)
      print(f"[Podcast]     {len(p4_script)} segments, {p4_words} words", file=sys.stderr)
      all_scripts.extend(p4_script)
      part_seg_counts.append(len(p4_script))

    # --- EDITORIAL PASS: Review repetition, flow, and spoken results ---
    print("[Podcast]   Editorial pass: reviewing repetition, flow, and benchmark narration...", file=sys.stderr)
    full_transcript = "\n".join([f'{i+1}. {s["speaker"]}: {s["text"]}' for i, s in enumerate(all_scripts)])
    edit_prompt = f"""You are a podcast script editor. Review this full transcript and fix it.

RULES:
1. REMOVE or REWRITE questions that merely repeat an already answered question.
   Keep follow-ups that resolve a specific confusion, test an answer, or address
   something still unanswered. Do not replace repetition with invented discussion.
2. REMOVE repeated explanations of settled points. Keep brief callbacks and
   clarification or correction of a specific misunderstood step.
3. REMOVE repeated full citations, including re-introductions of the primary
   paper after the intro. Preserve the first citation of each related work,
   even when it appears later in the episode.
4. REMOVE filler/padding segments that add no new information (e.g., "That's a great point" 
   followed by repeating what was just said).
5. Ensure smooth transitions — if you remove a segment, adjust the surrounding segments so
   the conversation flows naturally.
6. Do NOT add new factual claims or change the meaning. You may round numbers and
   derive simple comparisons from verified evidence to make existing results speakable.
   Preserve the metric, baseline, conditions, uncertainty, and material caveats.
7. Keep the conversation feeling natural — some acknowledgment between speakers is fine,
   but it should advance understanding, not rehash a settled point.
8. REWRITE dense benchmark readouts, including lists spread across alternating hosts.
   Keep the finding, one useful comparison, and its limit. Shorten within turns and
   preserve useful back-and-forth; do not just delete whole exchanges. Do not force
   short reactions or questions to become long speeches. Keep essential contrary results.
9. Repair question-answer mismatches and abrupt changes of subject using the
   existing evidence. If the source leaves a question open, acknowledge that.
   Trim repeated praise, names, citation details, and generic hedges; preserve
   necessary attribution and every qualification that changes the conclusion.
10. Rewrite forced cut-ins and staged arguments as ordinary exchanges. Removing
    an interrupt flag alone does not fix repetitive "wait, wait" dialogue.
11. CUT NUMBERS outside the bible's number_budget: setup parameters, spec sheets,
    version strings, citation lists, secondary results, and spoken arithmetic.
    Replace each with the qualitative point it supported. Make sure every
    core_insight is actually explained in plain words somewhere.

{_DIALOGUE_QUALITY_RULES}

{dynamics_text}

{_BENCHMARK_NARRATION_RULES}

{_NUMBER_DISCIPLINE_RULES}

EPISODE BIBLE (evidence for checking existing claims, not a list to read aloud):
{bible_text}

Source content (read from file to verify existing claims and comparison arithmetic;
do not import additional results into the transcript):
{bible_file}

Output the EDITED script as a JSON array: [{{"speaker": "A", "text": "..."}}, ...]
Preserve useful existing interrupt flags within the episode limit; do not add new ones.
Only output the JSON array.

FULL TRANSCRIPT:
{full_transcript}"""

    try:
        edited_script = llm_call(backend, model, edit_prompt, temperature=0.3, max_tokens=16000)
        if isinstance(edited_script, list) and len(edited_script) > 5:
            # The editorial rewrite is a single big call; if it was
            # truncated (token cutoff / capacity error mid-stream) it can
            # come back short or ending mid-word and silently replace the
            # good multi-part script. Reject a truncated/over-pruned edit.
            too_short = len(edited_script) < 0.7 * len(all_scripts)
            last_txt = (edited_script[-1].get("text") or "").rstrip()
            truncated = not last_txt.endswith(_TERMINAL_PUNCT)
            # Reject an edit that drops a turn (introduces new adjacent
            # same-speaker segments the original did not have).
            added_runs = (_speaker_run_count(edited_script)
                          > _speaker_run_count(all_scripts))
            if too_short or truncated or added_runs:
                print(f"[Podcast]   Editorial result rejected "
                      f"({len(edited_script)} vs {len(all_scripts)} segs, "
                      f"ends_clean={not truncated}, "
                      f"added_speaker_runs={added_runs}) — keeping original",
                      file=sys.stderr)
            else:
                removed = len(all_scripts) - len(edited_script)
                edited_words = sum(len(s["text"].split()) for s in edited_script)
                print(f"[Podcast]   Editorial: {len(edited_script)} segments ({removed:+d}), {edited_words} words", file=sys.stderr)
                all_scripts = edited_script
        else:
            print("[Podcast]   Editorial pass returned invalid result, using original", file=sys.stderr)
    except Exception as e:
        print(f"[Podcast]   Editorial pass failed ({e}), using original script", file=sys.stderr)

    # NUMBER BUDGET: the editor routinely leaves spec-sheet figures in place;
    # measure and send only the densest turns back for a targeted rewrite.
    max_density = float(podcast_config.get("max_numbers_per_kword", 12))
    all_scripts = _prune_numbers(backend, model, all_scripts, bible_text,
                                 max_density)
    print(f"[Podcast]   Numeric density: {_numeric_density(all_scripts):.1f}"
          f"/1k words (budget {max_density:g})", file=sys.stderr)

    script = all_scripts

    # CONCLUSION REPAIR: a truncated final part (capacity/rate-limit error
    # or token cutoff) leaves the episode ending mid-sentence or on an
    # unanswered question — the "dies mid-thought" failure. Generate a
    # real Hal-led closing rather than shipping a broken ending.
    if script and not _ends_properly(script):
        print("[Podcast]   Episode does not end on a conclusion — "
              "generating a closing", file=sys.stderr)
        closing = _generate_closing(backend, model, script,
                                    host_block, common_style)
        if closing:
            script = script + closing
            all_scripts = script
            print(f"[Podcast]   Appended {len(closing)}-segment closing",
                  file=sys.stderr)

    # LLMs may exceed prompt budgets, including during editing/repair.
    # Enforce the episode-wide ceiling before the TTS mixer sees flags.
    script = _limit_interrupts(script, interrupt_count)

    total_words = sum(len(s["text"].split()) for s in script)
    print(f"[Podcast]   Total: {len(script)} segments, {total_words} words (~{total_words/150:.0f} min)", file=sys.stderr)

    # Mark all provided fun facts as used (even if LLM didn't use them all,
    # we cycle through to keep things fresh)
    if all_facts:
        fact_ids = [f["id"] for f in all_facts if "id" in f]
        if fact_ids:
            conn = get_connection()
            init_db(conn)
            mark_facts_used(conn, fact_ids)
            conn.close()
            print(f"[Podcast]   Marked {len(fact_ids)} fun facts as used", file=sys.stderr)

    # Use sources already collected from Pass 1 and Pass 2
    sources = all_sources

    # Merge sources from all passes
    seen_titles = set()
    merged_sources = []
    for s in list(sources) + all_sources:
        title = s.get("title", "").lower().strip()
        if title and title not in seen_titles:
            seen_titles.add(title)
            merged_sources.append(s)

    # ANTI-PATTERN VALIDATION: warn on deprecated phrases in the script.
    # The "what sold/drew/fascinated me" family is the formulaic
    # "here's why I like this paper" opener that made every episode's
    # intro sound identical — flag it so a regression is visible.
    banned_phrases = ["caught my attention", "capture my attention",
                      "captured my attention",
                      "what sold me", "what drew me", "what fascinated me",
                      "what struck me", "what grabbed me",
                      "the theoretical grounding"]
    for seg in script:
        seg_text = seg.get("text", "").lower()
        for phrase in banned_phrases:
            if phrase in seg_text:
                print(f"[WARNING] ANTI-PATTERN in script: '{phrase}'",
                      file=sys.stderr)

    # DIALOGUE CONTINUITY: surface any dropped hand-offs (adjacent
    # same-speaker turns), so a broken exchange doesn't pass unnoticed.
    runs = _speaker_run_count(script)
    if runs:
        for i in range(1, len(script)):
            if script[i].get("speaker") == script[i - 1].get("speaker"):
                print(f"[WARNING] dropped turn: segments {i-1}->{i} both "
                      f"speaker {script[i].get('speaker')!r}", file=sys.stderr)

    # QUALITY GATE: a healthy episode is 1200+ words across 15+
    # segments. When the LLM passes fail, only fallback stubs remain —
    # refuse to synthesize a 40-second episode and fail the submission
    # loudly instead of uploading a broken draft that looks successful.
    if part_seg_counts and part_seg_counts[-1] == 0:
        raise RuntimeError(
            f"Final part {len(part_seg_counts)}/{num_parts} produced no "
            "segments — episode would end without a conclusion")
    # A non-empty final part can still be truncated mid-sentence. After
    # closing repair the episode MUST end on a complete conclusion; if
    # it still doesn't, fail loudly rather than ship a mid-thought death.
    if script and not _ends_properly(script):
        last_txt = next((s.get("text", "") for s in reversed(script)
                         if (s.get("text") or "").strip()), "")
        raise RuntimeError(
            "episode does not end on a proper conclusion (final part "
            "truncated mid-thought and closing repair failed) — refusing "
            f"to ship; last line: {last_txt[-120:]!r}")
    total_words = sum(len(s.get("text", "").split()) for s in script)
    min_words = podcast_config.get("min_script_words", 600)
    if total_words < min_words or len(script) < 6:
        raise RuntimeError(
            f"Generated script too short ({total_words} words, "
            f"{len(script)} segments; need >= {min_words} words and 6 "
            "segments) — LLM passes failed; refusing to synthesize a "
            "stub episode")

    # Return opening_reason so it can be tracked in the database
    return script, merged_sources, topic_names, (opening_reason or "")


def create_podcast(text, config, covered_topics=None, opening_reason=None):
    """Create a podcast by generating script + stitching TTS segments.

    Args:
        text: Paper content/metadata
        config: Config dict
        covered_topics: Set of previously covered topics
        opening_reason: Opening phrase to use (e.g., "This really caught my attention")

    Returns (tmpdir, list_file, segment_files, sources, topic_names,
    script, opening_reason_used, quiz); quiz is None unless
    podcast.quiz.enabled and generation succeeded.
    """
    podcast_config = config.get("podcast", {})

    print("[Podcast] Generating conversation script...", file=sys.stderr)
    script, sources, topic_names, opening_reason_used = generate_podcast_script(
        text, config, covered_topics, opening_reason=opening_reason
    )

    quiz = None
    if podcast_config.get("quiz", {}).get("enabled", False):
        from quiz import generate_quiz
        print("[Podcast] Generating comprehension quiz...", file=sys.stderr)
        quiz, script = generate_quiz(
            get_llm_backend(config), podcast_config.get("llm_model", "sonnet"),
            script, text)

    tmpdir, list_file, segment_files = synthesize_script(script, config)
    return (tmpdir, list_file, segment_files, sources, topic_names, script,
            opening_reason_used, quiz)


def _voices(config):
    el_config = config.get("elevenlabs", {})
    voice_a = el_config.get("voice_a", "oTOJ3soGzir2ldiaDSNs")  # Host A
    voice_b = el_config.get("voice_b", "HBQuDIqftrmAQQAHSWnF")  # Host B
    voices = el_config.get("voices", {})
    if voices.get("host", {}).get("voice_id"):
        voice_a = voices["host"]["voice_id"]
    if voices.get("guest", {}).get("voice_id"):
        voice_b = voices["guest"]["voice_id"]
    return voice_a, voice_b


def _pad_silence(path, seconds):
    """Append seconds of silence to an mp3 in place (SRT stays aligned)."""
    import subprocess
    padded = path + ".pad.mp3"
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", path, "-af", f"apad=pad_dur={float(seconds)}",
         "-c:a", "libmp3lame", "-q:a", "2", padded],
        capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg pad failed: {result.stderr[:200]}")
    os.replace(padded, path)


def synthesize_script(script, config):
    """TTS every segment and build the ffmpeg concat list.

    Returns (tmpdir, list_file, segment_files); segment_files align 1:1
    with script for generate_srt.
    """
    import subprocess
    import tempfile

    podcast_config = config.get("podcast", {})
    voice_a, voice_b = _voices(config)

    interrupt_segs = sum(1 for s in script if s.get("interrupt"))
    print(f"[Podcast] Synthesizing {len(script)} segments, "
          f"{interrupt_segs} interrupts", file=sys.stderr)

    # Generate TTS for each segment.
    # Sweep stale artifacts from prior crashed runs before we start
    # adding more, then assemble under the work directory, not /tmp.
    sweep_stale_podcast_tmp()
    tmpdir = tempfile.mkdtemp(prefix="podcast_", dir=podcast_work_dir())
    segment_files = []

    # --- Generate countdown + theme song intro ---
    # Strategy: 3 2 1 countdown, then theme song plays, then hosts begin script
    print("[Podcast] Generating countdown intro...", file=sys.stderr)
    import subprocess

    # Countdown: 3 (Hal), 2 (Ada), 1 (Hal)
    # Pass config on first call to set module-level TTS backend
    tts_segment("three", voice_a, os.path.join(tmpdir, "countdown_3.mp3"), config)
    tts_segment("two", voice_b, os.path.join(tmpdir, "countdown_2.mp3"))
    tts_segment("one", voice_a, os.path.join(tmpdir, "countdown_1.mp3"))
    time.sleep(0.3)

    # Short pause between countdown numbers and after final countdown
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
         "-t", "0.3", "-c:a", "libmp3lame", "-q:a", "2",
         os.path.join(tmpdir, "short_pause.mp3")],
        capture_output=True, text=True
    )

    # Short pause after final countdown (before theme)
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
         "-t", "0.3", "-c:a", "libmp3lame", "-q:a", "2",
         os.path.join(tmpdir, "after_countdown_pause.mp3")],
        capture_output=True, text=True
    )

    # Append theme song if it exists (from podcast-theme directory)
    # podcast.theme_intro: path to an intro sting, or "" for none.
    theme_cfg = podcast_config.get(
        "theme_intro", str(Path(__file__).parent / "podcast-theme" /
                           "theme-intro.mp3"))
    theme_intro = Path(theme_cfg) if theme_cfg else Path("/nonexistent")
    theme_intro_file = None

    if theme_intro.exists():
        theme_intro_file = str(theme_intro)
        print(f"[Podcast] Theme intro prepared ({theme_intro.name})", file=sys.stderr)
    else:
        print("[Podcast] Warning: theme-intro.mp3 not found, skipping theme",
              file=sys.stderr)

    # Build the intro sequence: countdown -> pause -> theme (8s intro)
    intro_audio_files = [
        os.path.join(tmpdir, "countdown_3.mp3"),
        os.path.join(tmpdir, "short_pause.mp3"),
        os.path.join(tmpdir, "countdown_2.mp3"),
        os.path.join(tmpdir, "short_pause.mp3"),
        os.path.join(tmpdir, "countdown_1.mp3"),
        os.path.join(tmpdir, "after_countdown_pause.mp3"),
    ]
    if theme_intro_file and os.path.exists(theme_intro_file):
        intro_audio_files.append(theme_intro_file)
        print("[Podcast] Theme song appended to intro", file=sys.stderr)

    # --- Generate main script TTS ---
    for i, seg in enumerate(script):
        voice = voice_a if seg["speaker"] == "A" else voice_b
        seg_path = os.path.join(tmpdir, f"seg_{i:03d}.mp3")
        print(f"[Podcast] TTS segment {i+1}/{len(script)} ({seg['speaker']})"
              f"{'[INT]' if seg.get('interrupt') else ''}...", file=sys.stderr)
        tts_segment(seg["text"], voice, seg_path, config)
        if seg.get("pause_after"):
            _pad_silence(seg_path, seg["pause_after"])
        segment_files.append(seg_path)
        time.sleep(0.3)  # Rate limit courtesy

    # Build concat list, handling interrupts with crossfade
    list_file = os.path.join(tmpdir, "segments.txt")
    # For interrupts, we'll create overlapped segments using ffmpeg amix
    final_segment_files = []
    i = 0
    while i < len(segment_files):
        if i + 1 < len(segment_files) and script[i + 1].get("interrupt"):
            # Overlap: mix last 0.8s of current with start of next
            overlap_path = os.path.join(tmpdir, f"overlap_{i:03d}.mp3")
            import subprocess
            # Get duration of current segment
            dur = _get_segment_duration(segment_files[i])
            if dur > 1.0:
                # Trim current to lose last 0.8s, then crossfade with next
                trimmed = os.path.join(tmpdir, f"trimmed_{i:03d}.mp3")
                tail = os.path.join(tmpdir, f"tail_{i:03d}.mp3")
                trim_at = dur - 0.8
                # Get trimmed main part
                subprocess.run(
                    ["ffmpeg", "-y", "-i", segment_files[i], "-t", str(trim_at),
                     "-c:a", "libmp3lame", "-q:a", "2", trimmed],
                    capture_output=True, text=True
                )
                # Get the tail (last 0.8s) and overlay with interrupt start
                subprocess.run(
                    ["ffmpeg", "-y", "-i", segment_files[i], "-ss", str(trim_at),
                     "-c:a", "libmp3lame", "-q:a", "2", tail],
                    capture_output=True, text=True
                )
                subprocess.run(
                    ["ffmpeg", "-y", "-i", tail, "-i", segment_files[i + 1],
                     "-filter_complex",
                     "[0:a][1:a]amix=inputs=2:duration=longest:normalize=0[out]",
                     "-map", "[out]", "-c:a", "libmp3lame", "-q:a", "2", overlap_path],
                    capture_output=True, text=True
                )
                final_segment_files.append(trimmed)
                final_segment_files.append(overlap_path)
                print(f"[Podcast]   Overlapped segments {i+1}+{i+2} (interrupt)", file=sys.stderr)
            else:
                final_segment_files.append(segment_files[i])
                final_segment_files.append(segment_files[i + 1])
            i += 2
        else:
            final_segment_files.append(segment_files[i])
            i += 1

    # Prepend the countdown intro to the final segment list
    with open(list_file, "w") as f:
        for sf in intro_audio_files:
            f.write(f"file '{sf}'\n")
        for sf in final_segment_files:
            f.write(f"file '{sf}'\n")

    return tmpdir, list_file, segment_files


def _get_segment_duration(filepath):
    """Get duration of an audio file in seconds using ffprobe."""
    import subprocess
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", filepath],
        capture_output=True, text=True
    )
    try:
        return float(result.stdout.strip())
    except (ValueError, AttributeError):
        return 0.0


def _format_srt_time(seconds):
    """Format seconds as SRT timestamp: HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def save_transcript(script, output_path, host_names=None):
    """Save the podcast script as plain text transcript.

    Args:
        script: List of {speaker, text} dicts.
        output_path: Path to write the .txt transcript.
        host_names: Dict mapping "A"/"B" to names. Defaults to Hal/Ada.
    """
    if host_names is None:
        host_names = {"A": "Hal Turing", "B": "Dr. Ada Shannon"}

    with open(output_path, "w") as f:
        for seg in script:
            name = host_names.get(seg["speaker"], seg["speaker"])
            f.write(f"{name}: {seg['text']}\n\n")
    print(f"[Podcast] Transcript saved to {output_path}", file=sys.stderr)


def generate_srt(script, segment_files, output_path, silence_duration=1.0, host_names=None):
    """Generate an SRT subtitle file from segment audio durations.

    Args:
        script: List of {speaker, text} dicts.
        segment_files: List of audio file paths (matching script order).
        output_path: Path to write the .srt file.
        silence_duration: Duration of leading silence in seconds.
        host_names: Dict mapping "A"/"B" to names.
    """
    if host_names is None:
        host_names = {"A": "Hal Turing", "B": "Dr. Ada Shannon"}

    current_time = silence_duration  # Start after silence lead-in

    with open(output_path, "w") as f:
        for i, (seg, seg_file) in enumerate(zip(script, segment_files)):
            duration = _get_segment_duration(seg_file)
            start_time = current_time
            end_time = current_time + duration

            name = host_names.get(seg["speaker"], seg["speaker"])

            f.write(f"{i + 1}\n")
            f.write(f"{_format_srt_time(start_time)} --> {_format_srt_time(end_time)}\n")
            f.write(f"[{name}] {seg['text']}\n\n")

            current_time = end_time

    print(f"[Podcast] SRT subtitles saved to {output_path}", file=sys.stderr)


def _create_mixed_intro(theme_file, first_segment, tmpdir, overlap_start_ms=1000, theme_volume=0.35, intro_theme_duration_ms=None, dynamic_ducking=False):
    """Create intro file with theme + overlapped first dialogue segment.

    Theme plays at lower volume (background), dialogue starts at overlap_start_ms.
    If dynamic_ducking=True: theme volume ducks when dialogue plays, raises when silent.
    Theme is trimmed to intro_theme_duration_ms for snappier intro.
    Returns path to mixed intro file.
    """
    import subprocess
    overlap_s = overlap_start_ms / 1000.0

    # Trim theme to intro duration if specified, otherwise use full theme
    if intro_theme_duration_ms:
        intro_s = intro_theme_duration_ms / 1000.0
        trimmed_theme = os.path.join(tmpdir, "theme_intro.mp3")
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", theme_file, "-t", str(intro_s),
             "-c:a", "libmp3lame", "-q:a", "2", trimmed_theme],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            print(f"[Podcast] Warning: Theme trim failed, using full theme", file=sys.stderr)
            trimmed_theme = theme_file
    else:
        # Use full theme - let it play its complete build-up
        trimmed_theme = theme_file

    mixed_intro = os.path.join(tmpdir, "mixed_intro.mp3")

    # FFmpeg filter: mix trimmed theme (lower volume) and first segment (normal volume)
    # [0] = trimmed theme at reduced volume (background)
    # [1] = first segment (delayed to start at overlap_s, normal volume)
    # weights: theme=0.4, dialogue=1.0 ensures dialogue stays prominent over theme
    filter_complex = (
        f"[0:a]volume={theme_volume}[theme_quiet];"
        f"[1:a]adelay={int(overlap_s*1000)}|{int(overlap_s*1000)}[seg_delayed];"
        f"[theme_quiet][seg_delayed]amix=inputs=2:weights='0.4 1':duration=max[out]"
    )

    result = subprocess.run(
        ["ffmpeg", "-y",
         "-i", trimmed_theme,
         "-i", first_segment,
         "-filter_complex", filter_complex,
         "-map", "[out]",
         "-c:a", "libmp3lame", "-q:a", "2",
         mixed_intro],
        capture_output=True, text=True
    )

    if result.returncode != 0:
        print(f"[Podcast] Warn: Mixed intro failed: {result.stderr[:100]}", file=sys.stderr)
        return None

    print(f"[Podcast] Created mixed intro (theme at {int(theme_volume*100)}% volume)", file=sys.stderr)
    return mixed_intro


def finalize_podcast(tmpdir, list_file, output_path, theme_fade_duration_ms=0, overlap_start_ms=1500):
    """Concatenate segments, optionally with theme-dialogue crossfade overlap.

    Caller is responsible for invoking cleanup_podcast_tmpdir(tmpdir)
    once generate_srt / save_transcript have finished reading the
    per-segment files.

    Args:
        tmpdir: Temporary directory for intermediate files
        list_file: FFmpeg concat demux file
        output_path: Output MP3 file path
        theme_fade_duration_ms: Duration in ms for theme to fade out while
                               dialogue fades in (0 = no crossfade)
        overlap_start_ms: When first dialogue starts relative to theme start
    """
    import subprocess

    if theme_fade_duration_ms <= 0:
        # Simple concatenation without crossfade
        # Use -protocol_whitelist to allow file:// protocol for concat demuxer safety
        result = subprocess.run(
            ["ffmpeg", "-y", "-protocol_whitelist", "file,pipe", "-f", "concat", "-safe", "0", "-i", list_file,
             "-c:a", "libmp3lame", "-q:a", "2", output_path],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {result.stderr[:200]}")
        print(f"[Podcast] Saved to {output_path}", file=sys.stderr)
        return output_path

    # With crossfade: create mixed intro, then concat with remaining segments
    try:
        # Parse list file to find theme and segments
        with open(list_file, 'r') as f:
            lines = f.readlines()

        theme_file = None
        dialogue_segments = []
        remaining_files = []

        for line in lines:
            if "file '" in line:
                filepath = line.split("file '")[1].split("'")[0]
                if "seg_" in filepath or "segment_" in filepath:
                    dialogue_segments.append(filepath)
                elif "theme" in filepath.lower() and theme_file is None:
                    theme_file = filepath

        # Split: first 2-3 segments are part of crossfade, rest are remaining
        # BUT: only bundle segments if there are NO sound effects (sound indices would shift)
        # Check for sound files (either in sounds/ dir OR normalized in tmpdir with norm_ prefix)
        has_sounds = bool([f for l in lines if "file '" in l and ("sounds/" in l or "norm_" in l)])

        if len(dialogue_segments) > 2 and not has_sounds:
            # Safe to bundle: no sound effects to lose
            crossfade_segments = dialogue_segments[:3]  # First 3 lines over theme
            remaining_files = dialogue_segments[3:] + [f for l in lines
                                                        if "file '" in l and "seg_" not in l and "theme" not in l.lower()
                                                        for f in [l.split("file '")[1].split("'")[0]]]
        else:
            # Keep segments separate to preserve sound indices
            crossfade_segments = dialogue_segments[:1] if dialogue_segments else []
            remaining_files = dialogue_segments[1:] if len(dialogue_segments) > 1 else []
            remaining_files += [f for l in lines
                              if "file '" in l and "seg_" not in l and "theme" not in l.lower()
                              for f in [l.split("file '")[1].split("'")[0]]]

        first_segment = crossfade_segments[0] if crossfade_segments else None

        print(f"[Podcast] Crossfade parse: theme={os.path.basename(theme_file) if theme_file else 'NONE'}, first_seg={os.path.basename(first_segment) if first_segment else 'NONE'}, remaining={len(remaining_files)}", file=sys.stderr)

        if not theme_file or not first_segment:
            # Fallback: no crossfade
            result = subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file,
                 "-c:a", "libmp3lame", "-q:a", "2", output_path],
                capture_output=True, text=True
            )
            if result.returncode != 0:
                raise RuntimeError(f"ffmpeg failed: {result.stderr[:200]}")
            return output_path

        # Create mixed intro (theme + first 2-3 dialogue segments overlapped)
        # Use theme-intro.mp3 for standard episodes, theme.mp3 for special episodes
        theme_intro = Path(__file__).parent / "podcast-theme" / "theme-intro.mp3"
        theme_full = Path(__file__).parent / "podcast-theme" / "theme.mp3"

        # Check if this is a theatrical/special episode based on concat list
        concat_text = open(list_file).read().upper() if list_file else ""
        is_theatrical = any(word in concat_text
                           for word in ["SOUL", "SEVERANCE", "VERA"])
        selected_theme = theme_full if is_theatrical and theme_full.exists() else theme_intro

        if selected_theme.exists():
            theme_file = str(selected_theme)
            theme_type = "full (theatrical)" if is_theatrical else "intro"
            print(f"[Podcast] Using theme ({theme_type}): {theme_file}", file=sys.stderr)

        # Concatenate first few dialogue segments for multi-line crossfade
        if len(crossfade_segments) > 1:
            dialogue_concat = os.path.join(tmpdir, "dialogue_intro_concat.txt")
            with open(dialogue_concat, 'w') as f:
                for seg in crossfade_segments:
                    f.write(f"file '{seg}'\n")

            combined_dialogue = os.path.join(tmpdir, "dialogue_intro_combined.mp3")
            result = subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", dialogue_concat,
                 "-c:a", "libmp3lame", "-q:a", "2", combined_dialogue],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                first_segment = combined_dialogue
                print(f"[Podcast] Concatenated {len(crossfade_segments)} opening segments for crossfade", file=sys.stderr)

        # theme_volume=0.35 makes theme background, host dialogue sits on top
        mixed_intro = _create_mixed_intro(theme_file, first_segment, tmpdir, overlap_start_ms)
        if not mixed_intro:
            # Fallback to simple concat
            result = subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file,
                 "-c:a", "libmp3lame", "-q:a", "2", output_path],
                capture_output=True, text=True
            )
            if result.returncode != 0:
                raise RuntimeError(f"ffmpeg failed: {result.stderr[:200]}")
            return output_path

        # Build new concat list with mixed intro + remaining segments
        new_list_file = os.path.join(tmpdir, "segments_with_mixed_intro.txt")
        with open(new_list_file, 'w') as f:
            f.write(f"file '{mixed_intro}'\n")
            for seg in remaining_files:
                f.write(f"file '{seg}'\n")

        print(f"[Podcast] New concat list: mixed_intro + {len(remaining_files)} segments -> {os.path.basename(new_list_file)}", file=sys.stderr)

        # DEBUG: print actual file content
        with open(new_list_file, 'r') as f:
            content = f.read()
            print(f"[Podcast] Concat list content:\n{content}", file=sys.stderr)

        # Concatenate all
        print(f"[Podcast] Concat command: new_list_file={os.path.basename(new_list_file)}", file=sys.stderr)
        result = subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", new_list_file,
             "-c:a", "libmp3lame", "-q:a", "2", output_path],
            capture_output=True, text=True
        )

        if result.returncode != 0:
            print(f"[Podcast] Concat FAILED: returncode={result.returncode}", file=sys.stderr)
            print(f"[Podcast] Error output: {result.stderr[:500]}", file=sys.stderr)
            print(f"[Podcast] Concat with mixed intro failed: {result.stderr[:200]}", file=sys.stderr)
            # Fallback to original list
            result = subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file,
                 "-c:a", "libmp3lame", "-q:a", "2", output_path],
                capture_output=True, text=True
            )
            if result.returncode != 0:
                raise RuntimeError(f"ffmpeg failed: {result.stderr[:200]}")

        print(f"[Podcast] Saved to {output_path} (theme crossfade: {theme_fade_duration_ms}ms)", file=sys.stderr)
        return output_path

    except Exception as e:
        print(f"[Podcast] Crossfade error: {e}", file=sys.stderr)
        # Fallback to simple concat
        result = subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file,
             "-c:a", "libmp3lame", "-q:a", "2", output_path],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {result.stderr[:200]}")
        return output_path


def _estimate_intro_duration(list_file):
    """Estimate total duration of intro files (before first dialogue).

    Returns duration in milliseconds, or 0 if unknown.
    """
    import subprocess
    import json
    import os

    total_ms = 0
    try:
        with open(list_file, 'r') as f:
            lines = f.readlines()

        # Find where dialogue starts (theme is the last intro file)
        # This is a heuristic: stop at first segment_*.mp3
        for line in lines:
            if "segment_" in line or "seg_" in line:
                break  # End of intro

            # Extract file path
            if line.startswith("file '"):
                filepath = line.split("file '")[1].split("'")[0]
                if os.path.exists(filepath):
                    # Query duration with ffprobe
                    result = subprocess.run(
                        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                         "-of", "default=noprint_wrappers=1:nokey=1:noprint_wrappers=1",
                         filepath],
                        capture_output=True, text=True, timeout=5
                    )
                    if result.returncode == 0:
                        dur_s = float(result.stdout.strip())
                        total_ms += int(dur_s * 1000)
    except Exception as e:
        print(f"[Podcast] Warning: Could not estimate intro duration: {e}", file=sys.stderr)
        return 0

    return total_ms


def cleanup_podcast_tmpdir(tmpdir):
    """Remove a podcast_* assembly directory after all artifacts are used.

    Must be called by the caller AFTER finalize_podcast, save_transcript,
    and generate_srt have run — those read per-segment audio files
    inside tmpdir.  Best-effort: failures are logged and ignored so
    cleanup never breaks generation.
    """
    import shutil
    if not tmpdir:
        return
    if not os.path.isdir(tmpdir):
        return
    try:
        shutil.rmtree(tmpdir, ignore_errors=True)
        print(f"[Podcast] Cleaned tmpdir {tmpdir}", file=sys.stderr)
    except OSError as exc:
        print(f"[Podcast] Warning: failed to clean {tmpdir}: {exc}",
              file=sys.stderr)
