"""Voice a Paper Trail episode with Fish Audio S2-Pro (local, open weights) instead of ElevenLabs.

Usage (run under gpuq; needs the fish-speech venv):
  ~/tools/fish-speech/.venv/bin/python drafts/paper-trail/fish_tts.py DIR [--fish ~/tools/fish-speech]
  # single storyteller: speaker "N" segments, one cloned voice
  ... fish_tts.py DIR --script narrator.script.json --stem narrator.fish --narrator-voice ada

Reads DIR/final/episode.script.json ([{speaker: A|B, text}]) and the host reference clips in
drafts/paper-trail/voices/{hal,ada}.{wav,txt}. It starts fish-speech's API server on a free local port, synthesizes
one WAV per segment into DIR/fish_segments/ (existing ones are reused, so a rerun resumes), then writes
DIR/final/episode.fish.{mp3,srt,txt,meta.json}. The server is killed and the process ends with os._exit.
"""
import argparse
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

import ormsgpack

HERE = Path(__file__).resolve().parent
NAMES = {"A": "Hal Turing", "B": "Dr. Ada Shannon", "N": "Narrator"}
VOICE = {"A": "hal", "B": "ada"}  # "N" (single narrator) takes --narrator-voice
# Spoken forms for acronyms the TTS would otherwise read as words. The transcript keeps the written form.
SAY = [(r"\bAUROC\b", "A U ROC"), (r"\bRLVR\b", "R L V R"), (r"\bGRPO\b", "G R P O"),
       (r"\bHotpotQA\b", "Hotpot Q A"), (r"\bGPU\b", "G P U"), (r"\bReMax\b", "Re-Max"),
       (r"\bVeriFree\b", "Veri-Free"), (r"\bKL\b", "K L"), (r"\bPPO\b", "P P O"), (r"\bDAPO\b", "Dapo"),
       (r"\bSFT\b", "S F T"), (r"\bLLMs\b", "L L Ms"), (r"\bLLM\b", "L L M"), (r"\bRL\b", "R L"),
       (r"\bINSIDE\b", "Inside"), (r"\bREINFORCE\b", "Reinforce"), (r"\bICLR\b", "I C L R"),
       (r"\bCoQA\b", "Co Q A"), (r"\bSQuAD\b", "Squad"), (r"\bNQ\b", "N Q"), (r"\bTriviaQA\b", "Trivia Q A"),
       (r"\bBADGE\b", "Badge"), (r"\bLOO\b", "leave-one-out"), (r"\bminiF2F\b", "mini F 2 F"),
       (r"\bKQuity\b", "Keck-witty"), (r"\bKQ\b", "K Q"), (r"\bLMSR\b", "L M S R"), (r"\bWPA\b", "W P A"),
       (r"\bVAEP\b", "V A E P"), (r"\bCS:GO\b", "C S Go"), (r"\bEPV\b", "E P V"), (r"\bNFL\b", "N F L"),
       (r"\bcb-54\b", "C B fifty-four"), (r"\b28[–-]3\b", "twenty-eight to three")]
GAP = 0.35  # seconds of silence between turns


DIGIT = "zero one two three four five six seven eight nine".split()


def spoken(text):
    for pat, rep in SAY:
        text = re.sub(pat, rep, text)
    # Fish drops the "point" in decimals ("0.69" came out as "zero six nine"): spell them out.
    return re.sub(r"(\d*)\.(\d+)\b", lambda m: (m.group(1) or "zero") + " point " + " ".join(DIGIT[int(c)] for c in m.group(2)), text)


def pieces(text, max_words):
    """Split a long turn at sentence ends. Fish stops a request at 1024 frames (47.55 s) and drops the rest."""
    sents = re.split(r"(?<=[.?!])\s+(?=[A-Z\"'])", text)
    total = sum(len(s.split()) for s in sents)
    if total <= max_words:
        return [text]
    target, out, cur = total / -(-total // max_words), [], []
    for s in sents:
        if cur and len(" ".join(cur + [s]).split()) > max_words or len(" ".join(cur).split()) >= target:
            out.append(" ".join(cur)); cur = []
        cur.append(s)
    return out + [" ".join(cur)]


def join_wavs(blobs, path, gap=0.2):
    frames, params = [], None
    for b in blobs:
        with wave.open(io.BytesIO(b)) as w:
            params = params or w.getparams()
            data = w.readframes(w.getnframes())
            if frames:
                frames.append(b"\0" * int(gap * params.framerate) * params.sampwidth * params.nchannels)
            frames.append(data)
    with wave.open(str(path), "wb") as w:
        w.setparams(params)
        w.writeframes(b"".join(frames))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wav_seconds(p):
    with wave.open(str(p)) as w:
        return w.getnframes() / w.getframerate()


def ts(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--fish", type=Path, default=Path.home() / "tools/fish-speech")
    ap.add_argument("--limit", type=int, default=None, help="only the first N segments (smoke test)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-words", type=int, default=80, help="split longer turns at sentence ends")
    ap.add_argument("--script", default="episode.script.json", help="script file in DIR/final")
    ap.add_argument("--stem", default="episode.fish", help="output name in DIR/final")
    ap.add_argument("--narrator-voice", default="ada", help="voices/<name>.{wav,txt} for speaker N")
    args = ap.parse_args()

    def stop(signum, _frame):  # gpuq preemption (SIGUSR1) or stop (SIGTERM): unwind so the server is killed;
        raise SystemExit(f"signal {signum}")  # finished segments stay on disk and a rerun resumes from them
    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)

    final = args.dir / "final"
    script = json.loads((final / args.script).read_text())
    if args.limit:
        script = script[: args.limit]
    seg_dir = args.dir / ("fish_segments" if args.stem == "episode.fish" else f"fish_segments_{args.stem}")
    seg_dir.mkdir(exist_ok=True)
    refs = {k: {"audio": (HERE / "voices" / f"{v}.wav").read_bytes(),
                "text": (HERE / "voices" / f"{v}.txt").read_text().strip()}
            for k, v in {**VOICE, "N": args.narrator_voice}.items()}

    port = free_port()
    ckpt = args.fish / "checkpoints/s2-pro"
    server = subprocess.Popen(
        [sys.executable, "tools/api_server.py", "--listen", f"127.0.0.1:{port}",
         "--llama-checkpoint-path", str(ckpt), "--decoder-checkpoint-path", str(ckpt / "codec.pth"),
         "--decoder-config-name", "modded_dac_vq"],
        cwd=args.fish, start_new_session=True)
    try:
        t0 = time.time()
        while True:
            if server.poll() is not None:
                raise SystemExit(f"server exited with {server.returncode}")
            try:
                if b"ok" in urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/health", timeout=5).read():
                    break
            except OSError:
                pass
            if time.time() - t0 > 900:
                raise SystemExit("server not healthy after 15 min")
            time.sleep(5)
        print(f"server up in {time.time() - t0:.0f}s", flush=True)

        t_start = time.time()
        for i, seg in enumerate(script):
            out = seg_dir / f"{i:03d}_{seg['speaker']}.wav"
            if out.exists() and out.stat().st_size > 1000:
                continue
            t, blobs = time.time(), []
            for part in pieces(seg["text"], args.max_words):
                body = {"text": spoken(part), "references": [refs[seg["speaker"]]], "format": "wav",
                        "seed": args.seed, "normalize": True, "max_new_tokens": 2048}
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/tts", data=ormsgpack.packb(body),
                                             headers={"Content-Type": "application/msgpack"})
                blobs.append(urllib.request.urlopen(req, timeout=1800).read())
            join_wavs(blobs, out.with_suffix(".tmp"))
            out.with_suffix(".tmp").rename(out)
            dur = wav_seconds(out)
            print(f"seg {i + 1}/{len(script)} {seg['speaker']} {len(seg['text'])} chars -> {dur:.1f}s audio "
                  f"in {time.time() - t:.1f}s", flush=True)
        synth_secs = time.time() - t_start
    finally:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)

    # Concatenate with a short gap, and build the SRT from the segment durations.
    wavs = [seg_dir / f"{i:03d}_{s['speaker']}.wav" for i, s in enumerate(script)]
    with wave.open(str(wavs[0])) as w:
        rate = w.getframerate()
    silence = seg_dir / "gap.wav"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"anullsrc=r={rate}:cl=mono",
                    "-t", str(GAP), str(silence)], check=True)
    lst = seg_dir / "list.txt"
    lines, srt, txt, t = [], [], [], 0.5
    for i, (w, s) in enumerate(zip(wavs, script)):
        lines += [f"file '{w.resolve()}'", f"file '{silence.resolve()}'"]
        d = wav_seconds(w)
        srt.append(f"{i + 1}\n{ts(t)} --> {ts(t + d)}\n[{NAMES[s['speaker']]}] {s['text']}\n")
        txt.append(f"{NAMES[s['speaker']]}: {s['text']}\n")
        t += d + GAP
    lst.write_text("\n".join(lines) + "\n")
    stem = args.stem + (f".first{args.limit}" if args.limit else "")
    mp3 = final / f"{stem}.mp3"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-t", "0.5", "-i",
                    f"anullsrc=r={rate}:cl=mono", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1,loudnorm=I=-16:TP=-1.5:LRA=11",
                    "-ar", "44100", "-ac", "1", "-b:a", "128k", str(mp3)], check=True)
    (final / f"{stem}.srt").write_text("\n".join(srt))
    (final / f"{stem}.txt").write_text("\n".join(txt))
    meta = {"duration": round(t, 2), "tts_model": "fishaudio/s2-pro (local)", "synth_seconds": round(synth_secs, 1),
            "voices": "zero-shot clones of the hosts from episode 9's opening turns", "seed": args.seed}
    (final / f"{stem}.meta.json").write_text(json.dumps(meta, indent=1))
    print("DONE", json.dumps(meta), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
