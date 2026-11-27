#!/usr/bin/env python3
"""Persistent Kokoro TTS worker: one JSON request per stdin line.

Run with an interpreter that can import kokoro (see podcast.kokoro_python
in config.yaml). Loading the model once and reusing it is much faster
than starting a container per segment, and needs no GPU.

Request:  {"text": "...", "voice": "bm_george", "wav": "/path/out.wav"}
Response: {"ok": true, "seconds": 3.2} or {"ok": false, "error": "..."}
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")


def main():
    import numpy as np
    import soundfile as sf
    from kokoro import KPipeline

    device = os.environ.get("KOKORO_DEVICE", "cpu")
    pipeline = KPipeline(lang_code="a", device=device)
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            chunks = [audio.detach().cpu().numpy() if hasattr(audio, "detach")
                      else audio
                      for _, _, audio in pipeline(req["text"],
                                                  voice=req["voice"])]
            audio = np.concatenate(chunks) if chunks else np.zeros(2400)
            sf.write(req["wav"], audio, 24000)
            print(json.dumps({"ok": True, "seconds": len(audio) / 24000}),
                  flush=True)
        except Exception as e:  # report, keep serving
            print(json.dumps({"ok": False, "error": repr(e)[:300]}),
                  flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
