"""Create varied audio test inputs (different accents / speaking speeds) with gTTS.

    python -m benchmark.generate_samples

Needs an internet connection (gTTS calls Google TTS). Output: benchmark/samples/audio/<id>__<variant>.mp3
The expected transcript and summary for every file live in benchmark/samples.json.
"""
import json
import sys

from benchmark.run_benchmark import AUDIO_DIR, SAMPLES_JSON

VARIANTS = [  # (name, gTTS tld/accent, slow)
    ("us", "com", False),
    ("uk", "co.uk", False),
    ("india", "co.in", False),
    ("slow", "com", True),
]


def main() -> None:
    try:
        from gtts import gTTS
    except ImportError:
        sys.exit("gTTS missing. Run: pip install -r requirements.txt")
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    samples = json.loads(SAMPLES_JSON.read_text(encoding="utf-8"))
    for s in samples:
        for name, tld, slow in VARIANTS:
            out = AUDIO_DIR / f"{s['id']}__{name}.mp3"
            if out.exists():
                print(f"skip   {out.name}")
                continue
            try:
                gTTS(text=s["text"], lang="en", tld=tld, slow=slow).save(str(out))
                print(f"saved  {out.name}")
            except Exception as exc:
                sys.exit(f"Could not create {out.name}: {exc}\nCheck your internet connection.")
    print(f"\nDone. Now run: python -m benchmark.run_benchmark --mode audio")


if __name__ == "__main__":
    main()
