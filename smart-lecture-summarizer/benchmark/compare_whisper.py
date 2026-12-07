"""Compare Whisper model sizes on the benchmark audio: accuracy (WER) vs speed.

    python -m benchmark.generate_samples                      # once, makes audio (needs internet)
    python -m benchmark.compare_whisper --models tiny base    # add 'small' for a bigger comparison

Each model is downloaded the first time it is used (tiny ~75 MB, base ~150 MB, small ~480 MB).
"""
import argparse
import csv
import time
from datetime import datetime

from benchmark.metrics import wer
from benchmark.run_benchmark import AUDIO_DIR, AUDIO_EXT, RESULTS_DIR, load_samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["tiny", "base"])
    args = parser.parse_args()

    samples = load_samples()
    files = sorted(p for p in AUDIO_DIR.glob("*") if p.suffix.lower() in AUDIO_EXT)
    if not files:
        raise SystemExit("No audio found. Run first: python -m benchmark.generate_samples")
    from faster_whisper import WhisperModel

    rows = []
    for size in args.models:
        print(f"\nLoading Whisper '{size}' ...")
        model = WhisperModel(size, device="cpu", compute_type="int8")
        for p in files:
            sid, _, variant = p.stem.partition("__")
            if sid not in samples:
                continue
            t0 = time.perf_counter()
            segments, info = model.transcribe(str(p), beam_size=5, vad_filter=True)
            text = " ".join(s.text.strip() for s in segments)
            took = time.perf_counter() - t0
            rows.append({"model": size, "sample": sid, "variant": variant,
                         "wer": round(wer(samples[sid]["text"], text), 4),
                         "seconds": round(took, 2), "audio_sec": round(info.duration, 1)})
            print(f"  {size:<7}{sid:<19}{variant:<8} WER {rows[-1]['wer']:.3f}  {took:5.1f}s")

    print(f"\n{'model':<8}{'avg WER':>9}{'avg sec':>9}{'speed x':>9}")
    for size in args.models:
        r = [x for x in rows if x["model"] == size]
        if r:
            print(f"{size:<8}{sum(x['wer'] for x in r)/len(r):>9.3f}{sum(x['seconds'] for x in r)/len(r):>9.1f}"
                  f"{sum(x['audio_sec'] for x in r)/max(1e-9, sum(x['seconds'] for x in r)):>9.1f}")
    print("\nWER by accent/speed variant:")
    for v in dict.fromkeys(x["variant"] for x in rows):
        cells = []
        for size in args.models:
            r = [x["wer"] for x in rows if x["model"] == size and x["variant"] == v]
            cells.append(f"{size}={sum(r)/len(r):.3f}" if r else f"{size}=n/a")
        print(f"  {v:<8}" + "  ".join(cells))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"whisper_compare_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nCSV saved to: {out}  (speed x = seconds of audio processed per second)")


if __name__ == "__main__":
    main()
