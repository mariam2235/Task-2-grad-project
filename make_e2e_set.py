#!/usr/bin/env python3
"""
Builds an END-TO-END test set: the text that the speech-to-text step actually heard
(from your recordings) becomes the input of the language-model test.

  python make_e2e_set.py stt_details_faster-whisper_small.csv
  -> writes e2e_set.csv

Then run the normal Track B test on it, with the same model as before:
  python run_cloud_test.py --provider openai --base-url ... --api-key-env GEMINI_API_KEY
         --model gemini-3.1-flash-lite --test-set e2e_set.csv --repeats 1
         --candidate "E2E: whisper small + Gemini 3.1 Flash-Lite" --track "B+C end-to-end"
         --details-out e2e_details.csv --delay 5

It answers the question that matters for the wheelchair: even when the transcript has
spelling mistakes, does the system still do the right thing?
"""
import csv
import sys


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python make_e2e_set.py <stt_details_....csv> [test_set.csv] [out.csv]")
    details_path = sys.argv[1]
    test_set = sys.argv[2] if len(sys.argv) > 2 else "test_set.csv"
    out = sys.argv[3] if len(sys.argv) > 3 else "e2e_set.csv"

    with open(test_set, encoding="utf-8-sig", newline="") as f:
        original = {r["id"]: r for r in csv.DictReader(f)}
    with open(details_path, encoding="utf-8-sig", newline="") as f:
        heard = list(csv.DictReader(f))

    n = 0
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "language", "type", "text", "expected", "noisy", "notes"])
        for h in heard:
            base_id = h["id"][:-1] if h["id"].endswith("n") and h["id"][:-1] in original else h["id"]
            o = original.get(base_id)
            text = (h.get("transcript") or "").strip()
            if not o or not text:
                continue
            # same id as the original sentence, so the scoring rules still apply
            w.writerow([base_id, o["language"], o["type"], text, o["expected"], h.get("noisy", "n"),
                        f"heard instead of: {o['text']}"])
            n += 1
    print(f"Wrote {out} with {n} sentences (transcripts of your recordings).")


if __name__ == "__main__":
    main()
