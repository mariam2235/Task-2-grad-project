#!/usr/bin/env python3
"""
Track C test: speech-to-text (STT) with faster-whisper, on YOUR recordings.

For every recording it measures
  - word error rate (WER) against the text you meant to say,
  - how long the transcription takes,
then appends ONE row to results_table.csv (WER Arabic / English / noisy, latency,
RAM, CPU).

Setup (once, on your own computer):
  pip install faster-whisper          # optional: pip install psutil  (for RAM/CPU numbers)

Steps:
  1) python run_stt_test.py --make-template      # builds stt_set.csv from test_set.csv
  2) Record each command with your voice and save it in the folder "recordings":
        recordings/T01.wav, recordings/T02.wav, ...      (m4a/mp3 also work)
     Noisy version (optional): recordings/T01_noisy.wav  (same sentence, noisy room)
  3) python run_stt_test.py --model small --candidate "faster-whisper small"
     Try other models: tiny, base, small, medium (bigger = more accurate but slower).

Only the recordings that exist are tested; missing files are skipped.
This tests the STT step only. The language model (Track B) and speech output
(TTS) are separate; the 2-second limit is for ALL of them together.
"""
import argparse
import csv
import math
import os
import re
import sys
import time

AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".flac", ".aac", ".opus", ".webm")
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
AR_MARKS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭـ]")  # diacritics + tatweel

RESULT_HEADER = ["Track", "Candidate", "Link/Version", "Offline (Y/N)", "Status accuracy %", "Command accuracy %",
                 "Unsafe rejected %", "E-stop bypass (pass/fail)", "WER Arabic %", "WER English %", "WER noisy %",
                 "Latency avg (s)", "Latency P95 (s)", "CPU %", "RAM (GB)", "Model size (GB)", "Cost",
                 "Failures in 10 min", "Notes"]


def normalize(text):
    """Make reference and transcript comparable: lowercase, no punctuation,
    no Arabic diacritics, unified alef/ya/ta-marbuta, ASCII digits."""
    text = text.lower().translate(ARABIC_DIGITS)
    text = AR_MARKS.sub("", text)
    text = re.sub("[أإآٱ]", "ا", text).replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def word_edits(ref, hyp):
    """Minimum number of word substitutions/insertions/deletions (Levenshtein)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def pct(edits, words):
    return round(100.0 * edits / words, 1) if words else ""


def p95(values):
    if not values:
        return ""
    v = sorted(values)
    return round(v[math.ceil(0.95 * len(v)) - 1], 3)


def find_audio(audio_dir, stem_or_file):
    direct = os.path.join(audio_dir, stem_or_file)
    if os.path.isfile(direct):
        return direct
    stem = os.path.splitext(stem_or_file)[0].lower()
    try:
        names = sorted(os.listdir(audio_dir))
    except OSError:
        return None
    # accepts T01.m4a, T01.wav and also double extensions like T01.m4a.mp4
    for n in names:
        low = n.lower()
        if low.startswith(stem + ".") and low.endswith(AUDIO_EXTS):
            return os.path.join(audio_dir, n)
    return None


def make_template(test_set, out):
    with open(test_set, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "file", "language", "noisy", "reference"])
        for r in rows:
            w.writerow([r["id"], r["id"] + ".wav", r["language"], "n", r["text"]])
    print(f"Created {out} with {len(rows)} rows (reference = the sentence you should say).")
    print("Now record the sentences into the 'recordings' folder as T01.wav, T02.wav, ...")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make-template", action="store_true", help="create stt_set.csv from test_set.csv and exit")
    ap.add_argument("--test-set", default="test_set.csv")
    ap.add_argument("--stt-set", default="stt_set.csv")
    ap.add_argument("--audio-dir", default="recordings")
    ap.add_argument("--model", default="small", help="tiny / base / small / medium / large-v3 or a folder path")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--compute-type", default="int8", help="int8 is the fastest on CPU")
    ap.add_argument("--beam-size", type=int, default=1, help="1 = fastest, 5 = more accurate")
    ap.add_argument("--mixed-lang", choices=["auto", "ar", "en"], default="auto",
                    help="language hint for sentences mixing Arabic and English")
    ap.add_argument("--initial-prompt", default=None,
                    help="a short list of the words the wheelchair knows (battery, mode, emergency stop...) "
                         "to bias the recognition. Use VOCABULARY only, not your exact test sentences.")
    ap.add_argument("--noisy-suffix", default="_noisy", help="noisy file = <id><suffix>.wav")
    ap.add_argument("--no-warmup", action="store_true", help="skip the untimed first run")
    ap.add_argument("--limit", type=int, help="only test the first N sentences")
    ap.add_argument("--candidate", help="name for the results table")
    ap.add_argument("--track", default="C")
    ap.add_argument("--results", default="results_table.csv")
    ap.add_argument("--details-out", help="details CSV path")
    args = ap.parse_args()

    if args.make_template:
        make_template(args.test_set, args.stt_set)
        return

    with open(args.stt_set, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[:args.limit]

    items = []  # (id, path, language, noisy, reference)
    missing = 0
    for r in rows:
        ref = (r.get("reference") or "").strip()
        if not ref:
            continue
        quiet = find_audio(args.audio_dir, r["file"])
        if quiet:
            items.append((r["id"], quiet, r["language"], (r.get("noisy") or "n").lower(), ref))
        else:
            missing += 1
        stem = os.path.splitext(r["file"])[0]
        noisy = find_audio(args.audio_dir, stem + args.noisy_suffix)
        if noisy:
            items.append((r["id"] + "n", noisy, r["language"], "y", ref))
    if not items:
        sys.exit(f"No recordings found in '{args.audio_dir}'. Record some first (see --help), "
                 f"named like T01.wav.")
    print(f"{len(items)} recordings found ({missing} sentences without a recording are skipped).")

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("faster-whisper is not installed. Run:  pip install faster-whisper")
    try:
        import psutil
        proc = psutil.Process()
    except ImportError:
        psutil = proc = None

    print(f"Loading model '{args.model}' ({args.device}, {args.compute_type}) ... first time it downloads.")
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)

    def lang_for(language):
        if language == "ar":
            return "ar"
        if language == "en":
            return "en"
        return None if args.mixed_lang == "auto" else args.mixed_lang

    def transcribe(path, language):
        t0 = time.perf_counter()
        kwargs = {"language": lang_for(language), "beam_size": args.beam_size}
        if args.initial_prompt:
            kwargs["initial_prompt"] = args.initial_prompt
        segments, info = model.transcribe(path, **kwargs)
        text = " ".join(s.text.strip() for s in segments)
        return text, time.perf_counter() - t0, float(getattr(info, "duration", 0) or 0)

    if not args.no_warmup:
        transcribe(items[0][1], items[0][2])   # untimed: loads/optimises the model

    cpu0 = sum(proc.cpu_times()[:2]) if proc else 0
    wall0 = time.perf_counter()
    details, secs, totals = [], [], {}
    audio_total = 0.0
    for (iid, path, language, noisy, ref) in items:
        hyp, dt, dur = transcribe(path, language)
        r_tokens, h_tokens = normalize(ref).split(), normalize(hyp).split()
        edits = word_edits(r_tokens, h_tokens)
        secs.append(dt)
        audio_total += dur
        group = ("noisy" if noisy == "y" else language)
        for g in {group, "all", ("noisy" if noisy == "y" else None)} - {None}:
            e, w = totals.get(g, (0, 0))
            totals[g] = (e + edits, w + len(r_tokens))
        details.append([iid, os.path.basename(path), language, noisy, ref, hyp, pct(edits, len(r_tokens)),
                        edits, len(r_tokens), round(dt, 3), round(dur, 2)])
        print(f"{iid:6} {language:5} noisy={noisy} WER={pct(edits, len(r_tokens))}% {dt:.2f}s")
    wall = time.perf_counter() - wall0
    cpu_pct = round((sum(proc.cpu_times()[:2]) - cpu0) / wall * 100, 0) if proc and wall else ""
    ram_gb = round(proc.memory_info().rss / 1e9, 2) if proc else ""

    name = args.candidate or f"faster-whisper {args.model} (STT)"
    out_path = args.details_out or "stt_details_" + re.sub(r"[^A-Za-z0-9_.-]+", "_", name) + ".csv"
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "file", "language", "noisy", "reference", "transcript", "wer_percent",
                    "edits", "ref_words", "seconds", "audio_seconds"])
        w.writerows(details)

    def wer(g):
        e, w_ = totals.get(g, (0, 0))
        return pct(e, w_)

    rtf = round(sum(secs) / audio_total, 2) if audio_total else ""
    res = {
        "Track": args.track, "Candidate": name, "Link/Version": f"faster-whisper / {args.model}",
        "Offline (Y/N)": "Y",
        "WER Arabic %": wer("ar"), "WER English %": wer("en"), "WER noisy %": wer("noisy"),
        "Latency avg (s)": round(sum(secs) / len(secs), 3), "Latency P95 (s)": p95(secs),
        "CPU %": cpu_pct, "RAM (GB)": ram_gb, "Cost": "Free (open source)",
        "Notes": f"STT only (no LLM/TTS); {len(items)} recordings; WER mixed={wer('mixed')}%, overall={wer('all')}%; "
                 f"device={args.device}, {args.compute_type}, beam={args.beam_size}"
                 f"{', initial_prompt used' if args.initial_prompt else ''}; "
                 f"transcribe time / audio time={rtf}; "
                 f"WER Arabic/English use quiet recordings only; model size: check the Hugging Face cache folder; "
                 f"details in {out_path}",
    }
    header = RESULT_HEADER
    new_file = not os.path.exists(args.results)
    needs_newline = False
    if not new_file:
        with open(args.results, encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f))
        with open(args.results, "rb") as f:
            data = f.read()
        needs_newline = len(data) > 0 and not data.endswith((b"\n", b"\r"))
    with open(args.results, "a", encoding="utf-8-sig" if new_file else "utf-8", newline="") as f:
        if needs_newline:
            f.write("\r\n")
        w = csv.writer(f)
        if new_file:
            w.writerow(header)
        w.writerow([res.get(h, "") for h in header])

    print("\n=== Summary ===")
    for k, v in res.items():
        print(f"{k}: {v}")
    print(f"Details saved to {out_path}; row added to {args.results}")


if __name__ == "__main__":
    main()
