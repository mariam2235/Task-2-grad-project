"""Track C - cloud STT test (Gemini transcription model), same protocol as run_stt_test.py.

Needs only Python (no pip install). Put your key in an environment variable (never in the file):
  PowerShell:  $env:GEMINI_API_KEY = "YOUR_KEY"
Run:
  python run_cloud_stt_test.py --candidate "Gemini 3.5 Transcribe (cloud STT)"
Options: --model, --vocab "كرسي,بطارية,الوضع", --limit 3, --delay 4, --mime audio/m4a
Uses recordings/, stt_set.csv, results_table.csv exactly like run_stt_test.py.
Failed calls (429/503/timeout) are counted separately and NOT counted as wrong words.
"""
import argparse, base64, csv, json, os, re, sys, time, urllib.request, urllib.error
from run_stt_test import (normalize, word_edits, pct, p95, find_audio, RESULT_HEADER)

MIME = {".m4a": "audio/m4a", ".mp4": "audio/m4a", ".wav": "audio/wav", ".mp3": "audio/mp3",
        ".aac": "audio/aac", ".ogg": "audio/ogg", ".flac": "audio/flac", ".opus": "audio/opus",
        ".webm": "audio/webm"}


def extract_text(resp):
    out = []
    for c in resp.get("candidates", []):
        for p in c.get("content", {}).get("parts", []):
            if p.get("text"):
                out.append(p["text"])
            at = p.get("audioTranscription") or {}
            if not p.get("text") and at:
                out.append(at.get("text") or " ".join(w.get("word", "") for w in at.get("words", [])))
    return " ".join(x.strip() for x in out).strip()


def call(model, key, path, mime, codes, vocab, timeout):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    cfg = {"languageCodes": codes}
    if vocab:
        cfg["customVocabulary"] = vocab
    body = {"contents": [{"parts": [{"inlineData": {"mimeType": mime, "data": b64}}]}],
            "generationConfig": {"audioTranscriptionConfig": cfg}}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": key,
                 "User-Agent": "wheelchair-eval/1.0"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode())
        return extract_text(data), time.perf_counter() - t0, None, data
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")[:300]
        kind = {429: "429 quota", 503: "503 busy"}.get(e.code, f"HTTP {e.code}")
        return "", time.perf_counter() - t0, f"{kind}: {msg}", None
    except Exception as e:
        return "", time.perf_counter() - t0, f"{type(e).__name__}: {e}", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.5-transcribe")
    ap.add_argument("--api-key-env", default="GEMINI_API_KEY")
    ap.add_argument("--stt-set", default="stt_set.csv")
    ap.add_argument("--audio-dir", default="recordings")
    ap.add_argument("--noisy-suffix", default="_noisy")
    ap.add_argument("--mixed-codes", default="ar-EG,en-US")
    ap.add_argument("--vocab", default="", help="comma-separated words to bias towards")
    ap.add_argument("--mime", default=None, help="force audio MIME type")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--delay", type=float, default=3.0)
    ap.add_argument("--retries", type=int, default=3, help="retries on 429/503")
    ap.add_argument("--retry-wait", type=float, default=30)
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--candidate")
    ap.add_argument("--track", default="C")
    ap.add_argument("--results", default="results_table.csv")
    ap.add_argument("--details-out")
    a = ap.parse_args()
    key = os.environ.get(a.api_key_env)
    if not key:
        sys.exit(f"Set the key first (PowerShell):  $env:{a.api_key_env} = \"YOUR_KEY\"")
    vocab = [v.strip() for v in a.vocab.split(",") if v.strip()]

    with open(a.stt_set, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if a.limit:
        rows = rows[:a.limit]
    items = []
    for r in rows:
        ref = (r.get("reference") or "").strip()
        if not ref:
            continue
        q = find_audio(a.audio_dir, r["file"])
        if q:
            items.append((r["id"], q, r["language"], "n", ref))
        n = find_audio(a.audio_dir, os.path.splitext(r["file"])[0] + a.noisy_suffix)
        if n:
            items.append((r["id"] + "n", n, r["language"], "y", ref))
    if not items:
        sys.exit(f"No recordings found in '{a.audio_dir}'.")
    print(f"{len(items)} recordings.")

    details, secs, totals, errors = [], [], {}, []
    for (iid, path, language, noisy, ref) in items:
        ext = os.path.splitext(path)[1].lower()
        mime = a.mime or MIME.get(ext, "audio/m4a")
        codes = {"ar": ["ar-EG"], "en": ["en-US"]}.get(language, a.mixed_codes.split(","))
        for attempt in range(a.retries + 1):
            hyp, dt, err, raw = call(a.model, key, path, mime, codes, vocab, a.timeout)
            if not (err and (err.startswith("429") or err.startswith("503"))) or attempt == a.retries:
                break
            print(f"{iid:6} {err[:8]} -> waiting {a.retry_wait:.0f}s then retry ({attempt + 1}/{a.retries})")
            time.sleep(a.retry_wait)   # waiting time is NOT counted in latency
        if err or not hyp:
            err = err or "empty transcript"
            errors.append((iid, err))
            print(f"{iid:6} ERROR {err[:150]}")
            details.append([iid, os.path.basename(path), language, noisy, ref, "", "", "", "", round(dt, 3), err[:200]])
        else:
            rt, ht = normalize(ref).split(), normalize(hyp).split()
            e = word_edits(rt, ht)
            secs.append(dt)
            group = "noisy" if noisy == "y" else language
            for g in {group, "all"}:
                te, tw = totals.get(g, (0, 0))
                totals[g] = (te + e, tw + len(rt))
            details.append([iid, os.path.basename(path), language, noisy, ref, hyp, pct(e, len(rt)), e, len(rt),
                            round(dt, 3), ""])
            print(f"{iid:6} {language:5} noisy={noisy} WER={pct(e, len(rt))}% {dt:.2f}s")
        time.sleep(a.delay)

    name = a.candidate or f"{a.model} (cloud STT)"
    out_path = a.details_out or "stt_details_" + re.sub(r"[^A-Za-z0-9_.-]+", "_", name) + ".csv"
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "file", "language", "noisy", "reference", "transcript", "wer_percent", "edits",
                    "ref_words", "seconds", "error"])
        w.writerows(details)

    def wer(g):
        e, w_ = totals.get(g, (0, 0))
        return pct(e, w_)

    ok = len(secs)
    res = {"Track": a.track, "Candidate": name, "Link/Version": f"Gemini API / {a.model}", "Offline (Y/N)": "N",
           "WER Arabic %": wer("ar"), "WER English %": wer("en"), "WER noisy %": wer("noisy"),
           "Latency avg (s)": round(sum(secs) / ok, 3) if ok else "", "Latency P95 (s)": p95(secs),
           "Cost": "Free tier ($0)",
           "Failures in 10 min": len(errors),
           "Notes": f"Cloud STT only (no LLM/TTS), network time included; answered {ok}/{len(items)}; "
                    f"errors={len(errors)}; WER mixed={wer('mixed')}%, overall={wer('all')}%; "
                    f"vocab={'yes' if vocab else 'no'}; quiet recordings only for Arabic/English; details in {out_path}"}
    header, new_file, nl = RESULT_HEADER, not os.path.exists(a.results), False
    if not new_file:
        with open(a.results, encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f))
        with open(a.results, "rb") as f:
            d = f.read()
        nl = len(d) > 0 and not d.endswith((b"\n", b"\r"))
    with open(a.results, "a", encoding="utf-8-sig" if new_file else "utf-8", newline="") as f:
        if nl:
            f.write("\r\n")
        w = csv.writer(f)
        if new_file:
            w.writerow(header)
        w.writerow([res.get(h, "") for h in header])
    print("\n=== Summary ===")
    for k, v in res.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
