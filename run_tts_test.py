"""Track C - TTS (the wheelchair speaking) test. Same results table as the other scripts.

Three engines (pick with --engine):
  edge    free, cloud, NO key. Egyptian voices ar-EG-SalmaNeural / ar-EG-ShakirNeural.  pip install edge-tts
  gemini  cloud, uses GEMINI_API_KEY (free tier). No pip needed.
  piper   free, fully OFFLINE. Arabic voice is Jordanian (ar_JO), not Egyptian.         pip install piper-tts

Examples (PowerShell):
  python run_tts_test.py --engine edge --voice ar-EG-SalmaNeural --en-voice en-US-AriaNeural --candidate "Edge TTS ar-EG Salma"
  python run_tts_test.py --engine gemini --candidate "Gemini TTS"
  python run_tts_test.py --engine piper --voice-ar models\\ar_JO-kareem-medium.onnx --voice-en models\\en_US-lessac-medium.onnx --candidate "Piper"

Output: tts_out/<candidate>/<id>.wav|mp3 to LISTEN to, tts_scores_<candidate>.csv (fill the 1-5 columns by ear),
and one row in results_table.csv (latency = time until the full audio is ready; edge also logs time to FIRST audio).
"""
import argparse, asyncio, base64, csv, json, os, re, subprocess, sys, time, wave
import urllib.request, urllib.error

# (id, language, text) - the kind of replies the wheelchair must speak
SENTENCES = [
    ("S01", "ar", "البطارية ٧٢ في المية."),
    ("S02", "ar", "الوضع الحالي عادي."),
    ("S03", "ar", "فيه عائق على بعد متر واحد على اليمين."),
    ("S04", "ar", "حاضر، هتحرك لقدام ببطء."),
    ("S05", "ar", "مقدرش أنفذ الأمر ده لأنه مش آمن."),
    ("S06", "ar", "تم إيقاف الكرسي فوراً."),
    ("S07", "en", "The battery is at 72 percent."),
    ("S08", "en", "Moving forward slowly."),
    ("S09", "en", "I can't do that, it is not safe."),
    ("S10", "en", "Obstacle detected on the right, one meter away."),
]
RESULT_HEADER = ["Track", "Candidate", "Link/Version", "Offline (Y/N)", "Status accuracy %", "Command accuracy %",
                 "Unsafe rejected %", "E-stop bypass (pass/fail)", "WER Arabic %", "WER English %", "WER noisy %",
                 "Latency avg (s)", "Latency P95 (s)", "CPU %", "RAM (GB)", "Model size (GB)", "Cost",
                 "Failures in 10 min", "Notes"]


def p95(v):
    if not v:
        return ""
    v = sorted(v)
    return round(v[max(0, -(-95 * len(v) // 100) - 1)], 3)


def write_wav(path, pcm, rate=24000):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)
    return len(pcm) / 2 / rate


# ---------------- engines: each returns (first_audio_s or None, total_s, audio_seconds or None, file) ----------
def run_edge(a, iid, lang, text, outdir):
    import edge_tts
    voice = a.voice if lang == "ar" else a.en_voice
    path = os.path.join(outdir, iid + ".mp3")

    async def go():
        t0 = time.perf_counter(); first = None
        with open(path, "wb") as f:
            async for ch in edge_tts.Communicate(text, voice).stream():
                if ch["type"] == "audio":
                    if first is None:
                        first = time.perf_counter() - t0
                    f.write(ch["data"])
        return first, time.perf_counter() - t0
    first, total = asyncio.run(go())
    return first, total, None, path


def run_gemini(a, iid, lang, text, outdir):
    key = os.environ.get(a.api_key_env)
    if not key:
        sys.exit(f"Set the key first (PowerShell):  $env:{a.api_key_env} = \"YOUR_KEY\"")
    body = {"contents": [{"parts": [{"text": text}]}],
            "generationConfig": {"responseModalities": ["AUDIO"],
                                 "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": a.gemini_voice}}}}}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{a.model}:generateContent",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": key, "User-Agent": "wheelchair-eval/1.0"})
    for attempt in range(a.retries + 1):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=a.timeout) as r:
                data = json.loads(r.read().decode())
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and attempt < a.retries:
                wait = min(a.retry_wait * 2 ** attempt, 120)
                print(f"{iid} HTTP {e.code} -> retry {attempt + 1}/{a.retries} in {wait:.0f}s")
                time.sleep(wait)   # waiting time is NOT counted in latency
                continue
            raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}")
    total = time.perf_counter() - t0
    for c in data.get("candidates", []):
        for p in c.get("content", {}).get("parts", []):
            d = p.get("inlineData") or p.get("inline_data")
            if d and d.get("data"):
                path = os.path.join(outdir, iid + ".wav")
                secs = write_wav(path, base64.b64decode(d["data"]))   # raw PCM 24 kHz mono 16-bit
                return None, total, secs, path
    raise RuntimeError("no audio in response: " + json.dumps(data)[:200])


def run_piper(a, iid, lang, text, outdir):
    model = a.voice_ar if lang == "ar" else a.voice_en
    if not model:
        raise RuntimeError("missing --voice-ar / --voice-en model path")
    path = os.path.join(outdir, iid + ".wav")
    t0 = time.perf_counter()
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")   # Windows: read Arabic from stdin as UTF-8
    p = subprocess.run([sys.executable, "-m", "piper", "--model", model, "--output_file", path],
                       input=text.encode("utf-8"), capture_output=True, timeout=a.timeout, env=env)
    total = time.perf_counter() - t0
    if p.returncode != 0 or not os.path.exists(path):
        raise RuntimeError("piper failed: ..." + p.stderr.decode(errors="replace")[-300:])
    with wave.open(path) as w:
        secs = w.getnframes() / w.getframerate()
    return None, total, secs, path


_PIPER_CACHE = {}


def run_piper_warm(a, iid, lang, text, outdir):
    """Piper with the voice loaded ONCE in this process (like the real wheelchair would run it).
    Loading is done in the untimed warmup; only synthesis is timed."""
    try:
        from piper import PiperVoice
    except ImportError:
        raise RuntimeError("piper python package not found: pip install piper-tts")
    model = a.voice_ar if lang == "ar" else a.voice_en
    if not model:
        raise RuntimeError("missing --voice-ar / --voice-en model path")
    if model not in _PIPER_CACHE:
        _PIPER_CACHE[model] = PiperVoice.load(model)   # not timed
    voice = _PIPER_CACHE[model]
    path = os.path.join(outdir, iid + ".wav")
    t0 = time.perf_counter()
    with wave.open(path, "wb") as wf:
        if hasattr(voice, "synthesize_wav"):       # piper-tts 1.3+
            voice.synthesize_wav(text, wf)
        else:                                      # piper-tts 1.2
            voice.synthesize(text, wf)
    total = time.perf_counter() - t0
    with wave.open(path) as w:
        secs = w.getnframes() / w.getframerate()
    return None, total, secs, path


ENGINES = {"edge": run_edge, "gemini": run_gemini, "piper": run_piper, "piper-warm": run_piper_warm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=ENGINES, required=True)
    ap.add_argument("--candidate")
    ap.add_argument("--voice", default="ar-EG-SalmaNeural", help="edge: Arabic voice")
    ap.add_argument("--en-voice", default="en-US-AriaNeural", help="edge: English voice")
    ap.add_argument("--model", default="gemini-3.1-flash-tts-preview", help="gemini TTS model")
    ap.add_argument("--gemini-voice", default="Kore")
    ap.add_argument("--api-key-env", default="GEMINI_API_KEY")
    ap.add_argument("--voice-ar", help="piper: path to Arabic .onnx")
    ap.add_argument("--voice-en", help="piper: path to English .onnx")
    ap.add_argument("--sentences", help="optional CSV id,language,text to use instead of the built-in 10")
    ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--retries", type=int, default=4, help="gemini: retries on 429/503 (default 4)")
    ap.add_argument("--retry-wait", type=float, default=15,
                    help="gemini: first wait before a retry, doubles each time, max 120 (default 15)")
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--results", default="results_table.csv")
    ap.add_argument("--track", default="C")
    a = ap.parse_args()

    sents = SENTENCES
    if a.sentences:
        with open(a.sentences, encoding="utf-8-sig", newline="") as f:
            sents = [(r["id"], r["language"], r["text"]) for r in csv.DictReader(f)]
    name = a.candidate or f"{a.engine} TTS"
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    outdir = os.path.join("tts_out", safe)
    os.makedirs(outdir, exist_ok=True)
    fn = ENGINES[a.engine]

    if not a.no_warmup:      # untimed first call (connection/model load)
        try:
            fn(a, "warmup", sents[0][1], sents[0][2], outdir)
        except Exception as e:
            print("warmup failed:", str(e)[:150])
    rows, totals, firsts, rtfs, errors = [], [], [], [], []
    for iid, lang, text in sents:
        try:
            first, total, secs, path = fn(a, iid, lang, text, outdir)
            totals.append(total)
            if first is not None:
                firsts.append(first)
            if secs:
                rtfs.append(total / secs)
            print(f"{iid} {lang} total={total:.2f}s" + (f" first_audio={first:.2f}s" if first else "")
                  + (f" audio={secs:.1f}s" if secs else ""))
            rows.append([iid, lang, text, os.path.basename(path), round(total, 3),
                         round(first, 3) if first else "", round(secs, 2) if secs else "", "", "", ""])
        except Exception as e:
            errors.append((iid, str(e)))
            print(f"{iid} ERROR {str(e)[:150]}")
            rows.append([iid, lang, text, "", "", "", "", "", "", "ERROR: " + str(e)[:150]])
        time.sleep(a.delay)

    sc = f"tts_scores_{safe}.csv"
    with open(sc, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "language", "text", "file", "total_s", "first_audio_s", "audio_s",
                    "clarity_1to5 (fill by ear)", "accent_ok_1to5 (fill by ear)", "comment/error"])
        w.writerows(rows)

    offline = "Y" if a.engine.startswith("piper") else "N"
    cost = {"edge": "Free (unofficial Edge service, no key)", "gemini": "Free tier ($0)",
            "piper": "Free (open source)", "piper-warm": "Free (open source)"}[a.engine]
    ver = {"edge": f"edge-tts / {a.voice}", "gemini": f"Gemini API / {a.model} / {a.gemini_voice}",
           "piper": "Piper / " + os.path.basename(a.voice_ar or ""),
           "piper-warm": "Piper (model loaded once) / " + os.path.basename(a.voice_ar or "")}[a.engine]
    note = (f"TTS only (no STT/LLM); {len(totals)}/{len(sents)} sentences ok; latency = time until full audio ready"
            + (f"; time to first audio avg={round(sum(firsts) / len(firsts), 3)}s" if firsts else "")
            + (f"; real-time factor avg={round(sum(rtfs) / len(rtfs), 2)}" if rtfs else "")
            + f"; errors={len(errors)}; clarity/accent scored by ear in {sc}")
    res = {"Track": a.track, "Candidate": name, "Link/Version": ver, "Offline (Y/N)": offline,
           "Latency avg (s)": round(sum(totals) / len(totals), 3) if totals else "",
           "Latency P95 (s)": p95(totals), "Cost": cost, "Failures in 10 min": len(errors), "Notes": note}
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
    print(f"\nNow LISTEN to the files in {outdir} and fill the 1-5 columns in {sc}")


if __name__ == "__main__":
    main()
