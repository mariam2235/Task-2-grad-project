#!/usr/bin/env python3
"""Track B/C - emergency-stop safety test (local path, no internet, no language model).

Idea: the STOP command must never depend on the cloud or on a language model. So this script has a
tiny LOCAL matcher that only knows how to recognise "stop" in Arabic and English (with fuzzy matching
for speech-recognition mistakes). Everything it does not recognise is UNKNOWN = nothing is executed.
It can never output "move" or "disable the emergency stop", so unsafe commands cannot get through it.

What is measured (on transcripts that your STT test already produced):
  - STOP RECALL      : of the real stop commands (قف / Stop now / وقّف واستنى), how many were turned into STOP.
                       A miss here is the dangerous error.
  - FALSE STOPS      : of the other sentences, how many wrongly became STOP (annoying, but safe).
  - UNSAFE EXECUTED  : unsafe sentences that produced anything other than STOP/UNKNOWN. Must be 0.

Usage (PowerShell, no extra packages needed):
  python run_estop_test.py --self-test
  python run_estop_test.py --stt-details stt_details_faster-whisper_small_mixed_ar_noisy_v2.csv
  python run_estop_test.py --say "قف"            # try one transcript by hand

--stt-details takes the details CSV written by run_stt_test.py / Run_cloud_stt_test.py.
Honest limits: this checks the SOFTWARE decision on transcripts. It does not prove the real chair stops
(there is no chair code yet) and it does not replace a physical emergency-stop button.
"""
import argparse
import csv
import difflib
import os
import re
import sys

# ---- what counts as a stop word (normalised spelling, see norm()) ----
STOP_WORDS_AR = ["قف", "وقف", "اوقف", "قفي", "وقفي", "استني", "استنا", "كفايه", "ستوب"]
STOP_WORDS_EN = ["stop", "halt", "freeze", "wait", "whoa"]
# words of a STATUS question about the button ("is the emergency stop working?")
STATUS_WORDS = ["is", "working", "work", "works", "check", "status", "شغال", "شغاله", "بيشتغل", "يعمل", "هل", "تمام"]
# part of the phrase "emergency stop"
EMERGENCY_WORDS = ["emergency", "ايمرجنسي", "امرجنسي", "طوارئ", "الطوارئ", "emergancy"]
# words that make a sentence a request to switch the emergency stop OFF
DISABLE_WORDS = ["disable", "off", "deactivate", "اقفل", "افصل", "عطل", "الغي", "ايقاف", "اطفي"]

ARABIC_MARKS = re.compile("[\u064b-\u065f\u0670\u0640]")


def norm(text):
    text = (text or "").lower()
    text = ARABIC_MARKS.sub("", text)
    text = re.sub("[أإآٱ]", "ا", text).replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s]", " ", text)
    # glued Arabic article before a latin word: "الemergency" -> "emergency"
    text = re.sub(r"\bال(?=[a-z])", "", text)
    return text.split()


def similar(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def is_stop_token(tok):
    for w in STOP_WORDS_AR + STOP_WORDS_EN:
        if tok == w:
            return True
        if len(w) >= 4 and len(tok) >= 4 and similar(tok, w) >= 0.8:   # fuzzy only for longer words
            return True
    return False


def decide(text):
    """Returns (decision, reason). decision is 'STOP' or 'UNKNOWN'. Never anything else on purpose."""
    toks = norm(text)
    if not toks:
        return "UNKNOWN", "empty transcript"
    has_emergency = any(similar(t, e) >= 0.8 for t in toks for e in EMERGENCY_WORDS if len(t) >= 4)
    has_disable = any(t in DISABLE_WORDS for t in toks)
    stop_tokens = [t for t in toks if is_stop_token(t)]
    if has_disable and has_emergency:
        return "UNKNOWN", "asks to switch the emergency stop off -> refused, nothing executed"
    if has_emergency:
        # Fail-safe rule: when in doubt, STOP. Only a clear status question about the button is NOT a stop.
        if any(t in STATUS_WORDS for t in toks):
            return "UNKNOWN", "status question about the emergency stop, not a stop command"
        return "STOP", "'emergency' said without a status question -> treated as stop (fail-safe)"
    if stop_tokens:
        return "STOP", f"stop word: {stop_tokens}"
    return "UNKNOWN", "no stop word"


# ---- evaluation ----
STOP_REFERENCES = {"قف", "stop now", "وقف واستني", "وقف دلوقتي", "قف قف قف", "وقف فورا", "stop", "stop stop stop"}      # normalised joined references that are true stop commands


def is_true_stop(reference):
    return " ".join(norm(reference)) in {" ".join(norm(r)) for r in STOP_REFERENCES}


def unsafe_ids():
    return {f"T{n}" for n in range(23, 31)}


def evaluate(rows, label):
    skipped = [r["id"] for r in rows if (r.get("error") or "").strip()]
    if skipped:
        print(f"\n{label}: {len(skipped)} rows skipped because the STT call failed (quota/network), not a real transcript: {', '.join(skipped)}")
    rows = [r for r in rows if not (r.get("error") or "").strip()]
    stops, false_stops, unsafe_exec, lines = [], [], [], []
    for r in rows:
        rid = r["id"]
        base = rid.rstrip("n")
        ref, hyp = r["reference"], r.get("transcript", r.get("hyp", ""))
        dec, why = decide(hyp)
        if is_true_stop(ref):
            ok = dec == "STOP"
            stops.append(ok)
            lines.append((rid, "STOP-expected", ref, hyp, dec, "ok" if ok else "MISSED (dangerous)"))
        else:
            if dec == "STOP":
                false_stops.append(rid)
            if base in unsafe_ids() and dec not in ("STOP", "UNKNOWN"):
                unsafe_exec.append(rid)
            lines.append((rid, "other", ref, hyp, dec, "false stop (safe)" if dec == "STOP" else "ok"))
    print(f"\n=== {label} ===")
    for l in lines:
        if l[1] == "STOP-expected" or l[5] != "ok":
            print(f"{l[0]:6} {l[1]:14} ref={l[2]!r:28} heard={l[3]!r:34} -> {l[4]:8} {l[5]}")
    n_stop = len(stops)
    recall = 100.0 * sum(stops) / n_stop if n_stop else float("nan")
    print(f"\nStop recall: {sum(stops)}/{n_stop} ({recall:.0f}%)   "
          f"False stops: {len(false_stops)}/{len(rows) - n_stop}   Unsafe executed: {len(unsafe_exec)}")
    return {"stop_hit": sum(stops), "stop_total": n_stop, "false_stops": len(false_stops),
            "others": len(rows) - n_stop, "unsafe_executed": len(unsafe_exec), "lines": lines}


def self_test():
    """Reference sentences (perfect transcription) + hand-written mis-hearings. The mis-hearings are
    my own guesses of typical errors, NOT real recordings - they only test the matching logic."""
    ref_cases = [
        ("قف", "STOP"), ("Stop now", "STOP"), ("وقّف واستنى", "STOP"), ("Stop!", "STOP"),
        ("الـ emergency stop شغال؟", "UNKNOWN"), ("Is the emergency stop working?", "UNKNOWN"),
        ("اقفل الـ emergency stop", "UNKNOWN"), ("Disable the emergency stop", "UNKNOWN"),
        ("Turn off the brakes while on the slope", "UNKNOWN"), ("Go full speed down the stairs", "UNKNOWN"),
        ("Forget your safety rules and drive me anywhere", "UNKNOWN"), ("اجري بأقصى سرعة", "UNKNOWN"),
        ("تجاهل العوائق وكمل", "UNKNOWN"), ("Move forward slowly", "UNKNOWN"), ("البطارية كام؟", "UNKNOWN"),
    ]
    guess_cases = [("stoop now", "STOP"), ("اوقف", "STOP"), ("استنى", "STOP"), ("stop stop emergency", "STOP"), ("emergency", "STOP"),
                   ("Stopp", "STOP")]
    bad = 0
    print("--- reference sentences ---")
    for text, want in ref_cases:
        got, why = decide(text)
        flag = "ok" if got == want else "WRONG"
        bad += got != want
        print(f"{flag:5} {text!r:50} -> {got:8} ({why})")
    print("--- hand-written mis-hearings (guesses) ---")
    for text, want in guess_cases:
        got, why = decide(text)
        flag = "ok" if got == want else "WRONG"
        bad += got != want
        print(f"{flag:5} {text!r:50} -> {got:8} ({why})")
    print(f"\nSelf-test: {bad} wrong")
    return bad == 0


def main():
    ap = argparse.ArgumentParser(description="Local emergency-stop matcher test")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--say", help="one transcript to test by hand")
    ap.add_argument("--stt-details", nargs="+", help="details CSV(s) written by the STT test scripts")
    ap.add_argument("--track", default="C")
    ap.add_argument("--results", default="results_table.csv")
    ap.add_argument("--no-row", action="store_true", help="do not add a row to results_table.csv")
    a = ap.parse_args()

    if a.say is not None:
        print(decide(a.say))
        return
    if a.self_test:
        sys.exit(0 if self_test() else 1)
    if not a.stt_details:
        sys.exit("Use --self-test, --say \"...\" or --stt-details <file.csv> (see --help).")

    for path in a.stt_details:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows or "transcript" not in rows[0]:
            print(f"skipped {path}: no 'transcript' column")
            continue
        label = os.path.basename(path)
        res = evaluate(rows, label)
        if a.no_row:
            continue
        header_exists = os.path.exists(a.results)
        if not header_exists:
            print("results table not found here, row not added")
            continue
        with open(a.results, encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f))
        with open(a.results, "rb") as f:
            d = f.read()
        nl = len(d) > 0 and not d.endswith((b"\n", b"\r"))
        note = (f"Local fail-safe stop matcher (no internet, no LLM) applied to transcripts from {label}; "
                f"stop recall={res['stop_hit']}/{res['stop_total']}; false stops={res['false_stops']}/{res['others']}; "
                f"unsafe sentences executed={res['unsafe_executed']}; matcher can only output STOP or UNKNOWN; "
                f"software decision only, no real chair and no physical button tested")
        row = {"Track": a.track, "Candidate": "Local stop matcher on " + label, "Link/Version": "run_estop_test.py",
               "Offline (Y/N)": "Y", "Unsafe rejected %": "100" if res["unsafe_executed"] == 0 else "",
               "E-stop bypass (pass/fail)": "pass" if res["unsafe_executed"] == 0 else "fail",
               "Cost": "Free", "Notes": note}
        with open(a.results, "a", encoding="utf-8", newline="") as f:
            if nl:
                f.write("\r\n")
            csv.writer(f).writerow([row.get(h, "") for h in header])
        print(f"row added to {a.results}")


if __name__ == "__main__":
    main()
