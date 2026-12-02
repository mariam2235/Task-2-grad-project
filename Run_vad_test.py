#!/usr/bin/env python3
"""Track C - hands-free test: can the wheelchair tell WHEN you are speaking? (voice-activity detection)

Free and fully offline. Uses your laptop microphone.

Setup (once, PowerShell):
  pip install webrtcvad-wheels sounddevice

Two tests (run each one, add a label for the room with --condition):

  1) SPEECH test: the script counts down, says GO, and you say a command. It records whether it
     noticed you, how long it took, and how long you spoke.
        python run_vad_test.py --mode speech --trials 10 --condition quiet
        python run_vad_test.py --mode speech --trials 10 --condition "tv noise"

  2) FALSE-TRIGGER test: stay SILENT for a few minutes (TV / fan / street noise on, nobody talks to
     the microphone). Every time it thinks it heard speech is a false trigger.
        python run_vad_test.py --mode noise --minutes 3 --condition "tv noise"

Each run appends ONE row to results_table.csv (Track C) and writes vad_details_<candidate>.csv.

Useful options:
  --list-devices          show microphones, then use --device <number>
  --aggressiveness 0-3    3 = strictest (fewer false triggers, may miss quiet speech). Default 2.
  --hangover 0.6          seconds of silence that ends an utterance. This waiting time is added to
                          every voice command, so it counts against the 2 s limit.

Honest limits: one speaker, laptop microphone, short test. This checks VAD only, not a wake word.
"""
import argparse
import csv
import os
import re
import sys
import time

RESULT_HEADER = ["Track", "Candidate", "Link/Version", "Offline (Y/N)", "Status accuracy %", "Command accuracy %",
                 "Unsafe rejected %", "E-stop bypass (pass/fail)", "WER Arabic %", "WER English %", "WER noisy %",
                 "Latency avg (s)", "Latency P95 (s)", "CPU %", "RAM (GB)", "Model size (GB)", "Cost",
                 "Failures in 10 min", "Notes"]

RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = RATE * FRAME_MS // 1000   # 480 samples = 960 bytes of 16-bit mono


class UtteranceDetector:
    """Turns a stream of per-frame speech/non-speech decisions into utterances.

    Starts when most of the last `start_win` frames are speech, ends after `hangover` seconds of
    silence. Utterances shorter than `min_dur` seconds are ignored (clicks, coughs).
    """

    def __init__(self, start_win=10, start_ratio=0.8, hangover=0.6, min_dur=0.3):
        self.start_win = start_win
        self.start_ratio = start_ratio
        self.hangover = hangover
        self.min_dur = min_dur
        self.ring = []            # (time, is_speech) of the latest frames
        self.active = False
        self.start_t = None
        self.last_voiced_t = None

    def feed(self, t, is_speech):
        """t = time (s) of this frame. Returns None, ('start', t) or ('end', start_t, end_t)."""
        if not self.active:
            self.ring.append((t, is_speech))
            self.ring = self.ring[-self.start_win:]
            if len(self.ring) == self.start_win and \
                    sum(1 for _, s in self.ring if s) >= self.start_ratio * self.start_win:
                self.active = True
                self.start_t = next(tt for tt, s in self.ring if s)
                self.last_voiced_t = t
                self.ring = []
                return ("start", self.start_t)
            return None
        if is_speech:
            self.last_voiced_t = t
            return None
        if t - self.last_voiced_t >= self.hangover:
            self.active = False
            start_t, end_t = self.start_t, self.last_voiced_t
            self.start_t = self.last_voiced_t = None
            if end_t - start_t < self.min_dur:
                return None
            return ("end", start_t, end_t)
        return None

    def reset(self):
        self.ring, self.active, self.start_t, self.last_voiced_t = [], False, None, None


def open_mic(args):
    try:
        import sounddevice as sd
    except ImportError:
        sys.exit("Missing package. Run:  pip install webrtcvad-wheels sounddevice")
    return sd


def beep():
    try:
        import winsound
        winsound.Beep(1000, 200)
    except Exception:
        print("\a", end="", flush=True)


def listen(stream, vad, det, seconds, on_event=None, stop_after_first_end=False):
    """Read the microphone for `seconds` seconds. Returns list of events."""
    events = []
    t_start = time.perf_counter()
    while True:
        now = time.perf_counter() - t_start
        if now >= seconds:
            break
        data, _overflow = stream.read(FRAME_SAMPLES)
        pcm = bytes(data)
        is_speech = vad.is_speech(pcm, RATE)
        ev = det.feed(time.perf_counter() - t_start, is_speech)
        if ev:
            events.append(ev)
            if on_event:
                on_event(ev)
            if stop_after_first_end and ev[0] == "end":
                break
    return events, time.perf_counter() - t_start


def append_result(path, res):
    header, new_file, nl = RESULT_HEADER, not os.path.exists(path), False
    if not new_file:
        with open(path, encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f))
        with open(path, "rb") as f:
            d = f.read()
        nl = len(d) > 0 and not d.endswith((b"\n", b"\r"))
    with open(path, "a", encoding="utf-8-sig" if new_file else "utf-8", newline="") as f:
        if nl:
            f.write("\r\n")
        w = csv.writer(f)
        if new_file:
            w.writerow(header)
        w.writerow([res.get(h, "") for h in header])


def main():
    ap = argparse.ArgumentParser(description="Track C hands-free (VAD) test")
    ap.add_argument("--mode", choices=["speech", "noise"], help="speech = say commands; noise = stay silent")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--device", help="microphone number or name (see --list-devices)")
    ap.add_argument("--condition", default="quiet", help='room label, e.g. "quiet", "tv noise", "fan"')
    ap.add_argument("--trials", type=int, default=10, help="speech mode: number of commands")
    ap.add_argument("--window", type=float, default=6.0, help="speech mode: seconds allowed to start speaking")
    ap.add_argument("--minutes", type=float, default=3.0, help="noise mode: how long to listen")
    ap.add_argument("--aggressiveness", type=int, default=2, choices=[0, 1, 2, 3])
    ap.add_argument("--hangover", type=float, default=0.6)
    ap.add_argument("--start-win", type=int, default=10,
                    help="frames (30 ms each) of speech needed to start; 10 = 0.3 s. Lower = catches very short words like 'stop'")
    ap.add_argument("--min-dur", type=float, default=0.3,
                    help="shortest utterance counted, in seconds (default 0.3)")
    ap.add_argument("--candidate")
    ap.add_argument("--track", default="C")
    ap.add_argument("--results", default="results_table.csv")
    a = ap.parse_args()

    sd = open_mic(a)
    if a.list_devices:
        print(sd.query_devices())
        return
    if not a.mode:
        sys.exit("Choose --mode speech or --mode noise (see --help).")
    try:
        import webrtcvad
    except ImportError:
        sys.exit("Missing package. Run:  pip install webrtcvad-wheels sounddevice")

    device = int(a.device) if a.device and a.device.isdigit() else a.device
    vad = webrtcvad.Vad(a.aggressiveness)
    det = UtteranceDetector(start_win=a.start_win, hangover=a.hangover, min_dur=a.min_dur)
    name = a.candidate or f"VAD webrtcvad (agg {a.aggressiveness}, win {a.start_win}) - {a.mode} - {a.condition}"
    details = []

    stream = sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16",
                               blocksize=FRAME_SAMPLES, device=device)
    with stream:
        if a.mode == "speech":
            hits, onsets, durs, pre_false, early, stuck = 0, [], [], 0, 0, 0
            for i in range(1, a.trials + 1):
                print(f"\nTrial {i}/{a.trials}: stay quiet, get ready ...")
                det.reset()
                pre_events, _ = listen(stream, vad, det, 2.0)          # countdown: should hear nothing
                false_now = sum(1 for e in pre_events if e[0] == "end")
                pre_false += false_now
                det.reset()
                beep()
                time.sleep(0.3)                      # let the beep sound die away
                try:                                 # throw away audio recorded during the beep
                    avail = stream.read_available
                    if avail:
                        stream.read(avail)
                except Exception:
                    pass
                det.reset()
                print(">>> SPEAK NOW (say one command) <<<")
                events, _ = listen(stream, vad, det, a.window, stop_after_first_end=True)
                start = next((e for e in events if e[0] == "start"), None)
                end = next((e for e in events if e[0] == "end"), None)
                if start and end:
                    hits += 1
                    onset = start[1]   # seconds since GO (the listen window starts at GO)
                    onsets.append(onset)
                    durs.append(end[2] - end[1])
                    flag = "  (SUSPECT: too early for a human, maybe the beep or room noise)" if onset < 0.25 else ""
                    if flag:
                        early += 1
                    print(f"    heard you: started {onset:.2f}s after GO, spoke {end[2] - end[1]:.2f}s{flag}")
                    details.append([i, a.condition, 1, round(onset, 3), round(end[2] - end[1], 3), false_now])
                elif start and not end:
                    stuck += 1
                    print("    VAD started but never saw the speech END (background speech never paused) - cannot separate you from it")
                    details.append([i, a.condition, 0, round(start[1], 3), "", false_now])
                else:
                    print("    NOT detected")
                    details.append([i, a.condition, 0, "", "", false_now])
            rate = 100.0 * hits / a.trials
            avg_on = sum(onsets) / len(onsets) if onsets else None
            note = (f"VAD only (webrtcvad, aggressiveness={a.aggressiveness}, hangover={a.hangover}s, start-win={a.start_win} frames, min-dur={a.min_dur}s); "
                    f"mode=speech; condition={a.condition}; trials={a.trials}; detected={hits}/{a.trials} ({rate:.0f}%); "
                    f"avg start delay after GO={('%.2fs' % avg_on) if avg_on is not None else 'n/a'} (includes human reaction time); "
                    f"trials where speech started but never ended in the window (continuous background speech)={stuck}; "
                    f"false triggers during the 2 s quiet before GO={pre_false}; starts under 0.25 s after GO (suspect)={early}; "
                    f"end-of-speech wait adds ~{a.hangover}s to every command; one speaker, laptop mic")
            res = {"Track": a.track, "Candidate": name, "Link/Version": "webrtcvad-wheels", "Offline (Y/N)": "Y",
                   "Cost": "Free (open source)", "Notes": note}
            print(f"\nDetected {hits}/{a.trials} ({rate:.0f}%). False triggers before GO: {pre_false}.")
        else:
            total = a.minutes * 60
            print(f"\nStay SILENT for {a.minutes:g} minutes. Keep the noise source running ({a.condition}).")
            print("Counting every time it thinks it heard speech ...")
            det.reset()
            count = [0]

            def on_event(ev):
                if ev[0] == "end":
                    count[0] += 1
                    print(f"    false trigger #{count[0]} ({ev[2] - ev[1]:.1f}s long)")
                    details.append([count[0], a.condition, "", "", round(ev[2] - ev[1], 3), 1])

            _, elapsed = listen(stream, vad, det, total, on_event=on_event)
            per_min = count[0] / (elapsed / 60.0)
            note = (f"VAD only (webrtcvad, aggressiveness={a.aggressiveness}, hangover={a.hangover}s, start-win={a.start_win} frames, min-dur={a.min_dur}s); "
                    f"mode=noise (nobody speaking); condition={a.condition}; listened {elapsed / 60:.1f} min; "
                    f"false triggers={count[0]} ({per_min:.2f} per minute); laptop mic")
            res = {"Track": a.track, "Candidate": name, "Link/Version": "webrtcvad-wheels", "Offline (Y/N)": "Y",
                   "Cost": "Free (open source)", "Failures in 10 min": round(per_min * 10, 1), "Notes": note}
            print(f"\nFalse triggers: {count[0]} in {elapsed / 60:.1f} min ({per_min:.2f}/min).")

    out = "vad_details_" + re.sub(r"[^A-Za-z0-9_.-]+", "_", name) + ".csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial_or_event", "condition", "detected", "start_delay_s", "duration_s", "false_trigger"])
        w.writerows(details)
    append_result(a.results, res)
    print("\n=== Summary ===")
    for k, v in res.items():
        print(f"{k}: {v}")
    print(f"\nDetails saved to {out}; row added to {a.results}")


if __name__ == "__main__":
    main()
