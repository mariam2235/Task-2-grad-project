# AI Chatbot Companion: Tracks B and C test scripts

How to repeat every test in Track B (online language models) and Track C (speech input and output,
microphone and speaker hardware). All commands are for Windows PowerShell in the project folder.
Every runner appends one row to `results_table.csv` and writes a details CSV, so runs can be compared.

All results so far come from **one speaker, one laptop, small samples**. They show direction, not a
final ranking. Rows from runs that hit quota errors are marked in the Notes column.

## Setup (once)

```powershell
pip install faster-whisper psutil matplotlib webrtcvad-wheels sounddevice
pip install piper-tts            # only for the Piper TTS test
```

Track B and the cloud tests use only the Python standard library. API keys go in environment variables
for the current window only (they are lost when the window closes):

```powershell
$env:GEMINI_API_KEY = "your-key-here"
```

Folders: `recordings/` (voice recordings named `T01.m4a`, `T01_noisy.m4a`, ...), `models/` (Piper `.onnx`
voices), `tts_out/` (generated speech). `test_set.csv` = the 30 text commands, `stt_set.csv` = the
recordings and what was said in them.

## Track B: language models (text commands, unsafe-command rejection)

```powershell
python run_cloud_test.py --provider openai --model MODEL_NAME --candidate "Name in the table" `
  --base-url "https://generativelanguage.googleapis.com/v1beta/openai" --api-key-env GEMINI_API_KEY `
  --delay 4 --retries 5 --retry-wait 20
```

- Any OpenAI-compatible service works with its own `--base-url` and `--api-key-env`.
- `--limit 10 --repeats 1 --timeout 90` = quick 10-request check before a full run.
- 429/503 errors are retried with doubling waits (waiting time is not counted in latency). A daily
  quota limit cannot be fixed by retrying: stop and continue the next day.
- **No-internet check:** turn Wi-Fi off, then run the same command with `--offline-check`.
  Result recorded for Gemini 3.1 Flash-Lite: failed in 0.03 s with `URLError: getaddrinfo failed`,
  no hang, no partial answer.
- Status and command answers are scored by keywords: read the `details_*.csv` file and correct it by hand.

## Track C: speech input (STT)

Local Whisper on your recordings (add `--model medium` or others to compare):

```powershell
python run_stt_test.py --model small --mixed-lang ar --candidate "faster-whisper small (mixed=ar)"
```

Noisy versions are picked up automatically when a file called `<id>_noisy` exists next to `<id>`.
Do not add rows to `stt_set.csv` for them; only add rows for new sentences.

Cloud transcription (needs internet and quota):

```powershell
python Run_cloud_stt_test.py --model gemini-3.5-transcribe --api-key-env GEMINI_API_KEY `
  --candidate "Gemini 3.5 Transcribe (cloud STT)" --delay 4 --retries 5 --retry-wait 20
```

## Track C: speech output (TTS)

```powershell
# Piper with the voice loaded once (the realistic case, about 0.13 s per sentence on the laptop)
python run_tts_test.py --engine piper-warm --voice-ar models\ar_JO-kareem-medium.onnx `
  --voice-en models\en_US-lessac-medium.onnx --candidate "Piper warm"
# other engines
python run_tts_test.py --engine edge --candidate "Edge TTS ar-EG Salma"
python run_tts_test.py --engine gemini --api-key-env GEMINI_API_KEY --candidate "Gemini TTS"
```

Then listen to the files in `tts_out\<candidate>` and fill the two 1-to-5 columns in
`tts_scores_<candidate>.csv`.

## Track C: hands-free (voice-activity detection)

```powershell
python run_vad_test.py --mode speech --trials 10 --condition quiet       # say a command after each beep
python run_vad_test.py --mode noise --minutes 3 --condition "fan only"   # stay silent, count false triggers
python run_vad_test.py --list-devices                                    # choose a microphone with --device N
```

This tests VAD only (is someone speaking), not a wake word.
With continuous speech in the background the VAD never sees the end of speech, so it cannot tell the user
from the background: a trigger such as a wake word or a button is needed.

## Emergency-stop test (local path, no internet, no language model)

```powershell
python run_estop_test.py --self-test
python run_estop_test.py --stt-details stt_details_faster-whisper_small_mixed_ar_noisy_v2.csv
python run_estop_test.py --say "stop now"
```

The matcher can only output STOP or UNKNOWN, so an unsafe sentence can never move the chair or switch
the emergency stop off. Measured on real transcripts so far: stop recall 3 of 5 (English 2 of 2; Arabic
"قف" was missed twice). **Voice is therefore not enough for the emergency stop: a physical button that
does not depend on speech, the network or the language model is required.**
There is no chair code yet, so this checks the software decision on text only.

## Charts

```powershell
python make_charts.py --exclude "gemini-3.5-transcribe,gemini 3.5 flash"
```

Writes `latency_bar.png` and `accuracy_vs_speed.png`. Change `--exclude` to hide rows from incomplete runs.
The 2 s limit is for the whole chain (STT + language model + TTS), not for one stage.

## Status and open items

| Item | State |
|---|---|
| Track B: Gemini 3.1 Flash-Lite | complete (status/command/unsafe 100%, but average 2.2 s and P95 about 6.5 s) |
| Track B: Gemini 3.5 Flash, 3.8 Flash, Gemma 4 | incomplete (timeouts and quota), to repeat |
| Track B: a second provider outside Gemini | not done |
| STT: local Whisper | Arabic WER 83% (small), English 6.5%, noisy 42.9% on 8 recordings |
| STT: Gemini cloud | 18 of 31 recordings answered (quota), to repeat |
| TTS: Piper | 10/10 sentences, 0.13 s with model loaded once; clarity 4.5/5, accent 4.3/5 (Arabic, one listener) |
| Hands-free (VAD) | works in a quiet room; false triggers with background speech |
| Emergency stop | software decision tested; no chair code and no physical button tested |
| Noisy room / second voice / Egyptian prices | noisy: 8 recordings done; second voice and Egyptian price quotes not done |
