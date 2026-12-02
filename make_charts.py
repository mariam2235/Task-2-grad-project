#!/usr/bin/env python3
"""Draws the two charts required by the task from results_table.csv:
   1) latency_bar.png         - average latency (bar) and P95 (marker) per candidate, with the 2 s limit
   2) accuracy_vs_speed.png   - accuracy against latency (left: language models, right: speech recognition)

Setup once:   pip install matplotlib
Run:          python make_charts.py
Options:      --results results_table.csv   --out .   --exclude "pilot,superseded"
              (--exclude = comma-separated pieces of candidate names to leave out, case-insensitive)

Honest notes printed at the end: only rows that have the needed numbers are drawn. Accuracy on the left
is the Status accuracy % of the language model; on the right it is 100 - Arabic WER % (a rough proxy,
WER can go above 100, those points are clipped to 0). Rows from incomplete runs (quota errors) are
still drawn unless you exclude them - check the Notes column before showing the charts to the team.
"""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def num(x):
    try:
        return float(str(x).strip())
    except ValueError:
        return None


def short(name, n=38):
    return name if len(name) <= n else name[:n - 1] + "…"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_table.csv")
    ap.add_argument("--out", default=".")
    ap.add_argument("--exclude", default="")
    a = ap.parse_args()
    excl = [e.strip().lower() for e in a.exclude.split(",") if e.strip()]

    with open(a.results, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("Candidate")]
    rows = [r for r in rows if not any(e in r["Candidate"].lower() for e in excl)]

    # one colour per STAGE of the voice chain (a TTS row and an STT row are not the same kind of thing)
    colors = {"LLM (Track B)": "#2a6fdb", "Speech recognition (STT)": "#e07b00",
              "Speech output (TTS)": "#8e44ad", "End-to-end": "#2e9e5b"}

    def stage(r):
        n = r["Candidate"].lower()
        if r["Track"].startswith("B+C") or "e2e" in n:
            return "End-to-end"
        if r["Track"] == "B":
            return "LLM (Track B)"
        if any(k in n for k in ("tts", "piper", "edge", "voice")):
            return "Speech output (TTS)"
        return "Speech recognition (STT)"

    # ---------- 1) latency bar chart ----------
    lat = [(r, num(r["Latency avg (s)"]), num(r["Latency P95 (s)"])) for r in rows]
    lat = [x for x in lat if x[1] is not None]
    lat.sort(key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(lat) + 2))
    ys = range(len(lat))
    ax.barh(list(ys), [x[1] for x in lat], color=[colors[stage(x[0])] for x in lat], height=0.6)
    for y, (r, avg, p95) in zip(ys, lat):
        if p95 is not None:
            ax.plot([p95], [y], marker="|", color="black", markersize=14, markeredgewidth=2)
        ax.text(max(avg, p95 or 0) + 0.15, y, f"{avg:.2f}s", va="center", fontsize=8)
    ax.axvline(2.0, color="red", linestyle="--", linewidth=1.2)
    ax.text(2.0, len(lat) - 0.3, " 2 s limit (for the WHOLE chain, not per stage)", color="red", fontsize=8, va="bottom")
    ax.set_yticks(list(ys))
    ax.set_yticklabels([short(x[0]["Candidate"]) for x in lat], fontsize=8)
    ax.set_xlabel("seconds (bar = average, black tick = P95)")
    ax.set_title("Latency per candidate (colour = stage of the voice chain)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles, list(colors.keys()), loc="lower right", fontsize=8)
    fig.tight_layout()
    p1 = os.path.join(a.out, "latency_bar.png")
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # ---------- 2) accuracy vs speed ----------
    left = [(r["Candidate"], num(r["Latency avg (s)"]), num(r["Status accuracy %"]))
            for r in rows if r["Track"] == "B"]
    left = [x for x in left if x[1] is not None and x[2] is not None]
    right = []
    for r in rows:
        if r["Track"] != "C" or stage(r) != "Speech recognition (STT)":
            continue
        lt, wer = num(r["Latency avg (s)"]), num(r["WER Arabic %"])
        if lt is None or wer is None or not r["WER Arabic %"].strip():
            continue
        right.append((r["Candidate"], lt, max(0.0, 100 - wer)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, data, title, ylabel, c in (
            (axes[0], left, "Language models (Track B)", "status accuracy %", colors["LLM (Track B)"]),
            (axes[1], right, "Speech recognition (Track C)", "Arabic accuracy % (100 - WER)", colors["Speech recognition (STT)"])):
        for i, (name, x, y) in enumerate(data, 1):
            ax.scatter([x], [y], color=c, s=60)
            ax.annotate(str(i), (x, y), textcoords="offset points", xytext=(6, 4), fontsize=9)
        ax.axvline(2.0, color="red", linestyle="--", linewidth=1)
        ax.set_xlabel("average latency (s)   [left of the red line = under 2 s]")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-5, 105)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        key = "\n".join(f"{i}. {short(n, 45)}" for i, (n, _, _) in enumerate(data, 1))
        ax.text(0.98, 0.02, key, transform=ax.transAxes, fontsize=7, va="bottom", ha="right",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="#ccc"))
    fig.tight_layout()
    p2 = os.path.join(a.out, "accuracy_vs_speed.png")
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    print(f"saved {p1}  ({len(lat)} candidates)")
    print(f"saved {p2}  (left {len(left)} language models, right {len(right)} speech-recognition rows)")
    print("rows drawn on the latency chart:")
    for r, avg, p95 in lat:
        print(f"  {stage(r):26} {r['Candidate'][:60]:60} avg={avg}")
    print("Check the Notes column of incomplete runs (quota errors) before presenting; use --exclude to drop rows.")


if __name__ == "__main__":
    main()
