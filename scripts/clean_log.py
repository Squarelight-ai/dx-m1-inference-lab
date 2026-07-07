#!/usr/bin/env python3
"""Collapse tqdm/carriage-return progress noise in a captured log into a
readable form: keep only the final state of each progress bar and drop the
repeated NNPACK emulation warnings, so the committed logs stay reviewable.

Usage: python3 clean_log.py <in.log> <out.log>
"""
import re
import sys


def clean(text: str) -> str:
    # Split on carriage returns so each progress redraw is its own token,
    # then keep only the last redraw within a line.
    out_lines = []
    seen_nnpack = 0
    for raw in text.split("\n"):
        # A tqdm line is repeatedly overwritten via '\r'; keep the last frame.
        frame = raw.split("\r")[-1]
        # Strip ANSI cursor codes tqdm emits ([A etc.).
        frame = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", frame)
        frame = frame.replace("[A", "").rstrip()
        if "Could not initialize NNPACK" in frame:
            seen_nnpack += 1
            continue
        # Drop intermediate progress frames (percentages that aren't 100%).
        m = re.search(r"(\d+)%\|", frame)
        if m and m.group(1) != "100":
            continue
        if not frame:
            continue
        out_lines.append(frame)
    if seen_nnpack:
        out_lines.append(
            f"[note] {seen_nnpack} repeated 'NNPACK unsupported hardware' warnings "
            "suppressed (expected under x86 emulation; no effect on output)."
        )
    return "\n".join(out_lines) + "\n"


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
        src = f.read()
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        f.write(clean(src))
    print(f"cleaned {sys.argv[1]} -> {sys.argv[2]}")
