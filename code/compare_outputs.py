#!/usr/bin/env python3
"""Compare a fresh run of a check script with its saved output.

usage:  python3 compare_outputs.py [--atol X] [--rtol X] SAVED FRESH

The two files are compared line by line, with the blank lines dropped. Timings are blanked and the numbers of a
line are compared with a tolerance (|a - b| <= atol + rtol max(|a|, |b|)), so floating-point noise (a residual of
3e-16 against 1e-15) does not count as a difference. Lines are matched with difflib, so a missing or an extra line
is reported as such.

A number that the saved output gives as <basis-dependent> is not compared. Its value depends on an arbitrary choice
made by the eigensolver (the sign or phase of an eigenvector, the basis of a degenerate eigenspace), so it differs
from one machine, library version or thread count to the next, while the rest of the line is compared as usual.
A number given as <basis-dependent V +- T> depends on such a choice only slightly: the fresh value is compared
with V within the absolute tolerance T.

The first line printed starts with one of OK, DIFF or FAIL, followed by a short description. Further lines,
indented, list the differing lines. The exit status is 0 for OK, 1 for DIFF or FAIL, 2 for a usage or file error.

  OK    every line agrees with the saved output and the fresh run reports no failure that the saved output
        does not report as well
  DIFF  a line is missing, new or changed in the fresh output
  FAIL  the fresh output contains a failure report (a Traceback, a [FAIL] line, a non-empty FAILS list,
        "FAILURES" or "SOME CHECKS FAILED") that is not in the saved output, or no line at all

A few progress lines that carry only timings or sizes ("H sparse loop: ...") are ignored.

The script uses the standard library only.
"""
import argparse
import difflib
import re
import sys

FAILURE = re.compile(r"Traceback \(most recent call last\)|^\s*\[?FAIL\b|\bFAILURES\b|SOME CHECKS FAILED|FAILS:?\s*\[[^\]\s]")
IGNORE = re.compile(r"^\s*H sparse loop:")
NUMPY_REPR = re.compile(r"np\.(?:float|int|uint|complex|bool|str)\w*\(([^()]*)\)")
TIMING = re.compile(
    r"\(\s*\d+(?:\.\d+)?\s*s(?:ec)?\s*\)"                              # (365 s), (3s)
    r"|\[\s*\d+(?:\.\d+)?\s*s(?:ec)?\s*\]"                             # [10.0 s]
    r"|\b(?:time|runtime|elapsed|took|total|wall|built)\s*[:=]?\s*\d+(?:\.\d+)?\s*s?\b"
    r"|\bpassed in\s+\d+(?:\.\d+)?\s*s\b"                             # 37/37 tests passed in 31 s
    r"|(?-i:(?<![\w.^])\d+\.\d+s(?![\w^]))"                             # 2.6s
    r"|,\s*\d+s\b|\bdone\s*,?\s*\d+s\b|:\s*\d+s\]",                                # (12 blocks, 4s), [L=16 done 1s]
    re.IGNORECASE,
)
NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
# A number of the saved output that depends on an arbitrary choice of the eigensolver:
#   <basis-dependent>           not compared
#   <basis-dependent V +- T>    compared with V within the absolute tolerance T
WILDCARD = re.compile(r"<basis-dependent(?: (%s) \+- (%s))?>" % (NUMBER.pattern, NUMBER.pattern))
TOKEN = re.compile(WILDCARD.pattern + "|" + NUMBER.pattern)


def read_lines(path):
    with open(path, encoding="utf-8", errors="replace") as handle:
        return [ln for ln in handle.read().splitlines() if ln.strip() and not IGNORE.search(ln)]


def normalize(line):
    line = NUMPY_REPR.sub(r"\1", line)
    line = TIMING.sub("<t>", line)
    return " ".join(line.split())


def split_numbers(line):
    numbers = []
    for match in TOKEN.finditer(line):
        if not match.group(0).startswith("<"):
            numbers.append(float(match.group(0)))
        elif match.group(1) is None:
            numbers.append(None)                                             # <basis-dependent>
        else:
            numbers.append((float(match.group(1)), float(match.group(2))))   # <basis-dependent V +- T>
    return TOKEN.sub("#", line), numbers


def close(x, y, atol, rtol):
    if x is None or y is None:                     # <basis-dependent>
        return True
    if isinstance(x, tuple) or isinstance(y, tuple):   # <basis-dependent V +- T> against a number
        (value, tol), other = (x, y) if isinstance(x, tuple) else (y, x)
        return isinstance(other, tuple) or abs(other - value) <= tol
    return abs(x - y) <= atol + rtol * max(abs(x), abs(y))


def clip(line, width=230):
    line = " ".join(line.split())
    return line if len(line) <= width else line[: width - 3] + "..."


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("saved")
    parser.add_argument("fresh")
    parser.add_argument("--atol", type=float, default=1e-9, help="absolute tolerance for numbers")
    parser.add_argument("--rtol", type=float, default=1e-6, help="relative tolerance for numbers")
    args = parser.parse_args()
    try:
        saved = read_lines(args.saved)
        fresh = read_lines(args.fresh)
    except OSError as err:
        print("FAIL cannot read %s" % err.filename)
        return 2
    if not fresh:
        print("FAIL the fresh output is empty")
        return 1
    expected = [split_numbers(normalize(ln))[0] for ln in saved if FAILURE.search(ln)]
    failed = []
    for ln in fresh:
        if FAILURE.search(ln):
            skeleton = split_numbers(normalize(ln))[0]
            if skeleton in expected:
                expected.remove(skeleton)        # a failure that the saved output reports as well
            else:
                failed.append(ln)
    if failed:
        print("FAIL %d failure line(s) in the fresh output" % len(failed))
        for ln in failed[:10]:
            print("    ! " + clip(ln))
        return 1
    skel_s, nums_s = zip(*[split_numbers(normalize(ln)) for ln in saved]) if saved else ((), ())
    skel_f, nums_f = zip(*[split_numbers(normalize(ln)) for ln in fresh])
    notes = []
    matcher = difflib.SequenceMatcher(None, list(skel_s), list(skel_f), autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                same = len(nums_s[i]) == len(nums_f[j]) and all(
                    close(x, y, args.atol, args.rtol) for x, y in zip(nums_s[i], nums_f[j]))
                if not same:
                    notes.append("    ~ saved: " + clip(saved[i]))
                    notes.append("      fresh: " + clip(fresh[j]))
        else:
            for i in range(i1, i2):
                notes.append("    - saved only: " + clip(saved[i]))
            for j in range(j1, j2):
                notes.append("    + fresh only: " + clip(fresh[j]))
    if notes:
        n_diff = sum(1 for n in notes if n.startswith(("    ~", "    -", "    +")))
        print("DIFF %d line(s) differ from the saved output (%d saved lines, %d fresh lines)" % (n_diff, len(saved), len(fresh)))
        for note in notes[:30]:
            print(note)
        if len(notes) > 30:
            print("    ... %d more" % (len(notes) - 30))
        return 1
    print("OK %d lines match the saved output" % len(fresh))
    return 0


if __name__ == "__main__":
    sys.exit(main())
