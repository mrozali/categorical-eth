#!/usr/bin/env python3
"""Download the data archives of this repository from Zenodo, check them and unpack them into the data tree.

usage:  python data/fetch_data.py [--list] [--local DIR] [--verify-only] [NAME ...]

NAME is one of reduced, fibonacci_bank, string_blocks, or all (the default is reduced).
The data tree is DATA_DIR = the environment variable CATETH_DATA if set, otherwise the folder data/ of this
repository. Each archive NAME.tar.gz holds files at their paths in the data tree. The small files that the
repository itself stores (archive column "git" in MANIFEST.tsv) are also part of the archive reduced.

What the script does, for each NAME:
  1. downloads https://zenodo.org/records/<ZENODO_RECORD>/files/NAME.tar.gz into DATA_DIR/.downloads/
     (or takes it from --local DIR if the archive was downloaded by hand),
  2. unpacks it into DATA_DIR (member names are checked, nothing is written outside DATA_DIR),
  3. checks the size and sha256 of every file of that archive that MANIFEST.tsv lists.
--verify-only skips 1 and 2 and checks the files that are already in DATA_DIR. --list prints the archives with
their file counts and sizes. The exit status is 0 if every checked file agrees with MANIFEST.tsv.
Only the Python standard library is used.
"""
import argparse
import csv
import hashlib
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

ZENODO_RECORD = "25774284"
ARCHIVES = ("reduced", "fibonacci_bank", "string_blocks")

ARCHIVE_SHA256 = {
    "fibonacci_bank.tar.gz": "a49e3ac276fdd3e12709a6653fe48f002cbf6c3c94a0c43ea4e582eadaa2346f",
    "reduced.tar.gz": "3263c6fbbe1cb1d47d853e082fd7603c41254da29625c6eb60f9ea5644fdfa3d",
    "string_blocks.tar.gz": "d212051d68e0c74e11fb75d4b1f32d437fb50f1c2c98821d9d381e27ab1f2488",
}

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("CATETH_DATA") or HERE).expanduser().resolve()


def read_manifest():
    rows = []
    with open(HERE / "MANIFEST.tsv", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            r["archives"] = r["archive"].split("+")
            r["size_bytes"] = int(r["size_bytes"])
            rows.append(r)
    return rows


def in_archive(row, name):
    return name in row["archives"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name, dest_dir):
    url = f"https://zenodo.org/records/{ZENODO_RECORD}/files/{name}.tar.gz?download=1"
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / f"{name}.tar.gz"
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as resp, open(out, "wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:9.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    return out


def unpack(tar_path):
    base = DATA_DIR.resolve()
    with tarfile.open(tar_path) as tf:
        members = tf.getmembers()
        for m in members:
            target = (base / m.name).resolve()
            if not (target == base or base in target.parents) or m.issym() or m.islnk() or m.isdev():
                sys.exit(f"fetch_data.py: refusing unsafe archive member {m.name!r}")
        print(f"unpacking {len(members)} members of {tar_path.name} into {base}")
        try:
            tf.extractall(base, filter="data")
        except TypeError:                      # Python < 3.12 without extraction filters
            tf.extractall(base)


def verify(rows, name):
    bad = missing = ok = 0
    for r in rows:
        if not in_archive(r, name):
            continue
        p = DATA_DIR / r["path_in_data_tree"]
        if not p.is_file():
            missing += 1
            print(f"  MISSING {r['path_in_data_tree']}")
        elif p.stat().st_size != r["size_bytes"] or sha256(p) != r["sha256"]:
            bad += 1
            print(f"  MISMATCH {r['path_in_data_tree']}")
        else:
            ok += 1
    print(f"{name}: {ok} files agree with MANIFEST.tsv, {bad} mismatch, {missing} missing")
    return bad == 0 and missing == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("names", nargs="*", default=["reduced"])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--local", metavar="DIR", help="folder holding NAME.tar.gz, instead of downloading")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    rows = read_manifest()
    if args.list:
        for name in ARCHIVES:
            sel = [r for r in rows if in_archive(r, name)]
            print(f"{name:15s} {len(sel):5d} files {sum(r['size_bytes'] for r in sel) / 1e9:8.3f} GB")
        return 0
    names = list(ARCHIVES) if "all" in args.names else args.names
    for n in names:
        if n not in ARCHIVES:
            sys.exit(f"fetch_data.py: unknown archive {n!r}, choose from {', '.join(ARCHIVES)}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    good = True
    for name in names:
        if not args.verify_only:
            tar_path = Path(args.local) / f"{name}.tar.gz" if args.local else download(name, DATA_DIR / ".downloads")
            if not tar_path.is_file():
                sys.exit(f"fetch_data.py: {tar_path} not found")
            if sha256(tar_path) != ARCHIVE_SHA256[tar_path.name]:
                sys.exit(f"fetch_data.py: checksum mismatch for {tar_path.name}. Check the archive before unpacking.")
            unpack(tar_path)
        good &= verify(rows, name)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
