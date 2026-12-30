"""Paths of the repository, shared by every script in code/.

REPO_ROOT   the repository root (the parent of code/)
CODE_DIR    code/
DATA_DIR    the data tree (data/ by default, the environment variable CATETH_DATA overrides it).
            The tree is described in data/README.md and data/MANIFEST.tsv.
OUT_DIR     code/figure-reproduction/generated, where the figure and table scripts write
WORK_DIR    OUT_DIR/work, the working directory of the check scripts (the scripts keep a cache of
            the transfer-matrix files Wtau_L*.npz and other scratch files in the current directory)
"""
import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATA_DIR = Path(os.environ.get("CATETH_DATA") or (REPO_ROOT / "data")).expanduser().resolve()
OUT_DIR = CODE_DIR / "figure-reproduction" / "generated"
WORK_DIR = OUT_DIR / "work"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def workdir():
    """Create WORK_DIR, make it the current directory and return it."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(WORK_DIR)
    return WORK_DIR
