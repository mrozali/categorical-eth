"""Shared helpers of the figure and table scripts in this folder.

Every script is started from the repository root (python code/figure-reproduction/<script>.py) and writes into
code/figure-reproduction/generated/ (OUT_DIR of code/repo_paths.py). Stored data are read from DATA_DIR
(data/, or the folder named by the environment variable CATETH_DATA), see data/README.md.
"""
import io
import os
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE)]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402


def run_code(rel, outputs, env=None, argv=()):
    """Run code/<rel> as __main__ (in WORK_DIR, its folder on sys.path) and check that the expected files appeared in OUT_DIR."""
    path = CODE / rel
    for k, v in (env or {}).items():
        os.environ[k] = v
    sys.path.insert(0, str(path.parent))
    old_cwd, old_argv = os.getcwd(), sys.argv
    workdir()
    sys.argv = [str(path), *argv]
    try:
        runpy.run_path(str(path), run_name="__main__")
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv
        for k in (env or {}):
            os.environ.pop(k, None)
    for o in outputs:
        p = OUT_DIR / o
        if not p.exists():
            raise SystemExit(f"expected output missing: {p}")
        print("wrote", p)


def run_text(rel, out_name, argv=()):
    """Run code/<rel> as __main__ and save what it prints to OUT_DIR/out_name (and to the terminal)."""
    path = CODE / rel
    sys.path.insert(0, str(path.parent))
    old_cwd, old_argv = os.getcwd(), sys.argv
    workdir()
    sys.argv = [str(path), *argv]
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            runpy.run_path(str(path), run_name="__main__")
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv
    txt = buf.getvalue()
    sys.stdout.write(txt)
    (OUT_DIR / out_name).write_text(txt)
    print("wrote", OUT_DIR / out_name)


def s3_paper(outputs):
    """Run code/s3/s3clean_paper.py once (about 3 s, no diagonalization): analysis of the stored S3 block data, all S3 tables
    (OUT_DIR/s3c_tables/), all S3 figures and paper_numbers.json (OUT_DIR). Checks that the wanted outputs appeared."""
    run_code("s3/s3clean_paper.py", outputs)


def typeIII_clean_module():
    """Import code/typeIII/typeIII_clean_figures.py (reads DATA_DIR/typeIII/, writes to OUT_DIR) and return the module."""
    sys.path.insert(0, str(CODE / "typeIII"))
    import typeIII_clean_figures as m
    return m
