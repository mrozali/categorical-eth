"""Helper of the check scripts that run a script of code/fibonacci/ as __main__ (in WORK_DIR, with arguments)."""
import runpy
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import workdir  # noqa: E402


def run_fibonacci(script, default_args=()):
    """Run code/fibonacci/<script> with the command-line arguments of this process (or default_args)."""
    args = sys.argv[1:] or list(default_args)
    workdir()
    path = str(CODE / "fibonacci" / script)
    sys.argv = [path, *args]
    runpy.run_path(path, run_name="__main__")


def run_in_code(subdir, script, default_args=()):
    """Run code/<subdir>/<script> as __main__ in WORK_DIR with the command-line arguments of this process (or default_args)."""
    args = sys.argv[1:] or list(default_args)
    sys.path[:0] = [str(CODE / subdir)]
    workdir()
    path = str(CODE / subdir / script)
    sys.argv = [path, *args]
    runpy.run_path(path, run_name="__main__")
