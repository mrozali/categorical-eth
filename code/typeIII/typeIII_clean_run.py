"""
Driver for the clean type-III production.  One task = one block (a "sample" with vectors, or a spectrum-only block).

    python typeIII_clean_run.py L --list                 # task table
    python typeIII_clean_run.py L --count                # number of tasks
    python typeIII_clean_run.py L --task-id I            # run one task (restartable: skipped if its part file exists)
    python typeIII_clean_run.py L --serial               # all tasks in this process
    python typeIII_clean_run.py L --launch W             # W worker subprocesses over all tasks, then merge
    python typeIII_clean_run.py L --merge-only           # parts -> data/L{L}/{sample}.npz, spectra.npz, results/L{L}_summary.json
All outputs go to WORK_DIR/typeIII_regen/ (WORK_DIR of code/repo_paths.py), never into the data tree.
Options: --partdir DIR (default WORK_DIR/typeIII_regen/parts), --force, --threads N, --samples-only.

Task table for L: samples A, B, (C if L/2 odd), Am; for L <= 20 also every other independent twisted block (eigenvalues
only), q = +1 (and q = -1 for L <= 16).  At L = 20 only the self-conjugate (real) blocks.  At L = 22 samples only.
"""
import sys, os, json, time, argparse, subprocess
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR  # noqa: E402
ROOT = WORK_DIR / "typeIII_regen"; ROOT.mkdir(parents=True, exist_ok=True)
from typeIII_clean import *
from typeIII_clean_analysis import *

DEF_PART = ROOT / "parts"


def list_tasks(L):
    specs = sample_specs(L)
    tasks = []
    for nm in ("A", "B", "C", "Am"):
        if nm in specs:
            tasks.append({"name": nm, "kind": "sample", "spec": specs[nm], "mode": "val" if nm == "Am" else "vec"})
    if L <= 20:
        qs = (1, -1) if L <= 16 else (1,)
        sample_set = {specs[n] for n in specs}
        for (eps, q, m, p) in all_blocks(L, qs):
            if (eps, q, m, p) in sample_set:
                continue
            if L >= 20 and p is None:
                continue
            tasks.append({"name": block_name(eps, q, m, p), "kind": "spec", "spec": (eps, q, m, p), "mode": "val"})
    return tasks


def paths(L, name, partdir):
    d = Path(partdir) / f"L{L}"; d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.json", d / f"{name}.npz"


def run_task(L, task, partdir, hJK=HJK_DEFAULT, force=False, log=print):
    pj, pn = paths(L, task["name"], partdir)
    if pj.exists() and not force:
        log(f"[L={L}] task {task['name']}: part exists, skipped"); return
    t0 = time.time()
    log(f"[L={L}] task {task['name']} spec={task['spec']} mode={task['mode']}")
    extra = {}
    if task["name"] == "Am":
        t1 = time.time()
        extra["identities"] = identities(L, hJK, nvec=2 if L <= 20 else 1)
        extra["identities"]["seconds"] = time.time() - t1
        extra["charges"] = charges_check(L, hJK)
        log(f"[L={L}] identities max (twisted exact ones) "
            f"{max(v for k, v in extra['identities'].items() if k.startswith('C1') and isinstance(v, float) and 'undressed' not in k):.1e}, "
            f"undressed eta_c commutator {extra['identities']['C1_comm_He_eta_c_undressed']:.3f}; charges pass: "
            f"{all(v['pass'] for v in extra['charges'].values())}")
        if L <= 16:
            extra["partner"] = partner_identification(L, hJK, log)
            log(f"[L={L}] partner identification {extra['partner']}")
    arr, res, _ = analyze_sample(L, task["name"], task["spec"], task["mode"], hJK, log=log)
    res.update(extra)
    res["task_seconds"] = time.time() - t0; res["peak_rss_mb_task"] = peak_rss_mb(); res["task_kind"] = task["kind"]
    np.savez_compressed(str(pn) + ".tmp.npz", **arr); os.replace(str(pn) + ".tmp.npz", pn)
    with open(str(pj) + ".tmp", "w") as f:
        json.dump(jsonable(res), f, indent=1)
    os.replace(str(pj) + ".tmp", pj)                                     # json last = completion marker
    log(f"[L={L}] task {task['name']} done in {res['task_seconds']:.0f} s, peak RSS {res['peak_rss_mb_task']:.0f} MB")


def merge(L, partdir):
    tasks = list_tasks(L); data = ROOT / "data" / f"L{L}"; data.mkdir(parents=True, exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    blocks = {}; samples = {}; spectra = {}; missing = []
    for t in tasks:
        pj, pn = paths(L, t["name"], partdir)
        if not pj.exists():
            missing.append(t["name"]); continue
        r = json.load(open(pj)); a = dict(np.load(pn))
        spectra[t["name"]] = a["E"]
        keys = ["name", "eps", "q", "m", "p", "k", "D", "real", "mode", "r50", "r80", "min_gap", "n_gaps_lt_1e-8", "E_min", "E_max",
                "seconds", "peak_rss_mb", "peak_rss_mb_task", "task_seconds", "timing"]
        blocks[t["name"]] = {k: r.get(k) for k in keys}
        if t["kind"] == "sample":
            samples[t["name"]] = r
            np.savez_compressed(data / f"{t['name']}.npz", **a)
    np.savez_compressed(data / "spectra.npz", **spectra)
    summary = {"L": L, "hJK": list(HJK_DEFAULT), "n_tasks": len(tasks), "missing_tasks": missing, "blocks": blocks, "samples": samples}
    # isospectrality q=+ vs q=-
    iso = {}
    for nm, r in blocks.items():
        if r["q"] == -1:
            twin = nm.replace("_q-1_", "_q+1_") if nm.startswith("S_") else ("A" if nm == "Am" else None)
            if twin in spectra and nm in spectra and len(spectra[twin]) == len(spectra[nm]):
                iso[f"{twin} vs {nm}"] = float(np.abs(spectra[twin] - spectra[nm]).max())
    summary["isospectrality_maxdiff"] = iso
    summary["isospectrality_maxdiff_max"] = max(iso.values()) if iso else None
    if "Am" in samples:
        summary["identities"] = samples["Am"].get("identities"); summary["charges"] = samples["Am"].get("charges")
        summary["partner_identification"] = samples["Am"].get("partner")
    allE = {nm: spectra[nm] for nm in spectra}
    # in-block degeneracies in every computed block
    summary["degeneracies"] = {nm: {"D": int(len(E)), "n_gaps_lt_1e-8": int((np.diff(E) < 1e-8).sum())} for nm, E in allE.items()}
    summary["total_in_block_degeneracies"] = int(sum(v["n_gaps_lt_1e-8"] for v in summary["degeneracies"].values()))
    with open(ROOT / "results" / f"L{L}_summary.json", "w") as f:
        json.dump(jsonable(summary), f, indent=1)
    print(f"[L={L}] merged {len(tasks) - len(missing)}/{len(tasks)} tasks; missing {missing}")
    return summary


def launch(L, partdir, workers, threads, force):
    tasks = list_tasks(L)
    # largest blocks first
    def cost(t):
        eps, q, m, p = t["spec"]
        return -(Basis(L, eps, q, m, p).D * (3 if t["mode"] == "vec" else 1))
    order = sorted(range(len(tasks)), key=lambda i: cost(tasks[i]))
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[v] = str(threads)
    env["T3_THREADS"] = str(threads)
    running = []; logdir = ROOT / "logs"; logdir.mkdir(exist_ok=True)
    pending = list(order)
    while pending or running:
        while pending and len(running) < workers:
            i = pending.pop(0)
            lf = open(logdir / f"L{L}_task{i}_{tasks[i]['name']}.log", "a")
            cmd = [sys.executable, str(HERE / "typeIII_clean_run.py"), str(L), "--task-id", str(i), "--partdir", str(partdir)] + (["--force"] if force else [])
            running.append((subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env), i, lf))
        time.sleep(1.0)
        for item in list(running):
            if item[0].poll() is not None:
                item[2].close(); running.remove(item)
                print(f"  task {item[1]} ({tasks[item[1]]['name']}) exit {item[0].returncode}", flush=True)
    merge(L, partdir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("L", type=int)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--count", action="store_true")
    ap.add_argument("--task-id", type=int); ap.add_argument("--serial", action="store_true")
    ap.add_argument("--launch", type=int); ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--partdir", default=str(DEF_PART)); ap.add_argument("--force", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    L = a.L
    tasks = list_tasks(L)
    if a.count:
        print(len(tasks))
    elif a.list:
        for i, t in enumerate(tasks):
            eps, q, m, p = t["spec"]
            print(i, t["name"], t["mode"], "D=", Basis(L, eps, q, m, p).D)
    elif a.task_id is not None:
        run_task(L, tasks[a.task_id], a.partdir, force=a.force)
    elif a.serial:
        for t in tasks:
            run_task(L, t, a.partdir, force=a.force)
        merge(L, a.partdir)
    elif a.launch:
        ncpu = os.cpu_count() or 1
        launch(L, a.partdir, a.launch, a.threads or max(1, ncpu // a.launch), a.force)
    elif a.merge_only:
        merge(L, a.partdir)
