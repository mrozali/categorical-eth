"""Assemble overnight/b6_L{L}.npz for each completed L into the
single file overnight/b6_results.npz (raw per-block arrays per L,
namespaced L{L}_<field>), and print the final summary table.

Run: python b6_assemble.py 16 18 [20]
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR  # noqa: E402
import sys

import numpy as np

BASE = str(DATA_DIR / "fibonacci")

FIELDS = ["ks", "Nk", "Ck", "Pk", "qk", "rhok", "siga", "sigb",
         "Gk_direct", "r4k_direct", "Gk_pred", "r4k_pred", "ncell_k",
         "q_pooled_micro", "Gamma_pooled_micro", "Gamma_boot_micro",
         "q_boot_micro", "Gamma_pooled_direct", "r4_pooled_direct",
         "Gamma_boot_direct", "r4_boot_direct", "q_pooled_direct",
         "Gamma_mixture", "r4_mixture", "mirror_resid",
         "coh_targets", "coh_mean", "coh_sem", "coh_n",
         "t_collect", "t_total"]


def main(Ls):
    out = {}
    print(f"{'L':>3} {'nblk':>5} {'q_pool':>8} {'Gam_mic':>9} {'sig':>7} "
          f"{'Gam_dir':>9} {'sig':>7} {'r4_dir':>8} {'sig':>7} "
          f"{'q_k range':>16} {'mirror_max':>11} {'t_total(s)':>10}")
    for L in Ls:
        d = np.load(f"{BASE}/overnight/b6_L{L}.npz", allow_pickle=True)
        for f in FIELDS:
            out[f"L{L}_{f}"] = d[f]
        out[f"L{L}_block_S"] = d["block_S"]
        out[f"L{L}_block_om"] = d["block_om"]
        nblk = len(d["ks"])
        print(f"{L:>3} {nblk:>5} {float(d['q_pooled_micro']):>8.4f} "
              f"{float(d['Gamma_pooled_micro']):>9.4f} "
              f"{float(d['Gamma_boot_micro'].std()):>7.4f} "
              f"{float(d['Gamma_pooled_direct']):>9.4f} "
              f"{float(d['Gamma_boot_direct'].std()):>7.4f} "
              f"{float(d['r4_pooled_direct']):>8.4f} "
              f"{float(d['r4_boot_direct'].std()):>7.4f} "
              f"[{float(d['qk'].min()):.3f},{float(d['qk'].max()):.3f}]"
              f"{'':>4} {float(np.max(np.abs(d['mirror_resid']))):>11.2e} "
              f"{float(d['t_total']):>10.1f}")
    out["Ls_completed"] = np.array(Ls)
    np.savez_compressed(f"{BASE}/overnight/b6_results.npz", **out)
    print(f"\nsaved {BASE}/overnight/b6_results.npz "
          f"({len(out)} arrays, Ls={Ls})")


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]])
