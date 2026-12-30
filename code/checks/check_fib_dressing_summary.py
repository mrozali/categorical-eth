"""Summary of check_fib_dressing_independence.py: collects the spread across the eight dressings, per L, from the saved output of that check
(check_fib_dressing_independence_output.txt in this folder, the runs for L = 16, 18, 20 one after the other).  No computation.
Usage (repository root): python code/checks/check_fib_dressing_summary.py  Prints the combination R = (I_mm - I_pp)/I_pm and each
individual I_ab (raw w, and per unit |w|^2): std/mean across the eight dressings, and max/min."""
import re, os
HERE = os.path.dirname(os.path.abspath(__file__))
rows = {}
L = None
for line in open(os.path.join(HERE, "check_fib_dressing_independence_output.txt")):
    mL = re.match(r"L=(\d+) r=\d+: 16 ops built", line)
    if mL: L = int(mL.group(1))
    if L is not None:
        m = re.match(r"\s+(R = \(Imm-Ipp\)/Ipm|I_pp \(raw w\)|I_mm \(raw w\)|I_pm \(raw w\)|I_pp / \|w\|\^2 \(unit-norm w\)|I_mm / \|w\|\^2 \(unit-norm w\)|I_pm / \|w\|\^2 \(unit-norm w\))\s+min\s+(\S+)\s+max\s+(\S+)\s+std\s+(\S+)\s+std/mean\s+(\S+)\s+max/min\s+(\S+)", line)
        if m: rows.setdefault(m.group(1), {})[L] = tuple(float(x) for x in m.groups()[1:])
print("Spread across the eight dressings of the plateau mean.  entries: std/mean (max/min)    [R: also absolute std and range]")
print(f"{'quantity':36s}" + "".join(f"{'L='+str(L):>18s}" for L in (16, 18, 20)))
for name, d in rows.items():
    print(f"{name:36s}" + "".join(f"{d[L][3]:>10.3f} ({d[L][4]:.2f})".rjust(18) for L in (16, 18, 20)))
d = rows["R = (Imm-Ipp)/Ipm"]
print("\nCombination R: absolute std across dressings " + ", ".join(f"L={L}: {d[L][2]:.3f}" for L in (16, 18, 20)) + "; range " + ", ".join(f"L={L}: {d[L][0]:.3f}-{d[L][1]:.3f}" for L in (16, 18, 20)))
print("Paper text (Letter, subsection \"Clebsch--Gordan structure\", paragraph \"The diagonal term\"): the spread across dressings falls to 0.06 at L=20, while the individual I_ab do not converge.")
print("Comparison: the std of R across the dressings is " + ", ".join(f"{d[L][2]:.3f} (L={L})" for L in (16, 18, 20)) + ", so it is not monotone in L and is 0.063 at L=20. "
      "The relative spread of the individual I_ab across dressings (std/mean) is " + f"{min(v[L][3] for k, v in rows.items() if k.startswith('I_') for L in (16, 18, 20)):.2f} to {max(v[L][3] for k, v in rows.items() if k.startswith('I_') for L in (16, 18, 20)):.2f}" + " over L = 16, 18, 20 (all I_ab, raw and per unit |w|^2).")
