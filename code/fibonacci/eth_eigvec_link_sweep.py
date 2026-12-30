"""Link-basis eigenvector statistics along the lambda sweep (W-, L=18, central half):
PR/D (mean, relative width, 5th pct), kurtosis of scaled components, P(x>10);
resolved-basis PR/D alongside for the comparison.  Feeds tab:sweep.
Run from code/: python eth_eigvec_link_sweep.py
"""
import sys, io, contextlib
src = open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "eth_eigvec_basis.py")).read().split("pt_tail =")[0]   # reuse run() only
exec(src)
print(f"{'lam':>5} | {'link PR/D':>9} {'rel.w':>6} {'5th pct':>7} {'kurt':>6} {'P(x>10)':>8} | {'res PR/D':>8} {'kurt':>6}")
for lam in (0.0, 0.02, 0.1, 0.35, 0.8, 1.25):
    o = run(lam); l = o["link"]; r = o["resolved"]
    print(f"{lam:5.2f} | {l['PR']:9.3f} {l['PRstd']:6.3f} {l['PR5']:7.3f} {l['kurt']:6.2f} {l['tail10']:8.5f} | {r['PR']:8.3f} {r['kurt']:6.2f}")
    sys.stdout.flush()
