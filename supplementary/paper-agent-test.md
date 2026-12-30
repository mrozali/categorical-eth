# Reader checks

Use the [Letter](../paper/categorical_eth_prl.pdf) for the claims and the [technical note](note/categorical_eth_note.pdf) for details. Run the commands from the repository root with the [Python environment](../environment/README.md). These examples need only the files in the repository.

| Question | Where to look | Calculation |
|---|---|---|
| What replaces ordinary symmetry sectors? | The categorical ETH ansatz in the Letter and the proof in S1 | `python supplementary/walkthrough/walk_fibonacci.py` |
| Which normalization gives the golden ratio? | S5.4, “Normalization” | `python code/checks/check_fib_trace_ratio.py` |
| What fixes the phase of the reverse transition? | (S45), (S47) and Table S3. Reversing the crossing conjugates the phase. | `python code/checks/check_cg_from_FR_fib.py` |
| Why are neutral matrix elements equal in W₋ and W₁? | The intertwiner in (S35) | `python code/checks/check_intertwiner_exact.py 6 8 10` |
| How can one check the frequency dependence in Fig. 2? | [Figure and table map](../code/figure-reproduction/README.md) | `python code/checks/check_fib_fig_main_ratio_numbers.py` |
| Which trace difference isolates the charged diagonal? | (S52) compares W₋ with W₁. The comparison with W₊ follows (S53). | `python code/checks/check_fib_charged_diagonal.py` |
| How is the magnitude ratio at L = 20 measured? | [Defect-operator calculation](../code/checks/doublet/README.md) | `python code/checks/check_doublet_q.py 20` |
