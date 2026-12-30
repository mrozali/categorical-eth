#!/bin/sh
# verify.sh: one-command check of the numerical claims and the figures of "Categorical eigenstate thermalization".
#
# usage: ./verify.sh [quick|full] [--only TEXT] [--list] [--keep] [-h]
#
#   quick       (default) Reruns the checks of code/checks/ that need no data or only the small files stored in the
#               repository (archive "git" in data/MANIFEST.tsv), and the three scripts of supplementary/walkthrough/,
#               and compares each output with the saved output next to the script (<name>_output.txt). It runs in a
#               few minutes on a laptop.
#   full        Reruns every check that has a saved output and every figure and table script of
#               code/figure-reproduction/. It needs the data tree: set CATETH_DATA to a folder that holds the
#               unpacked archives (python data/fetch_data.py all), see data/README.md. It can take an hour.
#   --only TEXT Run only the checks and scripts whose name contains TEXT, from the full list whatever the mode.
#   --list      Print the checks of the chosen mode and stop.
#   --keep      Keep the fresh outputs (the directory is printed). Otherwise they are kept only when something fails.
#
# Environment: PYTHON names the interpreter (default python3, packages as in environment/requirements.txt).
#
# What is compared. For each check the fresh output is compared line by line with the saved output, with
# code/compare_outputs.py: timings are ignored and numbers are compared with a tolerance (absolute 1e-9, relative
# 1e-6), so that a residual of 3e-16 against 1e-15 is not a difference. A number that a saved output gives as
# <basis-dependent> is not compared: it depends on an arbitrary choice of the eigensolver (the phase of an eigenvector,
# the basis of a degenerate eigenspace) and differs between machines. A number given as <basis-dependent V +- T>
# depends on such a choice only slightly, and the fresh value is compared with V within the absolute tolerance T.
# A check is reported OK, DIFF (a line differs from the saved output) or FAIL (an error or a failure report in the
# fresh output). A figure or table script is reported OK if it exits with status 0 and writes its output file. For
# the figures that also exist in paper/figures/ the line says whether the pixels at 50 dpi agree (needs pdftoppm,
# information only), and for the S3 table files it says whether they are byte-identical to
# supplementary/note/s3c_tables/.
#
# The exit status is 0 if every check passed, 1 if any check failed or differed, 2 for a usage or setup error.

# The whole program is the function main, called on the last line. The shell therefore reads the complete file before
# anything runs, and editing or syncing the file during a long run does no harm.

set -u

HERE=$(cd "$(dirname "$0")" && pwd -P) || exit 2
CODE="$HERE/code"

# The checks. Fields: tier|directory below code/|script|arguments.
# tier q: quick and full, tier f: full only. Arguments are those of the saved outputs (code/checks/README.md).
# A directory that starts with ../ is relative to code/ (the walkthrough scripts of supplementary/walkthrough/).
# A comma separates several runs whose saved output is the concatenation of their outputs.
# The quick run measures the two-cap operator at L = 16. The full run also
# reruns the direct and covariance calculations through L = 20.
# The separate dense check_fib_single_cap_gamma.py run at L = 18 (10 GB, 9 min), the L = 20 runs of the two
# fidelity-susceptibility checks (12 and 5 min, 4.6 GB) and the part of check_fib_defect_operators.py at L = 18 (35 min, 18 GB) are not run either,
# their saved outputs are check_fib_*_L18_output.txt and check_fib_*_L20_output.txt. Several sizes in one run are joined by + (a comma separates runs).
MANIFEST='
q|checks|check_derivations.py|
q|checks|check_we_relations_groups.py|
q|checks|check_we_relations_fib.py|8 10 12
q|checks|check_dg_fusion_multiplicities.py|
q|checks|check_cg_from_FR_fib.py|
q|checks|check_qmatrix_caps.py|
q|checks|check_qmatrix_projector.py|
q|checks|check_cmatrix.py|
q|checks|check_intertwiner_exact.py|6 7 8 9 10 11 12
q|checks|check_monodromy_covariance.py|
q|checks|check_projector_orbit.py|
q|checks|check_mat2_identity.py|8 10 12 14
q|checks|check_mat2_identity_extra_words.py|8 10 12
q|checks|check_mat2_cross_products.py|
q|checks|check_mat2_imag_part.py|
q|checks|check_mat2_imag_part_words.py|
q|checks|check_mat2_chiral_pairing.py|
q|checks|check_mat2_phase_alignment.py|
q|checks|check_string_commutators.py|
q|checks|check_rank_one_identity.py|
q|checks|check_string_diag_agreement.py|
q|checks|check_sector_spread.py|
q|checks|check_twstr_ratios.py|
q|checks|check_fs_table.py|
q|checks|check_fs_table_rebuild.py|
q|checks|check_fs_tails.py|
q|checks|check_fs_tails_L22_L24.py|
q|checks|check_s3clean_charged_tests.py|
q|checks|check_s3clean_disorder_tests.py|
q|checks|check_typeIII_clean_tests.py|
q|checks|check_dual_chains.py|8,10
q|checks|check_five_sector_diag.py|
q|checks|check_s3_kappa_closed_form.py|
q|checks|check_fib_csb_endpoint.py|
q|checks|check_fib_variance_ratio.py|
q|checks|check_fib_doublet_closed_forms.py|
q|checks|check_fib_charge_phases.py|6 8 10 12 14
q|checks|check_fib_twstr_histogram_gamma.py|
q|checks|check_fib_trace_ratio.py|
q|checks|check_fib_trace_ratio_momentum.py|
q|checks|check_fib_kappa_fixed_position.py|
q|checks|check_sff_text_numbers.py|
q|checks|check_fib_fig_main_ratio_numbers.py|
q|checks|check_fib_wrapped_line_cost.py|
q|checks|check_fib_charged_diagonal.py|
q|checks|check_fib_lambda2_temperley_lieb.py|
q|checks|check_fib_twisted_antiunitary.py|
q|checks|check_fib_gamma_doublet.py|16
q|checks|check_fib_single_cap_gamma.py|14 16
q|checks|check_fib_dressing_summary.py|
q|checks|check_typeIII_finetuned_point.py|8 10 12 14 16
q|../supplementary/walkthrough|walk_fibonacci.py|
q|../supplementary/walkthrough|walk_s3.py|
q|../supplementary/walkthrough|walk_typeIII.py|
f|checks|check_s3clean_tests.py|
f|checks|check_boundary_spin_grades.py|12 14 16
f|checks|check_level_by_level_fs.py|16 18
f|checks|check_chirality_ratio.py|
f|checks|check_mat2_identity_cached.py|
f|checks|check_wm_splitting.py|
f|checks|check_doublet_omega0.py|14,16,18
f|checks|check_doublet_q.py|14 16 18 20
f|checks|check_clcg.py|
f|checks|check_fib_mat2_identity_L6_18.py|
f|checks|check_fib_dressing_independence.py|16,18,20
f|checks|check_fib_string_length.py|
f|checks|check_fib_gap_ratios.py|
f|checks|check_sff_fib_merged.py|
f|checks|check_fib_outlier_scan.py|
f|checks|check_fib_diag_exponent.py|
f|checks|check_fib_fs_all_sectors.py|16+18
f|checks|check_fib_fs_regularized_mean.py|16+18
f|checks|check_fib_integrable_degeneracies.py|
f|checks|check_fib_integrable_exponent.py|
f|checks|check_fib_dynamics.py|
f|checks|check_fib_defect_operators.py|12+14+16 16 14+16+18
f|checks|check_fib_forbidden_channels.py|12+14
f|checks|check_s3_text_numbers.py|
f|checks|check_s3_potts_no_nnn.py|
f|checks|check_s3_momentum_transfer.py|9 10
f|checks|check_typeIII_plateau.py|
f|s3|s3clean_rare_scan.py|
f|s3|s3clean_disorder_table.py|
f|checks|check_typeIII_text_numbers.py|
'
# The figure and table scripts of code/figure-reproduction/ (full mode only), each with the file it writes.
FIGURES='
fig_typeIII_frameswap.py|tIIIc_frameswap.pdf
fig_typeIII_naive_frame.py|tIIIc_naive_frame.pdf
fig_s3_diag.py|s3c_diag.pdf
fig_s3_compensated.py|s3c_compensated.pdf
fig_s3_spectral.py|s3c_spectral.pdf
fig_s3_charged_omega.py|s3c_charged_omega.pdf
fig_sectorstats.py|eth_fig_sectorstats_sm.pdf
fig_sff.py|eth_fig_sff3_sm.pdf
fig_diag.py|eth_fig_diag_sm.pdf
fig_fluct.py|eth_fig_fluct_sm.pdf
fig_sectors.py|eth_fig_sectors_sm.pdf
fig_wrapping.py|eth_fig_wrapping_sm.pdf
fig_offdiag.py|eth_fig_offdiag_sm.pdf
fig_f2.py|eth_fig_f2_sm.pdf
fig_string.py|eth_fig_string_sm.pdf
fig_twstr.py|eth_fig_twstr_sm.pdf
fig_main_ratio.py|eth_fig_ratio.pdf
fig_s3_levels.py|eth_fig_s3_levels_sm.pdf
fig_sff_fib.py|eth_fig_sff_fib_sm.pdf
tab_s3_r.py|s3c_tables/tab_r.tex
tab_s3_diag.py|s3c_tables/tab_diag.tex
tab_s3_sigmad.py|s3c_tables/tab_sigmad.tex
tab_s3_exponent.py|s3c_tables/tab_exponent.tex
tab_s3_gamma_neutral.py|s3c_tables/tab_gamma_neutral.tex
tab_s3_charged.py|s3c_tables/tab_charged.tex
tab_s3_chargeddiag.py|s3c_tables/tab_chargeddiag.tex
tab_s3_rare.py|s3c_tables/tab_rare.tex
tab_s3_disorder.py|s3c_tables/tab_disorder.tex
tab_fs.py|tab_fs.txt
tab_sweep.py|tab_sweep.txt
tab_summary.py|eth_analysis.md
'

# ---------------------------------------------------------------------------------------
say() { printf '%s\n' "$*"; }

usage() {
    sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'
}

selected() {  # prints the checks of the chosen mode: tier|dir|script|args
    printf '%s\n' "$MANIFEST" | while IFS='|' read -r tier dir script args; do
        case "$tier" in q|f) ;; *) continue ;; esac
        if [ -n "$ONLY" ]; then
            case "$dir/$script" in *"$ONLY"*) ;; *) continue ;; esac
        elif [ "$MODE" = quick ] && [ "$tier" != q ]; then
            continue
        fi
        printf '%s|%s|%s|%s\n' "$tier" "$dir" "$script" "$args"
    done
}

selected_figures() {  # figure and table scripts (full mode, or --only)
    if [ "$MODE" != full ] && [ -z "$ONLY" ]; then return; fi
    printf '%s\n' "$FIGURES" | while IFS='|' read -r script out; do
        [ -n "$script" ] || continue
        if [ -n "$ONLY" ]; then
            case "$script" in *"$ONLY"*) ;; *) continue ;; esac
        fi
        printf '%s|%s\n' "$script" "$out"
    done
}

cleanup() {
    if [ "$KEEP" -eq 1 ] || [ "$N_BAD" -gt 0 ]; then
        say "Fresh outputs and logs are in $WORK"
    else
        rm -rf "$WORK"
    fi
}

add_row() {  # status seconds name message
    ar_msg=$(printf '%s' "$4" | tr '|' '/')
    printf '%s|%s|%s|%s\n' "$1" "$2" "$3" "$ar_msg" >> "$ROWS"
    N_ROWS=$((N_ROWS + 1))
    if [ "$1" != OK ]; then N_BAD=$((N_BAD + 1)); fi
}

fmt_time() {  # seconds -> "N s" or "M min S s"
    if [ "$1" -ge 120 ]; then
        printf '%d min %d s' $(($1 / 60)) $(($1 % 60))
    else
        printf '%d s' "$1"
    fi
}

# ---------------------------------------------------------------------------------------
python_checks() {
    say "== Checks ($MODE), interpreter: $PYTHON =="
    if ! command -v "$PYTHON" > /dev/null 2>&1; then
        say "verify.sh: interpreter '$PYTHON' not found, set PYTHON" >&2
        add_row FAIL 0 "python" "interpreter not found"
        return
    fi
    if ! "$PYTHON" -B -c 'import numpy, scipy, matplotlib, numba, sympy' > /dev/null 2>&1; then
        say "verify.sh: numpy, scipy, matplotlib, numba or sympy is missing, install environment/requirements.txt" >&2
        add_row FAIL 0 "python: packages" "a package of environment/requirements.txt is missing"
        return
    fi
    "$PYTHON" -B -c 'import sys, numpy, scipy; print("  python %s, numpy %s, scipy %s" % (sys.version.split()[0], numpy.__version__, scipy.__version__))'
    total=$(selected | wc -l | tr -d ' ')
    n=0
    selected > "$WORK/selected"
    while IFS='|' read -r tier dir script args; do
        n=$((n + 1))
        name="$dir/$script"
        base=${script%.py}
        saved="$CODE/$dir/${base}_output.txt"
        fresh="$WORK/$(printf '%s' "$name" | tr '/.' '__').out"
        printf '  [%2d/%d] %s %s\n' "$n" "$total" "$name" "$args"
        : > "$fresh"
        rc=0
        t0=$(date +%s)
        while IFS= read -r one; do
            # shellcheck disable=SC2086
            ( cd "$HERE" && "$PYTHON" -B "$CODE/$dir/$script" $one ) < /dev/null >> "$fresh" 2>&1
            r=$?
            if [ "$r" -ne 0 ]; then rc=$r; fi
        done << ARGS_EOF
$(printf '%s\n' "$args" | tr ',' '\n')
ARGS_EOF
        dt=$(( $(date +%s) - t0 ))
        if [ "$rc" -ne 0 ]; then
            add_row FAIL "$dt" "$name" "exit status $rc"
            say "         FAIL, exit status $rc, last lines of the output:"
            tail -n 12 "$fresh" | sed 's/^/           | /'
            continue
        fi
        if [ ! -f "$saved" ]; then
            add_row FAIL "$dt" "$name" "no saved output ${saved##*/}"
            say "         FAIL, no saved output to compare with"
            continue
        fi
        cmp_out=$("$PYTHON" -B "$CODE/compare_outputs.py" "$saved" "$fresh")
        crc=$?
        first=$(printf '%s\n' "$cmp_out" | head -n 1)
        status=${first%% *}
        case "$status" in OK|DIFF|FAIL) ;; *) status=FAIL ;; esac
        if [ "$crc" -ne 0 ] && [ "$status" = OK ]; then status=FAIL; fi
        add_row "$status" "$dt" "$name" "${first#* }"
        say "         $first ($(fmt_time "$dt"))"
        if [ "$status" != OK ]; then
            printf '%s\n' "$cmp_out" | tail -n +2 | sed 's/^/        /'
        fi
    done < "$WORK/selected"
}

figure_scripts() {
    selected_figures > "$WORK/figures"
    total=$(wc -l < "$WORK/figures" | tr -d ' ')
    [ "$total" -gt 0 ] || return 0
    say "== Figure and table scripts, interpreter: $PYTHON =="
    n=0
    while IFS='|' read -r script out; do
        n=$((n + 1))
        printf '  [%2d/%d] figure-reproduction/%s\n' "$n" "$total" "$script"
        log="$WORK/fig_${script%.py}.out"
        t0=$(date +%s)
        ( cd "$HERE" && "$PYTHON" -B "$CODE/figure-reproduction/$script" ) < /dev/null > "$log" 2>&1
        r=$?
        dt=$(( $(date +%s) - t0 ))
        gen="$CODE/figure-reproduction/generated/$out"
        if [ "$r" -ne 0 ]; then
            add_row FAIL "$dt" "$script" "exit status $r"
            say "         FAIL, exit status $r, last lines of the output:"
            tail -n 12 "$log" | sed 's/^/           | /'
        elif [ ! -f "$gen" ]; then
            add_row FAIL "$dt" "$script" "output $out not written"
            say "         FAIL, $out not written"
        else
            note=""
            ref="$HERE/paper/figures/$out"
            if [ -f "$ref" ] && command -v pdftoppm > /dev/null 2>&1; then
                pdftoppm -r 50 -png "$gen" "$WORK/new_$$" > /dev/null 2>&1
                pdftoppm -r 50 -png "$ref" "$WORK/ref_$$" > /dev/null 2>&1
                if cmp -s "$WORK/new_$$-1.png" "$WORK/ref_$$-1.png"; then note=", pixels at 50 dpi identical to paper/figures"; else note=", pixels at 50 dpi differ from paper/figures"; fi
                rm -f "$WORK"/new_$$* "$WORK"/ref_$$*
            fi
            case "$out" in
                s3c_tables/*)
                    if cmp -s "$gen" "$HERE/supplementary/note/$out"; then note=", identical to supplementary/note/$out"; else note=", differs from supplementary/note/$out"; fi
                    ;;
            esac
            add_row OK "$dt" "$script" "wrote $out$note"
            say "         OK, wrote $out$note ($(fmt_time "$dt"))"
        fi
    done < "$WORK/figures"
}

# ---------------------------------------------------------------------------------------
main() {
    MODE=quick
    ONLY=
    LIST=0
    KEEP=0

    while [ $# -gt 0 ]; do
        case "$1" in
            quick|full) MODE=$1 ;;
            --only)
                if [ $# -lt 2 ]; then echo "verify.sh: --only needs an argument" >&2; return 2; fi
                shift
                ONLY=$1
                ;;
            --list) LIST=1 ;;
            --keep) KEEP=1 ;;
            -h|--help) usage; return 0 ;;
            *) echo "verify.sh: unknown argument: $1" >&2; usage >&2; return 2 ;;
        esac
        shift
    done

    PYTHON=${PYTHON:-python3}
    case "$PYTHON" in
        */*)
            # make a relative interpreter path absolute, the checks run in other directories
            if pdir=$(cd "$(dirname "$PYTHON")" 2> /dev/null && pwd -P); then
                PYTHON="$pdir/$(basename "$PYTHON")"
            fi
            ;;
    esac

    # Work from the folder of this script, whatever the directory it was started from.
    cd "$HERE" || return 2

    if [ "$LIST" -eq 1 ]; then
        selected | while IFS='|' read -r tier dir script args; do
            printf '%-3s %s/%s %s\n' "$tier" "$dir" "$script" "$args"
        done
        selected_figures | while IFS='|' read -r script out; do
            printf '%-3s figure-reproduction/%s\n' f "$script"
        done
        return 0
    fi

    [ -d "$CODE" ] || { echo "verify.sh: $CODE not found" >&2; return 2; }
    if [ "$MODE" = full ] && [ -z "${CATETH_DATA:-}" ]; then
        echo "verify.sh: full mode needs the data tree, set CATETH_DATA (see data/README.md)" >&2
        return 2
    fi
    if [ -n "${CATETH_DATA:-}" ] && [ ! -d "$CATETH_DATA" ]; then
        echo "verify.sh: CATETH_DATA=$CATETH_DATA is not a folder" >&2
        return 2
    fi

    WORK=$(mktemp -d "${TMPDIR:-/tmp}/catethverify.XXXXXX") || return 2
    ROWS="$WORK/rows"
    : > "$ROWS"
    N_BAD=0
    N_ROWS=0
    START=$(date +%s)
    trap cleanup EXIT
    trap 'exit 130' INT TERM

    export PYTHONDONTWRITEBYTECODE=1
    export MPLBACKEND=Agg

    python_checks
    figure_scripts

    END=$(date +%s)
    say ""
    say "== Summary (mode $MODE) =="
    awk -F'|' '{ printf "  %-5s %8s s  %-44s %s\n", $1, $2, $3, $4 }' "$ROWS"
    say ""
    if [ "$N_ROWS" -eq 0 ]; then
        say "Nothing was run."
        return 2
    elif [ "$N_BAD" -eq 0 ]; then
        say "RESULT: all $N_ROWS checks passed in $(fmt_time $((END - START)))"
        return 0
    else
        say "RESULT: $N_BAD of $N_ROWS checks failed or differ, total time $(fmt_time $((END - START)))"
        return 1
    fi
}

main "$@"; exit $?
