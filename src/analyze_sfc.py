"""
analyze_sfc.py
==============
Statistical analysis of Structure-Function Coupling (SFC) results.

For each pair of models, tests whether the difference in SFC is
statistically significant across subjects.

Steps:
  1. Load sfc_results.csv
  2. Fisher z-transform all r values  (z = arctanh(r))
     Using z before averaging is statistically more appropriate than
     averaging raw Pearson r directly.
  3. Report mean ± SD of z (and back-transformed mean r) per model
  4. All pairwise comparisons:
       - Wilcoxon signed-rank test (paired, non-parametric — primary)
       - Paired t-test (secondary, assumes normality of differences)
  5. Apply Bonferroni correction for 6 pairwise comparisons
  6. Report effect sizes (Cohen's d for paired differences)

Outputs:
  outputs/sfc/sfc_summary.csv        — mean, SD, n per model
  outputs/sfc/sfc_pairwise.csv       — all pairwise test results
  Console: formatted table

Usage:
  python src/analyze_sfc.py
  python src/analyze_sfc.py --sfc_csv outputs/sfc/sfc_results.csv
"""

import os
import argparse
import itertools
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, ttest_rel

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

DEFAULT_SFC_CSV = os.path.join(PROJECT_ROOT, "outputs", "sfc", "sfc_results.csv")
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "sfc")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fisher_z(r):
    """Fisher z-transform: z = arctanh(r). Clips r to avoid ±inf."""
    r_clipped = np.clip(r, -0.9999, 0.9999)
    return np.arctanh(r_clipped)


def inv_fisher_z(z):
    """Inverse Fisher z: r = tanh(z)."""
    return np.tanh(z)


def cohens_d_paired(a, b):
    """Cohen's d for paired differences: d = mean(a-b) / std(a-b)."""
    diff = a - b
    std  = np.std(diff, ddof=1)
    return float(np.mean(diff) / std) if std > 0 else float('nan')


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyze(sfc_csv, out_dir):
    df = pd.read_csv(sfc_csv)
    print(f"Loaded: {sfc_csv}  ({len(df)} subjects)\n")

    # Identify model columns (everything except subject_id)
    model_cols = [c for c in df.columns if c != "subject_id"]

    if not model_cols:
        print("ERROR: No model columns found in CSV.")
        return

    n_models = len(model_cols)
    n_comparisons = n_models * (n_models - 1) // 2
    bonferroni_alpha = 0.05 / n_comparisons

    # ---------- Per-model summary ----------
    print("=" * 70)
    print(f"{'MODEL':<48}  {'mean_r':>7}  {'SD_r':>7}  {'mean_z':>7}  {'SD_z':>7}  {'n':>4}")
    print("-" * 70)

    summary_rows = []
    z_data = {}  # model_col -> z-transformed array

    for col in model_cols:
        r_vals = df[col].dropna().values
        z_vals = fisher_z(r_vals)
        z_data[col] = r_vals  # keep r for paired tests; z used for reporting mean

        mean_z    = float(np.mean(z_vals))
        sd_z      = float(np.std(z_vals, ddof=1))
        mean_r_bt = float(inv_fisher_z(mean_z))   # back-transformed mean
        sd_r      = float(np.std(r_vals, ddof=1))
        n         = len(r_vals)

        # Shorten model name for display
        label = col.replace("model_A_", "A: ").replace("model_B_", "B: ") \
                   .replace("model_C_", "C: ").replace("model_D_", "D: ")

        print(f"  {label:<46}  {mean_r_bt:>7.4f}  {sd_r:>7.4f}  "
              f"{mean_z:>7.4f}  {sd_z:>7.4f}  {n:>4}")

        summary_rows.append({
            "model":       col,
            "n":           n,
            "mean_r":      round(mean_r_bt, 6),
            "sd_r":        round(sd_r, 6),
            "mean_z":      round(mean_z, 6),
            "sd_z":        round(sd_z, 6),
        })

    print("=" * 70)
    print(f"\n(mean_r = back-transformed from Fisher-z; SD_r = SD of raw r values)")
    print(f"Bonferroni-corrected α = 0.05 / {n_comparisons} = {bonferroni_alpha:.4f}\n")

    # ---------- Pairwise comparisons ----------
    print("=" * 70)
    print("PAIRWISE COMPARISONS  (Wilcoxon signed-rank, paired t-test)")
    print("-" * 70)

    header = (f"{'Pair':<35}  {'Δmean_r':>8}  {'W p-val':>10}  {'t p-val':>10}  "
              f"{'Cohen_d':>8}  {'sig*':>5}")
    print(header)
    print("-" * 70)

    pairwise_rows = []
    for col_a, col_b in itertools.combinations(model_cols, 2):
        # Align on subjects with valid data in both columns
        both = df[["subject_id", col_a, col_b]].dropna()
        r_a  = both[col_a].values
        r_b  = both[col_b].values
        n    = len(both)

        if n < 10:
            print(f"  {col_a} vs {col_b}: insufficient paired data (n={n})")
            continue

        delta_mean_r = float(np.mean(r_a) - np.mean(r_b))

        # Wilcoxon signed-rank test on raw r (or z — equivalent for monotone transform)
        w_stat, w_pval = wilcoxon(r_a, r_b)

        # Paired t-test on Fisher-z transformed values (more Gaussian)
        z_a = fisher_z(r_a)
        z_b = fisher_z(r_b)
        t_stat, t_pval = ttest_rel(z_a, z_b)

        d = cohens_d_paired(r_a, r_b)

        sig = "*" if w_pval < bonferroni_alpha else ""

        # Short pair label
        label_a = col_a.replace("model_", "").split("_")[0]
        label_b = col_b.replace("model_", "").split("_")[0]
        pair_label = f"{label_a} > {label_b}" if delta_mean_r >= 0 else f"{label_b} > {label_a}"

        full_pair = f"{col_a} vs {col_b}"
        short_pair = f"{pair_label:<35}"
        print(f"  {short_pair}  {delta_mean_r:>+8.4f}  {w_pval:>10.4e}  "
              f"{t_pval:>10.4e}  {d:>+8.3f}  {sig:>5}")

        pairwise_rows.append({
            "model_A":       col_a,
            "model_B":       col_b,
            "n_paired":      n,
            "delta_mean_r":  round(delta_mean_r, 6),
            "wilcoxon_stat": round(float(w_stat), 4),
            "wilcoxon_pval": float(w_pval),
            "ttest_stat":    round(float(t_stat), 4),
            "ttest_pval":    float(t_pval),
            "cohens_d":      round(d, 4),
            "bonferroni_sig": w_pval < bonferroni_alpha,
        })

    print("=" * 70)
    print(f"* significant after Bonferroni correction (α = {bonferroni_alpha:.4f})\n")

    # ---------- Save outputs ----------
    os.makedirs(out_dir, exist_ok=True)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(out_dir, "sfc_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Summary saved:  {summary_path}")

    pairwise_df = pd.DataFrame(pairwise_rows)
    pairwise_path = os.path.join(out_dir, "sfc_pairwise.csv")
    pairwise_df.to_csv(pairwise_path, index=False)
    print(f"Pairwise saved: {pairwise_path}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Statistical analysis of SFC results.")
    parser.add_argument("--sfc_csv", default=DEFAULT_SFC_CSV,
                        help="Path to sfc_results.csv")
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR,
                        help="Output directory for CSV results")
    args = parser.parse_args()

    if not os.path.exists(args.sfc_csv):
        print(f"ERROR: {args.sfc_csv} not found. Run compute_sfc.py first.")
        return

    analyze(args.sfc_csv, args.out_dir)


if __name__ == "__main__":
    main()
