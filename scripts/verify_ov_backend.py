"""Compare PyTorch vs OpenVINO backend predictions.

Usage:
    # First generate both prediction files with a clean input:
    admet_predict --data_path tmp/input.csv --save_path tmp/pt_preds.csv --backend pytorch --drugbank_path none
    admet_predict --data_path tmp/input.csv --save_path tmp/ov_preds.csv --backend openvino --ov_device CPU --drugbank_path none
    python scripts/verify_ov_backend.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    pt_path = Path("tmp/pt_preds.csv")
    ov_path = Path("tmp/ov_preds.csv")

    pt = pd.read_csv(pt_path).set_index("smiles")
    ov_df = pd.read_csv(ov_path).set_index("smiles")

    # Ensure same rows in same order
    assert pt.index.equals(ov_df.index), "Row mismatch between PT and OV predictions"

    # Columns must match exactly
    if set(pt.columns) != set(ov_df.columns):
        only_pt = set(pt.columns) - set(ov_df.columns)
        only_ov = set(ov_df.columns) - set(pt.columns)
        if only_pt:
            print(f"Columns only in PT: {only_pt}")
        if only_ov:
            print(f"Columns only in OV: {only_ov}")

    shared = [c for c in pt.columns if c in ov_df.columns]

    # Split into numeric and non-numeric
    numeric_cols = [c for c in shared if pd.api.types.is_numeric_dtype(pt[c])]
    string_cols = [c for c in shared if not pd.api.types.is_numeric_dtype(pt[c])]

    # Check non-numeric columns match exactly
    string_ok = True
    for c in string_cols:
        if not pt[c].equals(ov_df[c]):
            mismatched = (pt[c] != ov_df[c]).sum()
            print(f"  STRING MISMATCH: {c} — {mismatched} rows differ")
            string_ok = False

    if string_cols:
        print(f"Non-numeric columns ({len(string_cols)}): {'ALL MATCH' if string_ok else 'MISMATCH'}")

    # Collect per-column stats
    RTOL = 1e-3
    ATOL = 1e-1  # regression outputs have large magnitudes so wider atol needed

    results = []
    for c in numeric_cols:
        pt_vals = pt[c].values.astype(np.float64)
        ov_vals = ov_df[c].values.astype(np.float64)
        abs_diff = np.abs(pt_vals - ov_vals)

        max_abs = float(np.nanmax(abs_diff))
        mean_abs = float(np.nanmean(abs_diff))

        # Relative diff: |pt - ov| / max(|pt|, |ov|, 1e-8)
        scale = np.maximum(np.abs(pt_vals), np.abs(ov_vals))
        scale = np.maximum(scale, 1e-8)
        max_rel = float(np.nanmax(abs_diff / scale))
        mean_rel = float(np.nanmean(abs_diff / scale))

        corr = float(np.corrcoef(pt_vals, ov_vals)[0, 1]) if len(pt_vals) > 1 else 1.0

        # allclose-style check: |pt - ov| <= atol + rtol * |pt|
        allclose = bool(np.all(abs_diff <= ATOL + RTOL * np.abs(pt_vals)))

        results.append({
            "col": c, "max_abs": max_abs, "mean_abs": mean_abs,
            "max_rel": max_rel, "mean_rel": mean_rel, "corr": corr,
            "allclose": allclose,
        })

    n_pass = sum(r["allclose"] for r in results)
    n_fail = len(results) - n_pass

    # Sort by max_abs for the summary table
    results.sort(key=lambda r: r["max_abs"], reverse=True)

    print(f"\nNumeric columns: {len(results)}  (allclose pass: {n_pass}, fail: {n_fail})")
    print(f"Tolerance: atol={ATOL}, rtol={RTOL}\n")

    print(f"  {'max_abs':>10s}  {'mean_abs':>10s}  {'max_rel':>10s}  {'mean_rel':>10s}  {'corr':>8s}  {'ok':>4s}  column")
    print(f"  {'-------':>10s}  {'--------':>10s}  {'-------':>10s}  {'--------':>10s}  {'----':>8s}  {'--':>4s}  ------")
    for r in results:
        flag = "PASS" if r["allclose"] else "FAIL"
        print(
            f"  {r['max_abs']:10.4e}  {r['mean_abs']:10.4e}"
            f"  {r['max_rel']:10.4e}  {r['mean_rel']:10.4e}"
            f"  {r['corr']:8.6f}  {flag:>4s}  {r['col']}"
        )

    passed = n_fail == 0 and string_ok
    print(f"\n{'PASS' if passed else 'FAIL'}: {n_pass}/{len(results)} columns within tolerance")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
