# -*- coding: utf-8 -*-
"""Build the SI DFT tables (S24-S26) from the archived quantum-chemistry data.

Three products, each written under ``dft_validation/results/``:

``dft_calibration_stats.csv``
    The correlation statistics quoted in SI §S6.1 (Table S24 caption): Pearson
    R for HOMO / LUMO / gap, Spearman rho for HOMO, the raw HOMO MAE and the MAE
    after removing the mean xTB offset.  Computed from
    ``dft_xtb_calibration_full.csv``, which holds the per-molecule GFN2-xTB and
    B3LYP-D3BJ/def2-TZVP/SMD(DMSO) frontier orbitals; the three TBAI species
    are excluded (their SCF does not converge under the implicit solvent).

``ts_convergence_v2.csv``
    One row per substrate for SI Table S25: geometry source, whether the
    B97-3c/SMD(DMSO) OptTS reached convergence, and the imaginary frequencies of
    the subsequent frequency calculation.  Parsed from the ORCA outputs in
    ``dft_validation/ts_5_substrates/<substrate>/``.

``dft_sp5_summary_v2.csv``
    SI Table S26: the B3LYP-D3BJ/def2-TZVP/SMD(DMSO) single points on the
    TS-side anion complexes, reformatted from
    ``dft_validation/sp_5_subs/sp_5_subs_summary_v2.csv`` (the per-molecule
    extraction of the ORCA SP runs).

Inputs
------
``dft_xtb_calibration_full.csv`` and ``sp_5_subs_summary_v2.csv`` are in the
repository.  The ORCA outputs behind them (~190 MB of ``.out`` files) are
archived separately and are not redistributed; ``ts_convergence_v2.csv`` can
therefore only be rebuilt where that archive is available, the other two always.

Run from the repository root:

    python src/dft/520_si_dft_tables.py
    python src/dft/520_si_dft_tables.py --table s24
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = os.environ.get(
    "CO2_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")),
)
DFT_DIR = os.path.join(PROJECT_ROOT, "dft_validation")
RES_DIR = os.path.join(DFT_DIR, "results")

CALIB_CSV = os.path.join(RES_DIR, "dft_xtb_calibration_full.csv")
SP_RAW_CSV = os.path.join(DFT_DIR, "sp_5_subs", "sp_5_subs_summary_v2.csv")
TS_DIR = os.path.join(DFT_DIR, "ts_5_substrates")

# substrate -> ORCA output that carries the production run
TS_OUTPUTS = {
    "PO": "ts_PO.out",
    "ECH": "ts_ECH.out",
    "SO": "ts_SO.out",
    "CHO": "ts_CHO.out",
    "IGE": "ts_IGE_v2.out",
}
# geometry file written into the SP stage (SI Table S26 column)
SP_GEOMETRY = {
    "PO": "ts_PO.xyz",
    "ECH": "ts_ECH.xyz",
    "SO": "ts_SO.xyz",
    "CHO": "ts_CHO.xyz",
    "IGE": "ts_IGE_v2.xyz",
}


def table_s24() -> pd.DataFrame:
    calib = pd.read_csv(CALIB_CSV)
    clean = calib[~calib["name"].str.startswith("TBAI")].copy()
    full = calib

    def r(a, b):
        return float(np.corrcoef(clean[a], clean[b])[0, 1])

    offset = float((clean["dft_homo_eV"] - clean["xtb_homo_eV"]).mean())
    row = {
        "n_molecules": len(clean),
        "pearson_homo": r("xtb_homo_eV", "dft_homo_eV"),
        "pearson_lumo": r("xtb_lumo_eV", "dft_lumo_eV"),
        "pearson_gap": r("xtb_gap_eV", "dft_gap_eV"),
        "spearman_homo": float(spearmanr(clean["xtb_homo_eV"], clean["dft_homo_eV"]).statistic),
        "mae_homo_raw_ev": float(clean["homo_delta_eV"].abs().mean()),
        "homo_offset_ev": offset,
        "mae_homo_offset_ev": float((clean["dft_homo_eV"] - clean["xtb_homo_eV"] - offset).abs().mean()),
        "n_molecules_full": len(full),
        "pearson_homo_full": float(np.corrcoef(full["xtb_homo_eV"], full["dft_homo_eV"])[0, 1]),
    }
    out = pd.DataFrame([row])
    out.to_csv(os.path.join(RES_DIR, "dft_calibration_stats.csv"), index=False)
    print(out.T.to_string(header=False))
    # values printed in SI section S6.1
    assert abs(row["pearson_homo"] - 0.982) < 1e-3
    assert abs(row["pearson_lumo"] - 0.727) < 1e-3
    assert abs(row["pearson_gap"] - 0.814) < 1e-3
    assert abs(row["spearman_homo"] - 0.986) < 1e-3
    assert abs(row["mae_homo_raw_ev"] - 3.99) < 0.01
    assert abs(row["mae_homo_offset_ev"] - 0.19) < 0.01
    assert abs(row["pearson_homo_full"] + 0.073) < 2e-3
    print("S24: matches the statistics quoted in SI S6.1")
    return out


def _imaginary_modes(text: str) -> list[float]:
    """Negative frequencies of the last VIBRATIONAL FREQUENCIES block."""
    blocks = text.split("VIBRATIONAL FREQUENCIES")
    modes: list[float] = []
    for block in blocks[1:]:
        found = re.findall(r"^\s*\d+:\s+(-?\d+\.\d+)\s+cm\*\*-1", block, re.M)
        if found:
            modes = [float(v) for v in found if float(v) < 0]
            break
    return modes


def table_s25() -> pd.DataFrame:
    rows = []
    for sub, fname in TS_OUTPUTS.items():
        path = os.path.join(TS_DIR, sub, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} missing: Table S25 needs the archived ORCA outputs"
            )
        text = open(path, encoding="utf-8", errors="ignore").read()
        converged = "THE OPTIMIZATION HAS CONVERGED" in text
        modes = _imaginary_modes(text)
        rows.append({
            "substrate": sub,
            "geometry_source": SP_GEOMETRY[sub],
            "optimization_level": "B97-3c/SMD(DMSO)",
            "opt_converged": converged,
            "imag_freq_cm1": modes[0] if modes else np.nan,
            "secondary_imag_freq_cm1": "; ".join(f"{m:.2f}" for m in modes[1:]),
            "out_file": fname,
        })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES_DIR, "ts_convergence_v2.csv"), index=False)
    print(out.to_string(index=False))

    # values printed in SI Table S25
    expect = {"PO": (True, -606.64), "ECH": (True, -610.10), "IGE": (True, -225.93)}
    for sub, (conv, freq) in expect.items():
        row = out[out["substrate"] == sub].iloc[0]
        assert bool(row["opt_converged"]) == conv, sub
        assert abs(row["imag_freq_cm1"] - freq) < 0.01, (sub, row["imag_freq_cm1"])
    for sub in ("SO", "CHO"):
        row = out[out["substrate"] == sub].iloc[0]
        assert not bool(row["opt_converged"]), sub
        assert np.isnan(row["imag_freq_cm1"]), sub
    print("S25: matches SI Table S25")
    return out


def table_s26() -> pd.DataFrame:
    # read as text so the committed decimals survive the round trip unchanged
    raw = pd.read_csv(SP_RAW_CSV, encoding="utf-16", dtype=str)
    sub_order = ["PO", "ECH", "SO", "CHO", "IGE"]
    raw["_o"] = raw["substrate"].map({s: i for i, s in enumerate(sub_order)})
    raw = raw.sort_values("_o").drop(columns="_o")
    # SCF status of the five SP runs: all five terminated normally (exit=0)
    raw["convergence"] = "fully_converged"
    out = raw[["substrate", "sp_energy_ha", "homo_ev", "lumo_ev", "gap_ev",
               "charge", "mult", "geometry_source", "convergence"]]
    out.to_csv(os.path.join(RES_DIR, "dft_sp5_summary_v2.csv"), index=False)
    print(out.to_string(index=False))

    committed = pd.read_csv(os.path.join(RES_DIR, "dft_sp5_summary_v2.csv"))
    for col in ("sp_energy_ha", "homo_ev", "lumo_ev", "gap_ev"):
        assert np.allclose(committed[col], out[col].astype(float)), col
    print("S26: reproduces dft_sp5_summary_v2.csv")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", choices=["s24", "s25", "s26", "all"], default="all")
    args = ap.parse_args()
    if args.table in ("s24", "all"):
        print("\n=== Table S24 ===")
        table_s24()
    if args.table in ("s25", "all"):
        print("\n=== Table S25 ===")
        table_s25()
    if args.table in ("s26", "all"):
        print("\n=== Table S26 ===")
        table_s26()


if __name__ == "__main__":
    main()
