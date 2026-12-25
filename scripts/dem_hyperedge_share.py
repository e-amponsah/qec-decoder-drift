"""
scripts/dem_hyperedge_share.py

Share of a released error model's probability that lies in undecomposed hyperedges
(mechanisms that flip more than two detectors with no decomposition into graph-like parts).
Matching cannot use these mechanisms, so they are dropped before correlated matching.

Example (RL-control set, frequency-calibrated Tesseract prior):
  python scripts/dem_hyperedge_share.py --root <.../surface_code_distance_3_5_7> \
      --patches d5_0+0j d5_0+4j d5_4+0j d5_4+4j d7_0+0j --rounds 10 50 90 \
      --out results/hardware/rl_control_hyperedge_share.csv
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.hardware import google_qec as g  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help=f"dataset folder (or set ${g.ENV_ROOT})")
    ap.add_argument("--prior", default="tesseract_decoder_with_frequency_calibrated_prior")
    ap.add_argument("--groups", nargs="*", default=None)
    ap.add_argument("--patches", nargs="*", default=None)
    ap.add_argument("--rounds", nargs="*", type=int, default=None)
    ap.add_argument("--out", default="results/hardware/rl_control_hyperedge_share.csv")
    a = ap.parse_args()
    rows = []
    for leaf in g.discover(g.default_root(a.root), groups=a.groups, patches=a.patches, rounds=a.rounds):
        if not os.path.exists(os.path.join(leaf.path, "decoding_results", a.prior, "error_model.dem")):
            continue
        _, frac = g.drop_undecomposed_hyperedges(g.prior_dem(leaf.path, a.prior))
        rows.append(dict(group=leaf.group, patch=leaf.patch, basis=leaf.basis, rounds=leaf.rounds,
                         prior=a.prior, hyperedge_share=frac))
        print(f"{leaf.group} {leaf.patch} {leaf.basis} r{leaf.rounds}: {100 * frac:.1f}%", flush=True)
    if not rows:
        sys.exit(f"no error models found for prior '{a.prior}'")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"{len(rows)} error models -> {a.out}")


if __name__ == "__main__":
    main()
