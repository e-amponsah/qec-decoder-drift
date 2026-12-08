"""
src/evaluation/ler_estimator.py

Logical Error Rate (LER) estimation with proper statistical confidence intervals.

LER is estimated as a proportion (fraction of shots with logical errors).
We use Wilson score confidence intervals — the statistically correct
method for proportions, especially for small LER values where normal
approximation (LER ± z*sqrt(LER*(1-LER)/N)) breaks down.

Wilson score intervals:
  - Never go below 0 or above 1 (unlike normal approximation)
  - Remain accurate even when LER << 0.01 or when N*LER < 5
  - Standard in QEC benchmarking literature

For combined LER (both X and Z channels):
  LER_combined = 1 - (1 - LER_Z)(1 - LER_X)
  This is the probability that at least one of the two logical error
  types occurred in a given shot.
"""

import numpy as np
from scipy import stats
from typing import Tuple, Dict


def wilson_confidence_interval(
    n_errors: int,
    n_shots: int,
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """
    Compute Wilson score confidence interval for a proportion.

    Args:
        n_errors:   Number of observed errors (successes in binomial).
        n_shots:    Total number of trials.
        confidence: Confidence level (default 0.95 → 95% CI).

    Returns:
        (lower, upper) — confidence interval bounds.

    References:
        Wilson, E.B. (1927). Probable inference, the law of succession,
        and statistical inference. JASA.
    """
    if n_shots == 0:
        return (0.0, 1.0)

    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p_hat = n_errors / n_shots
    n = n_shots

    center = (p_hat + z**2 / (2 * n)) / (1 + z**2 / n)
    margin = z * np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)

    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)

    return lower, upper


def estimate_ler(
    n_errors: int,
    n_shots: int,
    confidence: float = 0.95,
) -> Dict[str, float]:
    """
    Estimate LER with confidence interval and statistical diagnostics.

    Args:
        n_errors:   Number of logical errors.
        n_shots:    Total shots.
        confidence: Confidence level for CI.

    Returns:
        Dict with:
            ler:         Point estimate (n_errors / n_shots)
            ci_lower:    Lower confidence bound
            ci_upper:    Upper confidence bound
            ci_width:    CI upper - lower (precision indicator)
            n_errors:    Raw error count
            n_shots:     Raw shot count
            reliable:    True if n_errors >= 100 (conventional threshold)
    """
    if n_shots == 0:
        return {
            "ler": 0.0, "ci_lower": 0.0, "ci_upper": 1.0,
            "ci_width": 1.0, "n_errors": 0, "n_shots": 0, "reliable": False,
        }

    ler = n_errors / n_shots
    ci_lower, ci_upper = wilson_confidence_interval(n_errors, n_shots, confidence)

    return {
        "ler": ler,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "ci_width": ci_upper - ci_lower,
        "n_errors": n_errors,
        "n_shots": n_shots,
        "reliable": n_errors >= 100,
    }


def estimate_combined_ler(
    n_errors_z: int,
    n_errors_x: int,
    n_shots: int,
    confidence: float = 0.95,
) -> Dict[str, float]:
    """
    Estimate combined LER from both error channels.

    LER_combined = 1 - (1 - LER_Z)(1 - LER_X)
    = probability that at least one logical error occurred.

    Confidence intervals for the combined LER are derived by propagating
    the Wilson intervals through the combination formula.

    Args:
        n_errors_z:  Logical Z error count (X-error channel)
        n_errors_x:  Logical X error count (Z-error channel)
        n_shots:     Total shots (same for both channels)
        confidence:  Confidence level.

    Returns:
        Dict with ler_z, ler_x, ler_combined estimates + CIs.
    """
    result_z = estimate_ler(n_errors_z, n_shots, confidence)
    result_x = estimate_ler(n_errors_x, n_shots, confidence)

    # Point estimate
    ler_combined = 1.0 - (1.0 - result_z["ler"]) * (1.0 - result_x["ler"])

    # Conservative CI: lower from (lower_z, lower_x), upper from (upper_z, upper_x)
    ci_lower_combined = 1.0 - (1.0 - result_z["ci_lower"]) * (1.0 - result_x["ci_lower"])
    ci_upper_combined = 1.0 - (1.0 - result_z["ci_upper"]) * (1.0 - result_x["ci_upper"])

    return {
        # Z channel
        "ler_z": result_z["ler"],
        "ci_lower_z": result_z["ci_lower"],
        "ci_upper_z": result_z["ci_upper"],
        "n_errors_z": n_errors_z,
        "reliable_z": result_z["reliable"],

        # X channel
        "ler_x": result_x["ler"],
        "ci_lower_x": result_x["ci_lower"],
        "ci_upper_x": result_x["ci_upper"],
        "n_errors_x": n_errors_x,
        "reliable_x": result_x["reliable"],

        # Combined
        "ler_combined": ler_combined,
        "ci_lower_combined": ci_lower_combined,
        "ci_upper_combined": ci_upper_combined,
        "n_shots": n_shots,
        "reliable": result_z["reliable"] and result_x["reliable"],
    }


def shots_needed_for_target_precision(
    expected_ler: float,
    target_relative_error: float = 0.05,
    confidence: float = 0.95,
) -> int:
    """
    Estimate the number of shots needed to achieve a target relative precision.

    Useful for planning experiment data volumes.

    Args:
        expected_ler:          Anticipated LER (rough estimate).
        target_relative_error: Desired CI half-width / LER (default 5%).
        confidence:            Confidence level.

    Returns:
        Estimated required number of shots.
    """
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    # Normal approximation (good enough for planning)
    target_abs_error = target_relative_error * expected_ler
    n = int(z**2 * expected_ler * (1 - expected_ler) / target_abs_error**2)
    return max(n, 1000)


if __name__ == "__main__":
    # Demonstrate LER estimation at different error counts
    print("=== LER Estimation Examples ===\n")

    for n_err, n_shots in [(10, 10000), (100, 100000), (1000, 500000)]:
        result = estimate_ler(n_err, n_shots)
        print(
            f"n_errors={n_err:5d} / n_shots={n_shots:7,d} | "
            f"LER={result['ler']:.5f} | "
            f"95% CI: [{result['ci_lower']:.5f}, {result['ci_upper']:.5f}] | "
            f"reliable={result['reliable']}"
        )

    print("\n=== Shots needed for 5% relative precision ===")
    for ler in [0.01, 0.005, 0.001, 0.0005]:
        n = shots_needed_for_target_precision(ler)
        print(f"  LER={ler:.4f} → need ~{n:,} shots")
