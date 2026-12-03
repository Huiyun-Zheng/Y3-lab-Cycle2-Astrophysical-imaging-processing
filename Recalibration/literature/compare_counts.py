"""Plot all tabulated bins for the four previously compared r/R surveys."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

HERE = Path(__file__).resolve().parent
OBSERVED = HERE.parent / "circular_moffat_analysis/results/simple_analysis/differential_number_counts.ecsv"


def published_counts():
    # Yasuda et al., northern stripe, Table 2: linear counts per deg² per 0.5 mag.
    yasuda = [0.018, 0.013, 0.026, 0.101, 0.123, 0.320, 0.517, 1.38,
              2.53, 5.35, 10.8, 19.8, 37.3, 64.5, 113.2, 197.4, 336.5,
              538.4, 825.9, 1216, 1627]
    # Durham r_AB table: log10 counts per deg² per 0.5 mag, on its tabulated scale.
    surveys = [
        ("Yasuda 2001", 11.25, np.log10(yasuda)),
        ("Arnouts 2001", 17.30, [1.66, 1.83, 2.17, 2.36, 2.54, 2.74, 2.92, 3.15,
                                  3.37, 3.55, 3.75, 3.95, 4.13, 4.31, 4.43]),
        ("McCracken 2003", 18.50, [2.41, 2.47, 2.63, 2.83, 2.99, 3.17, 3.32,
                                    3.52, 3.70, 3.89, 4.07, 4.28, 4.45, 4.59]),
        ("Capak 2004", 20.25, [2.80, 3.08, 3.32, 3.45, 3.65, 3.85,
                                4.03, 4.22, 4.38, 4.54, 4.67, 4.77]),
    ]
    rows = []
    for survey, first, values in surveys:
        for index, log_count in enumerate(values):
            rows.append((survey, first + 0.5 * index, 2 * 10 ** log_count))
    return Table(rows=rows, names=["survey", "magnitude_centre", "density_deg2_mag"])


def main():
    data = Table.read(OBSERVED)
    literature = published_counts()
    literature.write(HERE / "published_counts.csv", overwrite=True)
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for group in literature.group_by("survey").groups:
        ax.plot(group["magnitude_centre"], np.log10(group["density_deg2_mag"]), ".-",
                lw=1.3, label=group["survey"][0])
    use = data["count"] > 0
    ax.errorbar(data["magnitude_centre"][use], np.log10(data["density_deg2_mag"][use]),
                yerr=data["log_error_mc"][use], fmt="ko-", ms=4, capsize=3,
                label="Our selected sources (aperture)")
    ax.set(xlabel="Apparent r / R magnitude (bin centre)",
           ylabel=r"$\log_{10}[(d^2N/dm\,d\Omega)/(\mathrm{deg}^{-2}\,\mathrm{mag}^{-1})]$",
           title="Observed differential counts across the full magnitude ranges")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(HERE / "comparison.png", dpi=240)


if __name__ == "__main__":
    main()
