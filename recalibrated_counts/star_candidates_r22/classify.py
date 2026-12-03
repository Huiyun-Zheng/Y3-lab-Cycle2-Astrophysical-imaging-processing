"""Apply the original stellar classifier to the saved recalibrated Moffat fits."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from astropy.table import Table

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / "circular_moffat_analysis"))
from photometry_analysis_simple import plot_width_magnitude, select_psf_candidates


def run():
    old = Table.read(OUT.parent / "classified_sources.ecsv")
    assert old.meta["measurement_mag_limit"] >= 22
    new = select_psf_candidates(old, mag_limit=22)
    new["is_star"] = new["source_class"] == "star_candidate"
    new["remaining_sample"] = new["count_sample"] & ~new["is_star"]
    # The input's fitted count slope describes the earlier selection.
    for key in ("descriptive_slope", "fit_range"):
        new.meta.pop(key, None)
    new.write(OUT / "classified_sources.ecsv", overwrite=True)
    stars = new[new["is_star"]]
    stars.write(OUT / "star_candidates.ecsv", overwrite=True)
    plot_width_magnitude(new, OUT)
    assert all(stars["magnitude"] <= 22)
    print(len(stars), sum(new["is_star"] & ~old["is_star"]), sum(old["is_star"] & ~new["is_star"]),
          sum(stars["magnitude"] > 21), sum(new["remaining_sample"]))


if __name__ == "__main__":
    run()
