"""Crossmatch local mosaic detections to the downloaded public redshift subsets."""
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RADIUS = 1.0 * u.arcsec


def number(table, name):
    return np.ma.asarray(table[name], dtype=float).filled(np.nan)


def sky(table, ra, dec):
    return SkyCoord(number(table, ra), number(table, dec), unit="deg", frame="icrs")


def unique_pairs(left, right, radius):
    i, j, sep, _ = search_around_sky(left, right, radius)
    unique = (np.bincount(i, minlength=len(left))[i] == 1)
    unique &= (np.bincount(j, minlength=len(right))[j] == 1)
    return i[unique], j[unique], sep[unique]


def calibrate_positions(coords, optical, header):
    gaia = Table.read(HERE / "gaia_dr3.fits")
    gmag = number(gaia, "Gmag")
    found = (number(gaia, "RUWE") < 1.4) & (gmag > 15) & (gmag < 20.5)
    found &= np.isfinite(number(gaia, "pmRA") + number(gaia, "pmDE"))
    gaia = gaia[found]
    reference = SkyCoord(
        number(gaia, "RA_ICRS") * u.deg, number(gaia, "DE_ICRS") * u.deg,
        pm_ra_cosdec=number(gaia, "pmRA") * u.mas / u.yr,
        pm_dec=number(gaia, "pmDE") * u.mas / u.yr, obstime=Time(2016.0, format="jyear"),
    ).apply_space_motion(new_obstime=Time(header["DATE-OBS"]))
    reference = SkyCoord(reference.ra, reference.dec, frame="icrs")
    i, j, raw = unique_pairs(coords, reference, 4 * u.arcsec)
    if len(i) < 30:
        raise ValueError("Too few Gaia matches to validate a quadratic correction")
    x, y = (2 * np.asarray(optical[axis]) / header[key] - 1
            for axis, key in (("x", "NAXIS1"), ("y", "NAXIS2")))
    design = np.column_stack((np.ones(len(x)), x, y, x*x, x*y, y*y))
    offsets = np.column_stack([d.arcsec for d in coords[i].spherical_offsets_to(reference[j])])

    def robust_fit(pool, terms):
        keep = pool.copy()
        matrix = design[i, :terms]
        for _ in range(4):
            fit = np.linalg.lstsq(matrix[keep], offsets[keep], rcond=None)[0]
            errors = np.linalg.norm(matrix @ fit - offsets, axis=1)
            keep = pool & (errors < max(.45, 3 * np.median(errors[keep])))
        return fit, errors, keep

    held_out = np.zeros(len(i), bool)
    held_out[np.random.default_rng(721).permutation(len(i))[::4]] = True
    print(f"Gaia: {len(i)} initial unique pairs, {held_out.sum()} withheld")
    print("Gaia withheld raw median:", np.median(raw.arcsec[held_out]))
    for terms in (1, 3, 6):
        _, err, _ = robust_fit(~held_out, terms)
        print(f"Gaia withheld {terms}-term median/p90 arcsec:",
              np.quantile(err[held_out], [.50, .90]))
    fit, _, kept = robust_fit(np.ones(len(i), bool), 6)
    east, north = (design @ fit).T * u.arcsec
    corrected = coords.spherical_offsets_by(east, north)
    residual = corrected[i].separation(reference[j]).arcsec
    Table({"source_id": optical["id"][i], "gaia_source_id": gaia["Source"][j],
           "raw_arcsec": raw.arcsec, "corrected_arcsec": residual, "fit_inlier": kept,
           "withheld_for_validation": held_out}).write(HERE / "gaia_astrometry_check.ecsv", overwrite=True)
    return corrected


def main():
    header = fits.getheader(ROOT / "Astro/Fits_Data/mosaic.fits")
    optical = Table.read(ROOT / "circular_moffat_analysis/results/simple_analysis/classified_sources.ecsv")
    optical = optical[optical["count_sample"]]
    wcs = WCS(header).celestial
    converted = wcs.pixel_to_world(optical["x"], optical["y"]).icrs
    coords = calibrate_positions(
        SkyCoord(converted.ra, converted.dec, frame="icrs"), optical, header
    )
    cols = ("source_id", "x_pixel", "y_pixel", "ra_deg", "dec_deg", "r_aperture",
            "is_star_candidate", "catalogue", "catalogue_id", "match_arcsec",
            "catalogue_ra_deg", "catalogue_dec_deg", "redshift_type", "redshift",
            "z_lower", "z_upper", "credible_interval", "catalogue_class")
    rows = []
    found = {}
    radius_results = []

    def match(name, table, ids, ra, dec, measurements):
        external = sky(table, ra, dec)
        x, y = wcs.world_to_pixel(external)
        inside = (x >= -0.5) & (x < header["NAXIS1"] - 0.5)
        inside &= (y >= -0.5) & (y < header["NAXIS2"] - 0.5)
        print(f"{name}: {len(table)} cone rows, {inside.sum()} inside mosaic rectangle")
        for radius in (0.7 * u.arcsec, RADIUS, 1.5 * u.arcsec):
            i, j, sep = unique_pairs(coords, external, radius)
            for kind, z, valid, lower, upper, confidence, classes in measurements:
                use = valid[j] & np.isfinite(z[j]) & (z[j] > 0)
                ii, jj, ss = i[use], j[use], sep[use]
                keep = np.asarray(optical["remaining_sample"][ii], bool)
                sample_ids = set(map(int, optical["id"][ii[keep]]))
                radius_results.append((name, kind, radius.to_value(u.arcsec), len(sample_ids)))
                if radius != RADIUS:
                    continue
                found[name, kind] = sample_ids
                d_ra, d_dec = coords[ii].spherical_offsets_to(external[jj])
                offsets = (np.median(d_ra.arcsec), np.median(d_dec.arcsec)) if len(ii) else ()
                print(kind, len(sample_ids), "remaining sample; median RA*, Dec offsets (arcsec)", offsets)
                for a, b, distance in zip(ii, jj, ss.arcsec):
                    source = optical[a]
                    rows.append((int(source["id"]), float(source["x"]), float(source["y"]),
                                 coords[a].ra.deg, coords[a].dec.deg, float(source["magnitude"]),
                                 bool(source["is_star"]), name, str(table[ids][b]), distance,
                                 external[b].ra.deg, external[b].dec.deg, kind, z[b],
                                 lower[b], upper[b], confidence, str(classes[b])))

    def record(table, kind, z, valid, low=None, high=None, confidence=np.nan, classes=None):
        blank = np.full(len(table), np.nan)
        return (kind, number(table, z), np.ma.asarray(valid, dtype=bool).filled(False),
                number(table, low) if low else blank, number(table, high) if high else blank,
                confidence, classes if classes is not None else np.full(len(table), ""))

    swire = Table.read(HERE / "swire_full.fits")
    external = swire["Opt"] > 0
    match("SWIRE_full", swire, "IR", "RAJ2000", "DEJ2000", [
        record(swire, "spec", "zsp", external, classes=swire["mst"]),
        record(swire, "phot", "zph2", external, classes=swire["mst"]),
    ])
    previous = Table.read(HERE.parent / "catalogue_subset.ecsv")
    match("SWIRE_previous", previous, "IR", "ra", "dec", [
        record(previous, "spec", "z_spec", previous["Opt"] > 0, classes=previous["mst"]),
        record(previous, "phot", "z_phot", previous["Opt"] > 0, classes=previous["mst"]),
    ])
    prior_spec = Table.read(HERE.parent / "galaxy_reference_swire_rmag2.ecsv")
    match("SWIRE_previous_reference", prior_spec, "IR", "ra_deg", "dec_deg", [
        record(prior_spec, "spec", "z_spec", np.ones(len(prior_spec), bool), classes=prior_spec["mst"]),
    ])

    lotss = Table.read(HERE / "lotss_lockman.fits")
    clean = lotss["clean"] == 1
    match("LoTSS_DR1", lotss, "ID", "RAJ2000", "DEJ2000", [
        record(lotss, "spec", "zspec", (lotss["f_zbest"] == 1), classes=lotss["AGN"]),
        record(lotss, "phot", "z1med", clean & (lotss["nfiltEazy"] >= 6)
               & (lotss["chirBest"] < lotss["chirStel"]) & (lotss["AGN"] == 0),
               "z1min", "z1max", .80, lotss["AGN"]),
    ])

    desi = Table.read(HERE / "desi_dr1.fits")
    classes = np.char.strip(np.asarray(desi["OType"], str))
    good = ((desi["ZWARN"] == 0) & (desi["ZCAT_PRIM"] == 1)
            & (np.char.strip(np.asarray(desi["Type"], str)) == "TGT")
            & np.isin(classes, ["GALAXY", "QSO"]))
    match("DESI_DR1", desi[good], "TargetID", "RAICRS", "DEICRS", [
        record(desi[good], "spec", "z", np.ones(good.sum(), bool), classes=classes[good]),
    ])

    if (HERE / "sdss_dr17.csv").exists():
        sdss = Table.read(HERE / "sdss_dr17.csv", format="ascii.csv", comment="#")
        classes = np.char.strip(np.asarray(sdss["class"], str))
        good = (sdss["zwarning"] == 0) & np.isin(classes, ["GALAXY", "QSO"])
        match("SDSS_DR17", sdss, "specobjid", "ra", "dec", [
            record(sdss, "spec", "z", good, classes=classes),
        ])

    result = Table(rows=rows, names=cols)
    result.sort(["source_id", "redshift_type", "catalogue"])
    result.meta.update(radius_arcsec=RADIUS.value,
                       match="Exactly one neighbour within radius on each side, per catalogue",
                       source="simple_analysis classified_sources.ecsv; only count_sample",
                       astrometry="FITS WCS plus quadratic correction from Gaia DR3 at epoch 2002")
    result.write(HERE / "redshift_matches.ecsv", overwrite=True)
    Table(rows=radius_results, names=["catalogue", "redshift_type", "radius_arcsec", "remaining_matches"]).write(
        HERE / "radius_check.ecsv", overwrite=True)
    base_spec = set.union(*(v for (n, k), v in found.items() if n.startswith("SWIRE_previous") and k == "spec"))
    base_photo = found["SWIRE_previous", "phot"]
    spec = set.union(*(v for (_, k), v in found.items() if k == "spec"))
    photo = set.union(*(v for (_, k), v in found.items() if k == "phot"))
    search = optical[optical["remaining_sample"]]
    srcids = np.asarray(search["id"])
    mag = np.asarray(search["magnitude"])
    print("previous spec/phot", len(base_spec), len(base_photo))
    print("spec/photo union", len(spec), len(photo), "either", len(spec | photo), "new spec/photo", len(spec-base_spec), len(photo-base_photo), "new any", len((spec|photo)-(base_spec|base_photo)))
    print("DESI galaxy/QSO remaining", [(k, sum((result["catalogue"] == "DESI_DR1") & (result["catalogue_class"] == k) & ~result["is_star_candidate"])) for k in ("GALAXY", "QSO")])
    # Analysis-ready view retains separate photo-z and spec-z columns.
    preferred = Table({
        "source_id": srcids, "x_pixel": search["x"], "y_pixel": search["y"],
        "ra_deg": coords[optical["remaining_sample"]].ra.deg,
        "dec_deg": coords[optical["remaining_sample"]].dec.deg,
        "r_aperture": mag,
        "z_spec": np.full(len(search), np.nan), "spec_catalogue": np.full(len(search), "", dtype="U20"),
        "spec_match_arcsec": np.full(len(search), np.nan), "spec_disagreement": np.zeros(len(search), bool),
        "spec_class": np.full(len(search), "", dtype="U12"),
        "z_phot": np.full(len(search), np.nan), "phot_catalogue": np.full(len(search), "", dtype="U20"),
        "phot_match_arcsec": np.full(len(search), np.nan),
        "z_phot_lower": np.full(len(search), np.nan), "z_phot_upper": np.full(len(search), np.nan),
        "phot_credible_interval": np.full(len(search), np.nan),
    })
    index = {source_id: i for i, source_id in enumerate(srcids)}
    by_source = {}
    for row in result:
        if row["source_id"] in index:
            by_source.setdefault(row["source_id"], {})[row["redshift_type"], row["catalogue"]] = row
    priority = {"spec": ["DESI_DR1", "SDSS_DR17", "LoTSS_DR1", "SWIRE_full",
                         "SWIRE_previous_reference", "SWIRE_previous"],
                "phot": ["LoTSS_DR1", "SWIRE_full", "SWIRE_previous"]}
    for source_id, entries in by_source.items():
        i = index[source_id]
        for kind in ("spec", "phot"):
            available = [entries[kind, name] for name in priority[kind] if (kind, name) in entries]
            if not available:
                continue
            best = available[0]
            preferred[f"z_{kind}"][i] = best["redshift"]
            preferred[f"{kind}_catalogue"][i] = best["catalogue"]
            preferred[f"{kind}_match_arcsec"][i] = best["match_arcsec"]
            if kind == "spec":
                preferred["spec_class"][i] = best["catalogue_class"] if best["catalogue"] in (
                    "DESI_DR1", "SDSS_DR17") else ""
                preferred["spec_disagreement"][i] = any(
                    abs(row["redshift"] - best["redshift"]) / (1 + best["redshift"]) > .02
                    for row in available[1:]
                )
            else:
                for target, origin in (("z_phot_lower", "z_lower"), ("z_phot_upper", "z_upper"),
                                       ("phot_credible_interval", "credible_interval")):
                    preferred[target][i] = best[origin]
    preferred.meta.update(result.meta)
    preferred.meta.update(
        spec_priority=priority["spec"], phot_priority=priority["phot"],
        spec_disagreement="Any alternative differs from the preferred spec-z by |delta z|/(1+z) > 0.02",
        sample="One row per remaining_sample detection, including unmatched detections",
        lotss_phot="Primary peak median, with bounds on that peak from the 80% HPD region; clean=1, at least 6 EAZY filters, galaxy/AGN template fits better than stellar template, and AGN flag=0",
        warning="Crossmatches are positional candidates. Some galaxies may be removed by the optical star-candidate cut. SWIRE is IR-selected. Multiple catalogues can quote the same spectrum.",
    )
    preferred.write(HERE / "redshifts_by_source.ecsv", overwrite=True)
    summary = []
    for lo, hi in [(0, 19), (19, 20), (20, 21), (21, 22), (22, 23), (23, 24), (24, 25), (19, 23)]:
        ids = set(srcids[(mag >= lo) & (mag < hi)])
        summary.append((lo, hi, len(ids), len(ids & base_spec), len(ids & base_photo),
                        len(ids & spec), len(ids & photo), len(ids & (spec | photo))))
    summary = Table(rows=summary, names=["r_lo", "r_hi", "remaining", "previous_spec",
                   "previous_photo", "any_spec", "any_photo", "either"])
    summary.write(HERE / "coverage_by_magnitude.ecsv", overwrite=True)
    print(summary)


if __name__ == "__main__":
    main()
