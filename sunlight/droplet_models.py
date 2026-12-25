"""Droplets, clouds and sunlight of climate models on boxes of 5 degrees (data/extract/droplet_models)."""

import json
import re

import numpy as np

from .paths import REDUCED

FOLDER = REDUCED / "droplet_models"
IN_THE_MODEL = "in the model"  # number between 950 and 700 hPa
AS_COUNTED = "as a satellite counts"  # from the optical depth and the radius at cloud top


def catalogue():
    """The files of the runs: {name: model, experiment, variant, variable, address, checksum}."""
    return json.loads((FOLDER / "CATALOGUE.json").read_text())["files"]


def _used(entry, name):
    if entry["model"] == "UKCM2a-0-HH":
        return False  # finer grid of UKCM2-0-LL, 112 GB
    if entry["model"] == "UKESM1-3-LL" and entry["experiment"] == "piClim-control":
        return entry["variant"] == "r1i1p1f1"  # the other control run has no partner
    if entry["model"] == "EC-Earth3-AerChem" and entry["variable"] == "cdnc":
        year = int(re.findall(r"_(\d{4})\d\d-", name)[0])
        return year % 100 in range(51, 63) or year in range(2, 14)  # 12 of 30 yearly files
    return True


def run(files, model, experiment, variable, variant=None):
    """Months and {quantity: (month, box)} of one variable of a run, or None if it is not there."""
    parts = []
    for name, entry in sorted(files.items()):
        same = (entry["model"], entry["experiment"], entry["variable"]) == (model, experiment, variable)
        if same and variant in (None, entry["variant"]) and _used(entry, name):
            path = FOLDER / f"{name[:-3]}.npz"
            if path.exists():
                parts.append(np.load(path))
    if not parts:
        return None
    months = np.concatenate([part["months"] for part in parts]).astype(str)
    order = np.argsort(months)
    names = [name for name in parts[0].files if name not in ("months", "meta")]
    return months[order], {
        name: np.concatenate([part[name] for part in parts])[order].astype("f8") for name in names
    }


def runs_over_observed_ocean(files):
    """(model, variant) of the runs with droplet numbers or radii."""
    return sorted(
        {
            (entry["model"], entry["variant"])
            for entry in files.values()
            if entry["experiment"] == "amip"
            and entry["variable"] in ("cdnc", "reffclwtop")
            and entry["model"] != "UKCM2a-0-HH"
        }
    )


def calendar_means(months, values):
    """Means of the twelve calendar months over all years."""
    calendar = np.array([int(month[5:]) for month in months])
    return np.stack([np.nanmean(values[calendar == k], 0) for k in range(1, 13)])


def _positive(values, threshold):
    return np.where(values > threshold, values, np.nan)


def droplet_logarithms(files, model, experiment, weights, tropical_seas, variant=None):
    """ln of the droplet number of a run by month, as the model has it and as a satellite would count it.

    A satellite infers the number from the optical depth, here from the liquid water within the clouds and the
    radius at cloud top, and from that radius. The radius is used only where its values can be the size of
    droplets: mean over the tropical seas between 8 and 20 um. Returns {kind: (months, boxes)} and notes on
    the radius.
    """

    def read(variable):
        return run(files, model, experiment, variable, variant)

    result, notes = {}, {}
    number, cover_of_levels = read("cdnc"), None
    if number:
        cover_of_levels = read("cl")
        months, values = number
        logarithm = values["ln"]
        if (
            cover_of_levels
        ):  # this number is a mean over the grid cell and is divided by the cover of the levels
            cover = cover_of_levels[1]["low0"] / 100
            logarithm = np.log(_positive(values["low0"], 1e3) / _positive(cover, 1e-3))
        result[IN_THE_MODEL] = months, logarithm

    radius, water, ice, cover = (read(name) for name in ("reffclwtop", "clwvi", "clivi", "clt"))
    if not (radius and water and ice and cover):
        return result, notes
    if len({len(part[0]) for part in (radius, water, ice, cover)}) != 1:
        return result, notes
    weights = weights[tropical_seas]

    def total(values):
        return float(np.nansum(np.nanmean(values, 0)[tropical_seas] * weights))

    liquid = water[1]["sea"] - ice[1]["sea"]
    if total(liquid) <= 0.1 * total(water[1]["sea"]):  # the model stores liquid water where the total belongs
        liquid = water[1]["sea"]
    micrometres = np.nanmean(radius[1]["sea"], 0)[tropical_seas] * 1e6
    known = np.isfinite(micrometres)
    mean = float((micrometres[known] * weights[known]).sum() / weights[known].sum())
    low, high = (float(np.percentile(micrometres[known], percent)) for percent in (5, 95))
    usable = 8 <= mean <= 20 and low >= 5 and high <= 25
    notes = {"radius_um": [mean, low, high], "radius_usable": usable}
    if usable:
        in_cloud = _positive(liquid, 1e-5), _positive(cover[1]["sea"] / 100, 0.01)
        logarithm = 0.5 * np.log(in_cloud[0] / in_cloud[1]) - 3 * np.log(_positive(radius[1]["sea"], 1e-7))
        result[AS_COUNTED] = radius[0], logarithm
    return result, notes
