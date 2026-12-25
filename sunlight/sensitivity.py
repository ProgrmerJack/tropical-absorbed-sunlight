"""The published test of climate sensitivity (Myhre et al. 2025, doi:10.1126/science.adt0647) and its data.

Trends of 2001-2023 in runs of coupled models are set against the sensitivity of the model. The runs are in
data/raw/myhre2025 (doi:10.5281/zenodo.15087491); the sensitivities are those of Table S1 of the paper.
"""

from .paths import RAW

SENSITIVITY = {  # K, equilibrium climate sensitivity
    "ACCESS-CM2": 4.73,
    "ACCESS-ESM1-5": 3.86,
    "AWI-CM-1-1-MR": 3.13,
    "BCC-CSM2-MR": 3.03,
    "CAMS-CSM1-0": 2.32,
    "CanESM5": 5.62,
    "CESM2": 5.24,
    "CESM2-WACCM": 4.75,
    "CIESM": 5.54,
    "CNRM-CM6-1": 4.96,
    "CNRM-ESM2-1": 4.71,
    "EC-Earth3": 4.11,
    "EC-Earth3-Veg": 4.30,
    "E3SM-1-0": 5.34,
    "FGOALS-f3-L": 3.01,
    "FGOALS-g3": 2.80,
    "FIO-ESM-2-0": 4.26,
    "GFDL-CM4": 3.94,
    "GFDL-ESM4": 2.67,
    "GISS-E2-1-G": 2.72,
    "GISS-E2-1-H": 3.08,
    "GISS-E2-2-G": 2.39,
    "HadGEM3-GC31-LL": 5.58,
    "IITM-ESM": 2.37,
    "INM-CM4-8": 1.85,
    "INM-CM5-0": 1.90,
    "IPSL-CM6A-LR": 4.52,
    "KACE-1-0-G": 4.69,
    "MIROC6": 2.56,
    "MPI-ESM1-2-HR": 2.96,
    "MPI-ESM1-2-LR": 3.02,
    "MRI-ESM2-0": 3.17,
    "NESM3": 4.70,
    "NorESM2-LM": 2.58,
    "NorESM2-MM": 2.43,
    "TaiESM1": 4.35,
    "UKESM1-0-LL": 5.37,
}
# 99.999 % line of the rise of absorbed sunlight: W m-2 per decade, and per K (Table S2)
UPPER_LIMIT = (0.007, 0.205)


def runs_of_the_test():
    """(outgoing heat, absorbed sunlight, model, run) of every run: trends of 2001-2023, W m-2 per decade.

    The run is a number, or "mean" for the mean of a model.
    """
    rows = []
    for line in (RAW / "myhre2025" / "lw_sw_yr23_histssp585.txt").read_text().splitlines()[2:]:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3:  # two rows lack the comma between model and run
            parts = parts[:2] + parts[2].split()
        if len(parts) == 4:
            rows.append((float(parts[0]), float(parts[1]), parts[2], parts[3]))
        elif line.strip():
            raise ValueError(f"row not understood: {line!r}")
    return rows
