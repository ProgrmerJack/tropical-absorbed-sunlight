"""Extended Data Figures 1 to 10, and the plotted numbers of every panel.

  1  observed_ocean   models given the observed ocean follow the satellites until 2018
  2  halves           rise of 2003-2018: warming ocean and changed emissions
  3  methods          what is not explained for the globe, by eight methods and by year
  4  winds            the winds, and a model that resolves storms
  5  clouds           sunlight with and without clouds; clouds by height; number of droplets
  6  droplets         the map of the droplets, what a lost one lets in, two satellites that drift apart
  7  departures       how the gaps opened
  8  sensitivity      the darkening does not measure climate sensitivity
  9  net_gain         Earth's net gain of energy
  10 outlook          free-running models until 2060

Reads   results/ of the scripts in analysis/ and supporting/; ED 1a and 10a also data/extract/cmip7_toa and CERES EBAF,
        ED 8b data/raw/myhre2025
Writes  figures/extended_data_figure_<n>.png and .pdf, results/figure_data/ed_fig<n><panel>.csv
Usage   python analysis/10_extended_data_figures.py [NAME ...]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.months import decimal_year, mean_of, yearly
from sunlight.paths import RESULTS, read_json, supporting
from sunlight.plotting import (
    BLUE,
    DASHED,
    GREEN,
    GREY,
    GRID,
    INK,
    MUTED,
    ORANGE,
    SURFACE,
    grid,
    save,
    shade,
    signed,
    store_panel,
    title,
)
from sunlight.satellites import ERROR_OF_THE_NEWEST_INSTRUMENT
from sunlight.sensitivity import SENSITIVITY, UPPER_LIMIT, runs_of_the_test
from sunlight.yearly import absorbed_years, mean_of_runs, runs_by_model, satellite_years

WATTS = "W m$^{-2}$"
SINCE = "(change from the 2003–2018 mean)"


def years_of(mapping):
    """Series of yearly values from a stored {year: value}."""
    return pd.Series({int(year): value for year, value in mapping.items()}, dtype=float).sort_index()


def from_base(series):
    return series - series.loc[2003:2018].mean()


def interval(axis, value, width, row, colour, size=6, line=2.0, hollow=False, marker="o"):
    """A value with its range, drawn horizontally."""
    axis.plot([value - width, value + width], [row, row], color=colour, lw=line, solid_capstyle="butt")
    face = SURFACE if hollow else colour
    axis.plot(value, row, marker, ms=size, color=face, mec=colour if hollow else SURFACE, mew=1)


# --- 1 ------------------------------------------------------------------------------------------------------------------


def observed_ocean():
    planet = from_base(satellite_years(2001, 2025).absorbed)
    runs = runs_by_model(absorbed_years, first=2001, last=2021)
    models = pd.DataFrame({model: from_base(series) for model, series in mean_of_runs(runs).items()})
    mean, lowest, highest = models.mean(axis=1), models.min(axis=1), models.max(axis=1)
    tied = supporting("models_to_2025/model_tied_to_the_ocean")["globe"]
    coupled = from_base(years_of(tied["model_yearly"]).loc[2001:]).reindex(range(2001, 2026))

    figure, (a, b) = plt.subplots(
        2, 1, figsize=(7.2, 6.2), sharex=True, height_ratios=(1.35, 1), gridspec_kw={"hspace": 0.24}
    )
    a.fill_between(models.index, lowest, highest, color=BLUE, alpha=0.14, lw=0)
    a.plot(mean.index, mean, color=BLUE, lw=2)
    a.plot(coupled.index, coupled, color=GREEN, lw=2, marker="o", ms=4, mec=SURFACE, mew=1)
    a.plot(planet.index, planet, color=INK, lw=2.2, marker="o", ms=5, mec=SURFACE, mew=1.2)
    a.text(2022.75, planet[2023] + 0.06, "Satellites", ha="right", color=INK, weight="bold")
    note = (
        f"{models.shape[1]} climate models given the observed ocean\nand emissions (line: mean, band: range)"
    )
    a.text(2001, 1.05, note, color=BLUE, va="bottom")
    note = "one model, ocean\ntied to the observed\none, to 2025"
    a.text(2025.25, coupled[2025] - 0.02, note, color="#12805a", va="center", fontsize=8)
    a.set_ylabel(f"Absorbed sunlight, {WATTS}\n{SINCE}")
    title(a, "Given the observed ocean, climate models follow Earth's darkening to 2018", pad=10, size=10.5)
    store_panel(
        "ed_fig1a",
        {
            "Year": planet.index,
            "Satellites, absorbed sunlight (W m-2)": planet.values,
            "Eight models given the observed ocean, mean (W m-2)": mean.reindex(planet.index).values,
            "Lowest model (W m-2)": lowest.reindex(planet.index).values,
            "Highest model (W m-2)": highest.reindex(planet.index).values,
            "One model with its ocean tied to the observed one (W m-2)": coupled.values,
        },
    )

    eight = from_base(years_of(supporting("departures/by_year")["globe"]["yearly"]))
    reflected = tied["reflected_only"]
    one = from_base(years_of(reflected["published"]["yearly"]))
    corrected = one.loc[2023:] - ERROR_OF_THE_NEWEST_INSTRUMENT
    older = years_of(supporting("emissions/older_models")["difference_by_year_reflected"])
    band = 2 * float(eight.loc[2003:2018].std(ddof=1))
    b.axhspan(-band, band, color=MUTED, alpha=0.13, lw=0)
    b.axhline(0, color=MUTED, lw=0.8)
    b.bar(eight.index - 0.2, eight, 0.36, color=BLUE)
    b.bar(one.index + 0.2, one, 0.36, color=GREEN)
    b.plot(corrected.index + 0.2, corrected, ls="none", marker="D", ms=5, mfc=SURFACE, mec=INK, mew=1)
    b.plot(older.index - 0.2, older, ls="none", marker="o", ms=4.6, mfc=SURFACE, mec=INK, mew=0.9, zorder=4)
    b.plot(2006.1, -0.78, marker="o", ms=4.6, mfc=SURFACE, mec=INK, mew=0.9)
    b.text(2006.4, -0.78, "four older models, to 2019", color=INK, va="center", fontsize=8)
    note = "grey: usual scatter, 2003–2018\n(2 standard deviations)"
    b.text(2028.5, -band - 0.04, note, color=MUTED, ha="right", va="top", fontsize=7.5)
    note = "2023–25: diamonds, best estimate of\nthe newest instrument's error removed"
    b.text(2021.7, 0.74, note, ha="left", va="bottom", fontsize=8)
    b.set_ylabel(f"Satellites minus models,\nreflected light alone, {WATTS}")
    b.set_xlim(2000.3, 2028.6)
    b.set_ylim(-1.25, 1.3)
    b.set_xticks(range(2002, 2026, 4))
    title(b, "What the models do not explain", pad=6)
    for axis in (a, b):
        grid(axis, "y")
    index = range(2001, 2026)
    store_panel(
        "ed_fig1b",
        {
            "Year": index,
            "Satellites minus eight models (W m-2)": eight.reindex(index).values,
            "Satellites minus the model with its ocean tied (W m-2)": one.reindex(index).values,
            "The same with the best estimate of the error of the newest instrument taken out (W m-2)": corrected.reindex(
                index
            ).values,
            "Satellites minus four older models (W m-2)": older.reindex(index).values,
            "Two standard deviations of 2003-2018 (W m-2)": band,
        },
    )
    save(figure, "extended_data_figure_1")


# --- 2 ------------------------------------------------------------------------------------------------------------------


def halves():
    estimates = supporting("emissions/three_estimates")
    by_latitude = supporting("emissions/cleaner_air_by_latitude")
    planet = estimates["satellites"][0]
    ocean = float(np.mean([pair["fixed_emissions"] for pair in estimates["pairs"].values()]))
    forecasts = estimates["satellites_less_forecasts"].values()
    lowest, highest = sorted(value for value, _ in forecasts)
    width = max(half_width for _, half_width in forecasts)

    relation = read_json("ocean_and_budget", "budget")["course_of_the_years"]["trends"]["ocean"]["2003-2018"]
    figure, (a, b) = plt.subplots(
        1, 2, figsize=(7.4, 3.3), width_ratios=(1.25, 1), gridspec_kw={"wspace": 0.62}
    )
    for row, value, colour in ((5, planet, INK), (4, relation, BLUE), (3, ocean, BLUE)):
        a.barh(row, value, 0.6, color=colour)
        a.text(value - 0.02, row, f"{value:.2f}", color=SURFACE, va="center", ha="right")
    for row, (value, half_width) in (
        (2, estimates["pairs_of_runs"]),
        (1, estimates["satellites_less_frozen_runs"]),
    ):
        interval(a, value, half_width, row, ORANGE, size=8)
        a.text(value + half_width + 0.02, row, f"{value:.2f}", va="center")
    a.plot([lowest - width, highest + width], [0, 0], color=ORANGE, lw=2)
    a.plot([lowest, highest], [0, 0], color=ORANGE, lw=7, solid_capstyle="round")
    a.text(highest + width + 0.02, 0, f"{lowest:.2f}–{highest:.2f}", va="center")
    labels = [
        "Satellites: all of it",
        "Warming ocean alone,\nby the relation",
        "Warming ocean alone,\n4 models, emissions frozen",
        "Changed emissions:\nruns with and without",
        "satellites minus\nfrozen-emission runs",
        "satellites minus forecasts\nwithout aerosol in clouds",
    ]
    a.set_yticks([5, 4, 3, 2, 1, 0], labels)
    a.set_xlim(0, 0.76)
    a.set_ylim(-0.55, 5.5)
    a.set_xlabel(f"Rise of absorbed sunlight 2003–2018, {WATTS} per decade")
    title(a, "a  A third to just over half from the ocean", size=9, pad=6)
    rows = [
        ("Satellites, all", planet, np.nan),
        ("Warming ocean alone, by the relation", relation, np.nan),
        ("Warming ocean alone, four models with fixed emissions", ocean, np.nan),
        ("Changed emissions: runs with and without", *estimates["pairs_of_runs"]),
        (
            "Changed emissions: satellites minus runs with fixed emissions",
            *estimates["satellites_less_frozen_runs"],
        ),
        ("Changed emissions: satellites minus forecasts, lowest way", lowest, width),
        ("Changed emissions: satellites minus forecasts, highest way", highest, width),
    ]
    columns = [
        "Estimate",
        "Rise of absorbed sunlight 2003-2018 (W m-2 per decade)",
        "90 % half-width (W m-2 per decade)",
    ]
    store_panel("ed_fig2a", pd.DataFrame(rows, columns=columns))

    belts = (("60-30S", "30–60° S"), ("30S-30N", "Tropics"), ("30-60N", "30–60° N"))
    rows = []
    for row, (belt, name) in enumerate(belts):
        value, half_width = by_latitude[belt]["aerosol"]
        interval(b, value, half_width, row, ORANGE, size=8)
        b.text(value, row + 0.2, signed(value), ha="center", va="bottom")
        rows.append((name.replace("–", "-").replace("°", " degrees"), value, half_width))
    b.axvline(0, color=MUTED, lw=0.8)
    b.set_yticks(range(3), [name for _, name in belts])
    b.set_ylim(-0.5, 2.6)
    b.set_xlabel(f"Effect of cleaner air 2001–2021,\n{WATTS} per decade (one model)")
    title(b, "b  Cleaner air: the north", size=9, pad=6)
    columns = [
        "Belt",
        "Effect of changing aerosol on the trend 2001-2021 (W m-2 per decade)",
        "90 % half-width",
    ]
    store_panel("ed_fig2b", pd.DataFrame(rows, columns=columns))
    for axis in (a, b):
        grid(axis, "x")
        axis.tick_params(axis="y", length=0, labelcolor=INK)
    save(figure, "extended_data_figure_2")


# --- 3 ------------------------------------------------------------------------------------------------------------------


def methods():
    budget = read_json("ocean_and_budget", "budget")["windows"]["2019-2025"]
    second = supporting("relation/second_set_of_teachers")["other models"]["windows"]["2019-2025"]
    direct = supporting("models_to_2025/ecmwf_and_e3sm")
    numbers = supporting("relation/further_numbers")
    cam6 = supporting("models_to_2025/cam6")["CAM6"]["planet_minus_model"]["2019-01 to 2020-12"]
    misr = supporting("clouds/misr_60S_60N")["watts"]["globe"]["all"]["2019-2021"]

    def fitted(model):
        return direct[model]["readings"]["as measured"]["windows"]["2019 to the end"]

    rows = [
        ("Relation learned from eight models", "2019–2025", budget["rest"], budget["half_width"], BLUE),
        ("Relation learned from 35 other models", "2019–2025", second["rest"], second["half_width"], BLUE),
        ("ECMWF model over the observed ocean", "2019–2023", *fitted("ECMWF IFS"), GREEN),
        ("E3SM version 3, the same", "2019–2022", *fitted("E3SM 3.0"), GREEN),
        ("CAM6, the same", "2019–2020", *cam6, GREEN),
        (
            "Eight new models, with real emissions",
            "2019–2021",
            *numbers["eight_new_models_2019_2021"]["rest"],
            GREEN,
        ),
        (
            "Coupled model, ocean tied to the real one",
            "2019–2025",
            *numbers["mri_without_fit"]["2019-2025"],
            GREEN,
        ),
        ("Clouds over the sea, seen by MISR", "2019–2021", *misr, ORANGE),
    ]
    figure, (a, b) = plt.subplots(
        1, 2, figsize=(7.4, 3.9), gridspec_kw={"width_ratios": (1, 1), "wspace": 0.42}
    )
    a.axvline(0, color=INK, lw=0.9)
    for k, (name, window, value, half_width, colour) in enumerate(rows):
        row = -k - (0.45 if k == len(rows) - 1 else 0)
        interval(a, value, half_width, row, colour, size=6.5, line=2.2)
        a.text(-0.16, row + 0.17, name, ha="right", va="center", fontsize=8)
        a.text(-0.16, row - 0.22, window, ha="right", va="center", fontsize=7, color=MUTED)
    a.set_ylim(-len(rows) - 0.1, 0.6)
    a.set_xlim(-0.12, 1.0)
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    a.set_xlabel(f"Absorbed sunlight that is not explained, {WATTS}")
    title(a, "a  Not explained since 2019, by eight methods", x=-1.0)
    grid(a, "x")
    columns = ["Method", "Years", "Absorbed sunlight not explained, globe (W m-2)", "90 % half-width (W m-2)"]
    store_panel(
        "ed_fig3a",
        pd.DataFrame([(name, w.replace("–", "-"), v, h) for name, w, v, h, _ in rows], columns=columns),
    )

    result = read_json("ocean_and_budget", "budget")
    rest = years_of(result["years"]["rest"])
    band = 2 * result["course_of_the_years"]["scatter_of_rest"]
    doubtful = rest.index >= 2023
    without_error = rest - ERROR_OF_THE_NEWEST_INSTRUMENT * doubtful
    b.axhspan(-band, band, color=GRID, alpha=0.8, lw=0)
    colours = [ORANGE if year >= 2019 else GREY for year in rest.index[~doubtful]]
    b.bar(rest.index[~doubtful], rest[~doubtful], 0.62, color=colours)
    b.bar(rest.index[doubtful], rest[doubtful], 0.62, color=ORANGE, alpha=0.45)
    b.bar(rest.index[doubtful], without_error[doubtful], 0.62, color=ORANGE)
    b.axhline(0, color=MUTED, lw=0.8)
    b.set_xlim(2000.3, 2025.8)
    b.set_xticks(range(2001, 2026, 6))
    b.set_ylim(-0.75, 1.0)
    b.set_ylabel(f"Satellites minus ocean\nand emissions, {WATTS}")
    title(b, "b  Globe, not explained by year")
    grid(b, "y")
    store_panel(
        "ed_fig3b",
        {
            "Year": rest.index,
            "Satellites minus ocean and emissions, globe (W m-2)": rest.values,
            "The same with the best estimate of the error of the newest instrument taken out (W m-2)": without_error.values,
            "Two standard deviations of 2003-2018 (W m-2)": band,
        },
    )
    save(figure, "extended_data_figure_3")


# --- 4 ------------------------------------------------------------------------------------------------------------------


def winds():
    table = pd.read_csv(RESULTS / "winds_and_storms" / "months.csv", index_col=0)
    surplus, by_winds = table["tropics surplus"], table["tropics winds, mean"]
    planet = read_json("winds_and_storms", "planet")["tropics"]["mean"]
    storms = read_json("winds_and_storms", "storms")["tropics"]
    figure = plt.figure(figsize=(7.4, 5.9))
    layout = figure.add_gridspec(2, 2, hspace=0.46, wspace=0.34, width_ratios=(1, 1.25))
    a, b, c = (figure.add_subplot(place) for place in (layout[0, 0], layout[0, 1], layout[1, :]))

    before = surplus.index <= "2018-12"
    a.plot(by_winds[before], surplus[before], "o", ms=2.8, color=GREY, alpha=0.75, mec="none")
    ends = np.array([-0.95, 0.95])
    a.plot(ends, planet["slope_months"] * ends, color=BLUE, lw=2)
    note = f"correlation {planet['correlation_months']:.2f}\nslope {planet['slope_months']:.2f}"
    a.text(-0.92, 1.12, note, color=BLUE, weight="bold", fontsize=8, va="top")
    a.set_xlim(-1, 1)
    a.set_ylim(-1.4, 1.25)
    a.set_xlabel(f"Predicted from the pressure pattern, {WATTS}")
    a.set_ylabel(f"Satellites less ten runs\nof one model, {WATTS}")
    title(a, "a  Months of 2003–2018")
    grid(a)
    store_panel(
        "ed_fig4a",
        {
            "Month": surplus.index[before],
            "Predicted from the pressure at sea level, 30 S-30 N (W m-2 of the global mean)": by_winds[
                before
            ].values,
            "Satellites less the mean of ten ECMWF runs, 30 S-30 N (W m-2 of the global mean)": surplus[
                before
            ].values,
        },
    )

    surplus_years, wind_years = yearly(surplus), yearly(by_winds)
    x = surplus_years.index.astype(int)
    shade(b, 2018.5, 2023.6)
    b.axhline(0, color=INK, lw=0.8)
    b.plot(x, wind_years, color=BLUE, lw=2)
    b.plot(x, surplus_years, color=ORANGE, lw=2, marker="o", ms=4.6, mec=SURFACE, mew=0.7)
    b.set_xlim(2002.4, 2023.7)
    b.set_xticks(range(2003, 2024, 5))
    b.set_ylabel(f"Tropics, {WATTS} of the global mean")
    note = "satellites less\nten runs"
    b.text(2017.9, 0.47, note, color=ORANGE, weight="bold", fontsize=8, ha="right", va="center")
    b.text(2019.0, -0.16, "winds", color=BLUE, weight="bold", fontsize=8, va="center")
    title(b, "b  The surplus and what winds explain")
    grid(b, "y")
    store_panel(
        "ed_fig4b",
        {
            "Year": x,
            "Satellites less the mean of ten ECMWF runs, 30 S-30 N (W m-2 of the global mean)": surplus_years.values,
            "What the winds explain (W m-2 of the global mean)": wind_years.values,
        },
    )

    years = np.arange(2014, 2024)
    shade(c, 2018.5, 2023.6)
    c.axhline(0, color=INK, lw=0.8)
    table = {"Year": years}
    for name, colour, shift, label in (
        ("planet", ORANGE, -0.19, "Planet"),
        ("X-SHiELD", GREEN, 0.19, "Model that resolves storms (3 km)"),
    ):
        values = [storms[name]["by_year_winds_out"][str(year)] for year in years]
        c.bar(years + shift, values, width=0.34, color=colour, label=label)
        table[f"{label} less the mean of ten ECMWF runs, winds out, 30 S-30 N (W m-2 of the global mean)"] = (
            values
        )
    c.set_xlim(2013.4, 2023.6)
    c.set_xticks(years)
    c.set_ylabel(f"Tropics, less ten runs of a coarser\nmodel, winds out, {WATTS} of the global mean")
    c.legend(frameon=False, fontsize=8, loc="upper left")
    title(c, "c  A model that resolves storms has it in 2019, not after 2020")
    grid(c, "y")
    store_panel("ed_fig4c", table)
    save(figure, "extended_data_figure_4")


# --- 5 ------------------------------------------------------------------------------------------------------------------


def clouds():
    stored = read_json("clouds", "tropics_against_ecmwf")["tropics"]
    figure = plt.figure(figsize=(7.4, 5.9))
    layout = figure.add_gridspec(2, 2, hspace=0.42, wspace=0.30)
    a, b, c = (figure.add_subplot(place) for place in (layout[0, :], layout[1, 0], layout[1, 1]))

    table = {}
    fields = (
        ("effect of clouds", "effect of the clouds", ORANGE),
        ("sunlight without clouds", "without clouds", BLUE),
    )
    for shift, (name, label, colour) in zip((-0.21, 0.21), fields):
        years = years_of(stored[name]["years_above_line"])
        a.bar(years.index + shift, years, 0.40, color=colour, label=label)
        table[f"Tropics, satellites less ECMWF model, {label} (W m-2 of the global mean)"] = years
    a.axhline(0, color=MUTED, lw=0.8)
    shade(a, 2018.5, 2023.6)
    a.set_xlim(2002.4, 2023.6)
    a.set_ylim(-0.32, 0.62)
    a.set_xticks(range(2003, 2024, 4))
    a.set_ylabel(f"Tropics, satellites less the\nECMWF model, {WATTS}")
    a.legend(frameon=False, fontsize=7.5, loc="upper left")
    title(a, "a  The surplus of the tropics is in the clouds")
    store_panel("ed_fig5a", pd.DataFrame(table).rename_axis("Year").reset_index())

    heights = read_json("clouds", "by_height")
    window = "2019-2021"
    learned = {
        ("CERES", "Below 3 km"): heights["ceres"]["low"]["line"][window],
        ("CERES", "Above 3 km"): heights["ceres"]["middle_and_high"]["line"][window],
        ("MISR", "Below 3 km"): heights["misr"]["below 3 km"]["line"],
        ("MISR", "Above 3 km"): heights["misr"]["above 3 km"]["line"],
    }
    model = {
        name: heights["low_clouds_of_the_ecmwf_model"][name.lower()]["line"][window]
        for name in ("CERES", "MISR")
    }
    b.axhline(0, color=INK, lw=0.9)
    rows = []
    for name, colour, shift in (("CERES", BLUE, -0.09), ("MISR", ORANGE, 0.09)):
        for place, height in ((-0.2, "Below 3 km"), (1, "Above 3 km")):
            value, half_width = learned[name, height]
            b.errorbar(
                place + shift,
                value,
                yerr=half_width,
                fmt="o",
                color=colour,
                ms=6.5,
                mec=SURFACE,
                mew=0.8,
                lw=1.8,
            )
            rows.append((name, height, "learned from the satellites", value, half_width))
        value, half_width = model[name]
        style = {"fmt": "D", "color": colour, "mfc": SURFACE, "mec": colour, "mew": 1.4, "ms": 5.5, "lw": 1.8}
        b.errorbar(0.2 + shift, value, yerr=half_width, **style)
        rows.append((name, "Below 3 km", "low clouds of the ECMWF model", value, half_width))
    b.set_xlim(-0.55, 1.45)
    b.set_ylim(-0.16, 0.72)
    b.set_xticks([0, 1], ["Below 3 km", "Above 3 km"])
    b.tick_params(axis="x", length=0, labelcolor=INK)
    b.set_ylabel(f"Not explained, {WATTS} of the\nglobe, 2019–2021")
    b.text(-0.5, 0.665, "CERES", color=BLUE, weight="bold", fontsize=8, va="center")
    b.text(-0.12, 0.665, "MISR", color=ORANGE, weight="bold", fontsize=8, va="center")
    b.plot(-0.46, 0.585, "o", color=MUTED, ms=5.5)
    b.text(-0.38, 0.585, "ocean’s contribution, from the satellites", fontsize=7, color=MUTED, va="center")
    b.plot(-0.46, 0.515, "D", mfc=SURFACE, mec=MUTED, ms=4.8, mew=1.2)
    b.text(-0.38, 0.515, "from the low clouds of the ECMWF model", fontsize=7, color=MUTED, va="center")
    title(b, "b  Clouds of the tropics by height")
    columns = [
        "Instrument",
        "Clouds",
        "The ocean's contribution is learned from",
        "Absorbed sunlight not explained, 30 S-30 N, 2019-2021 (W m-2 of the global mean)",
        "90 % half-width (W m-2)",
    ]
    store_panel("ed_fig5b", pd.DataFrame(rows, columns=columns))

    months = pd.read_csv(RESULTS / "supporting" / "droplets" / "worldwide_months.csv", index_col=0)
    aqua, npp, noaa20 = (
        months[f"droplet number, {name} (%)"].dropna() for name in ("Aqua", "Suomi NPP", "NOAA-20")
    )
    to_aqua = mean_of((aqua - npp).dropna(), ("2012-03", "2018-12"))
    to_npp = mean_of((npp - noaa20).dropna(), ("2018-05", "2023-12"))
    before = aqua["2003-01":"2018-12"]
    line = np.polyfit(decimal_year(before.index), before, 1)
    ends = np.array([2003, 2026])
    c.plot(ends, np.polyval(line, ends), color=GREY, lw=1.4, ls=DASHED)
    c.text(
        2012.2, np.polyval(line, 2012.2) + 1.1, "path of 2003–2018", color=MUTED, fontsize=7.5, rotation=-14
    )
    table = {}
    for name, series, colour, marker in (
        ("Aqua", aqua["2003-01":"2021-12"], INK, "o"),
        ("Suomi NPP", npp["2013-01":"2023-12"] + to_aqua, BLUE, "s"),
        ("NOAA-20", noaa20["2019-01":"2025-12"] + to_npp + to_aqua, ORANGE, "D"),
    ):
        values = yearly(series)
        values.index = values.index.astype(int)
        c.plot(
            values.index + 0.5,
            values,
            color=colour,
            lw=1.4,
            marker=marker,
            ms=3.8,
            mec=SURFACE,
            mew=0.6,
            label=name,
        )
        table[f"Droplet number over the oceans 60 S-60 N, {name} (%)"] = values
    counts = read_json("droplets_and_causes", "counts_by_year")["against 2003-01 to 2018-12"]
    models = {}
    for run, regions in counts.items():
        if run not in ("Aqua", "Terra", "Suomi NPP"):
            models.setdefault(run.split()[0], []).append(100 * years_of(regions["all seas 60 S-60 N"]))
    models = sum(sum(runs) / len(runs) for runs in models.values()) / len(models)
    c.plot(models.index + 0.5, models, color=GREEN, lw=2, label="Three models with\nreported emissions")
    table["Droplet number, mean of three models with reported emissions (%)"] = models
    shade(c, 2019, 2026.1)
    c.set_xlim(2002.9, 2026.1)
    c.set_xticks([year + 0.5 for year in range(2003, 2026, 4)], range(2003, 2026, 4))
    c.set_ylabel("Droplet number of clouds over the\noceans, change in %")
    c.legend(frameon=False, fontsize=7, loc="lower left", labelspacing=0.3)
    title(c, "c  Droplets over all oceans")
    table = pd.DataFrame(table).rename_axis("Year").reset_index()
    table["Line of 2003-2018 of Aqua, middle of the year (%)"] = np.polyval(line, table["Year"] + 0.5)
    store_panel("ed_fig5c", table)
    for axis in (a, b, c):
        grid(axis, "y")
    save(figure, "extended_data_figure_5")


# --- 6 ------------------------------------------------------------------------------------------------------------------


def droplets():
    ordinary = supporting("droplets/ordinary_years")
    satellites = ordinary["satellites"]["Aqua, winds taken out, no line, tropical seas"]
    weather = ordinary["models, weather alone"][
        "MRI-ESM3-4 over the observed ocean, 2019-2021 less 2003-2018"
    ]
    figure = plt.figure(figsize=(9.8, 7.4))
    layout = figure.add_gridspec(2, 1, hspace=0.42, height_ratios=(1.15, 1))
    top = layout[0].subgridspec(1, 2, wspace=0.72, width_ratios=(1.12, 1))
    a, b, c = figure.add_subplot(top[0]), figure.add_subplot(top[1]), figure.add_subplot(layout[1])

    rows = []

    def regression_line(entry, name, label=None, **style):
        reach = np.array([-2, 2]) * entry["scatter_ln_N"]
        a.plot(100 * reach, reach * entry["slope"], label=label, **style)
        rows.append((name, 100 * entry["scatter_ln_N"], entry["slope"] / 100, entry["correlation"]))

    for k, entry in enumerate(weather):
        label = "one model, weather alone (4 runs)" if k == 0 else None
        regression_line(
            entry, f"MRI-ESM3-4, run {k + 1}, weather alone", label, color=GREEN, lw=1.3, ls=DASHED
        )
    for k, entry in enumerate(satellites["blocks of 2003-2018"]):
        label = "satellites, five blocks of 2003–2018" if k == 0 else None
        first = 2003 + 3 * k
        regression_line(entry, f"Satellites, {first}-{first + 2} less other years", label, color=GREY, lw=1.5)
    regression_line(
        satellites["2019-2021"],
        "Satellites, 2019-2021 less 2003-2018",
        "satellites, 2019–2021",
        color=INK,
        lw=3,
    )
    a.axhline(0, color=INK, lw=0.7)
    a.axvline(0, color=INK, lw=0.7)
    a.set_xlim(-13.5, 13.5)
    a.set_ylim(-3.3, 4.6)
    legend = a.legend(loc="upper right", fontsize=7, labelspacing=0.3, handlelength=1.8, framealpha=1)
    legend.get_frame().set(facecolor=SURFACE, edgecolor="none")
    a.set_xlabel("Droplets of a place against the mean, %")
    a.set_ylabel(f"Sunlight of a place against the mean, {WATTS}")
    title(a, "a  The same relation in any three years")
    grid(a)
    columns = [
        "Line",
        "Scatter of the droplets over the places (%)",
        "Slope (W m-2 of the place per % of droplets)",
        "Correlation",
    ]
    store_panel("ed_fig6a", pd.DataFrame(rows, columns=columns))

    in_models = read_json("droplets_and_causes", "lost_droplets_in_models")["models"]
    man_made = supporting("droplets/man_made_sulphur")["all seas 60 S-60 N"]
    plumes = supporting("droplets/sulphur_and_plumes")["plumes"]
    known = []
    for model, entry in in_models.items():
        if "as a satellite counts" in entry["counts"]:
            values = entry["counts"]["as a satellite counts"]["tropical seas"]
            known.append((model, -values["sunlight_per_unit"] / 100, values["half_width_by_weather"] / 100))
    through = man_made["Aqua, man-made"]["sunlight_per_ln_N"]
    relative = float(np.hypot(man_made["runs"], man_made["turned"])) / man_made["sunlight_on_exposure"]
    nature = [("Man-made sulphur, 2005–2018", -through / 100, abs(through * relative) / 100)]
    for volcano in ("Kilauea", "Ambrym"):
        plume = plumes[volcano]
        half_width = plume["sunlight_half_width_runs"] / abs(plume["ln_N"]) / 100
        nature.append((f"Plume of {volcano}", -plume["ratio"] / 100, half_width))
    brightness = supporting("droplets/brightness_alone")["tropical seas"] / 100
    b.axvspan(0, brightness, color=GREY, alpha=0.18, lw=0)
    b.text(brightness + 0.006, 0.95, "brightness\nalone", va="center", fontsize=6.8, color=MUTED)
    b.axvline(0, color=INK, lw=0.9)
    row = 0
    for heading, group in (("In models, cause known", known), ("In nature", nature)):
        b.text(-0.035, -row, heading, ha="right", va="center", fontsize=8.2, weight="bold")
        for name, value, half_width in group:
            row += 1
            interval(b, value, half_width, -row, INK)
            b.text(-0.035, -row, name, ha="right", va="center", fontsize=8)
        row += 1
    b.set_xlim(-0.03, 0.40)
    b.set_ylim(-row + 0.4, 1.4)
    b.set_yticks([])
    b.spines["left"].set_visible(False)
    b.set_xlabel(f"More sunlight absorbed for each 1 %\nof droplets lost, {WATTS} of the place")
    title(b, "b  What a lost droplet lets in", x=-0.60)
    grid(b, "x")
    columns = [
        "Case",
        "Sunlight absorbed for each % of droplets lost (W m-2 of the place)",
        "90 % half-width",
    ]
    rows = [(name.replace("–", "-"), value, half_width) for name, value, half_width in known + nature]
    store_panel(
        "ed_fig6b",
        pd.DataFrame([*rows, ("Brightness of the clouds alone", brightness, np.nan)], columns=columns),
    )

    pairs = supporting("droplets/satellites_against_each_other")
    c.axhline(0, color=INK, lw=0.7)
    table = {}
    for name, period, colour, style, shift in (
        ("Terra less Aqua", "2003-2020", ORANGE, "-", 0.35),
        ("Terra less Suomi NPP", "2012-2020", ORANGE, DASHED, -0.35),
        ("Aqua less Suomi NPP", "2012-2022", INK, "-", -0.35),
    ):
        values = 100 * years_of(pairs[f"{name}, {period}, tropical seas"]["number"]["years"])
        values = values - values.loc[2012:2018].mean()
        c.plot(values.index, values, color=colour, lw=2.2, ls=style, marker="o", ms=4.5, mec=SURFACE, mew=0.6)
        place = values.index[-1] + 0.25, values.iloc[-1] + shift
        c.text(*place, name, color=colour, fontsize=8.5, weight="bold", va="center")
        table[f"Droplets of the tropical seas, {name} (%)"] = values
    c.set_xlim(2002.5, 2026.2)
    c.set_xticks(range(2003, 2023, 3))
    c.set_ylabel("Difference of the number\nof droplets, tropical seas, %")
    arrow = {"arrowstyle": "-", "color": MUTED, "lw": 0.8}
    c.annotate(
        "Suomi NPP jumps\n(September 2017)",
        (2017.7, 0.1),
        (2016.0, -1.9),
        fontsize=7.5,
        color=MUTED,
        ha="center",
        va="center",
        arrowprops=arrow,
        bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1},
    )
    title(c, "c  Terra and Aqua drift apart, and Suomi NPP cannot tell which is right")
    grid(c, "y")
    store_panel("ed_fig6c", pd.DataFrame(table).rename_axis("Year").reset_index())
    save(figure, "extended_data_figure_6")


# --- 7 ------------------------------------------------------------------------------------------------------------------


def half_years(series):
    """Means of half years, indexed by the middle of the half year."""
    middle = [int(month[:4]) + (0.25 if int(month[5:]) < 7 else 0.75) for month in series.index]
    return series.groupby(middle).mean()


def swarm(values, centre, step=0.1, gap=0.045):
    """Places for points of nearly equal height, spread sideways around CENTRE."""
    places = []
    for k, value in enumerate(values):
        near = [places[j] for j in range(k) if abs(values[j] - value) < gap]
        candidates = (centre + side * n * step for n in range(40) for side in (1, -1))
        places.append(next(x for x in candidates if all(abs(x - other) > 0.9 * step for other in near)))
    return places


def departures():
    figure = plt.figure(figsize=(9.2, 6.2))
    layout = figure.add_gridspec(2, 1, height_ratios=(1.1, 1), hspace=0.42)
    top = layout[0].subgridspec(1, 2, width_ratios=(2.15, 1), wspace=0.3)
    bottom = layout[1].subgridspec(1, 2, width_ratios=(0.62, 1.38), wspace=0.32)
    both_ends_of_the_record(figure.add_subplot(top[0]))
    models_in_place_of_the_planet(figure.add_subplot(top[1]))
    before_2002(figure.add_subplot(bottom[0]))
    two_swings(figure.add_subplot(bottom[1]))
    save(figure, "extended_data_figure_7")


def both_ends_of_the_record(axis):
    dates = supporting("early_record/dates_of_the_departures")
    early, late = (dates[f"CERES minus models, globe, {years}"] for years in ("2000-2018", "2003-2021"))
    ceres = half_years(pd.Series(early["series"]))
    later = half_years(pd.Series(late["series"]))
    ceres = pd.concat([ceres, later[later.index > 2019]])
    camera = supporting("early_record/seawifs_pass_time")["series_60S_60N"]
    seawifs = np.array(camera["seawifs_corrected"]) - np.array(camera["models"])
    seawifs = half_years(pd.Series(seawifs, camera["month"]))
    between = [value for month, value in early["series"].items() if "2003-01" <= month <= "2017-12"]
    first, second = (decimal_year([part["first_month_after"]])[0] for part in (early, late))
    axis.axhline(0, color=MUTED, lw=0.8)
    for part in (early, late):
        axis.axvspan(*decimal_year(part["range"]), color=ORANGE, alpha=0.16, lw=0)
    for start, end, level in (
        (1998, first - 0.04, early["before"]),
        (first - 0.04, second - 0.04, float(np.mean(between))),
        (second - 0.04, 2022, late["after"]),
    ):
        axis.plot([start, end], [level, level], color=INK, lw=1.4, ls=DASHED)
    axis.plot(seawifs.index, seawifs, color=BLUE, lw=1.6, marker="s", ms=4, mec=SURFACE, mew=0.6)
    axis.plot(ceres.index, ceres, color=INK, lw=1.9, marker="o", ms=4.6, mec=SURFACE, mew=0.6)
    axis.text(1998.1, 1.22, "SeaWiFS, ice-free ocean", color=BLUE, weight="bold", va="center")
    axis.text(2003.6, 0.62, "CERES, whole globe", color=INK, weight="bold", va="center")
    axis.annotate("", (2002.3, 0.72), (2003.5, 0.62), arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.8})
    note = f"until 2002: {signed(-early['size'])} ± {early['half_width']:.2f}"
    axis.text(first + 0.6, 1.02, note, va="center")
    note = f"2018 to 2021: {signed(late['size'])} ± {late['half_width']:.2f}"
    axis.text(decimal_year(late["range"])[0] - 0.2, -0.95, note, va="center", ha="right")
    axis.set_xlim(1997.6, 2022.2)
    axis.set_ylim(-1.4, 1.35)
    axis.set_xticks(range(1998, 2023, 4))
    axis.set_ylabel(f"Reflected sunlight, satellites\nminus models, {WATTS}")
    title(axis, "a  The planet leaves the models at both ends of the record", size=9, pad=6)
    grid(axis, "y")
    table = pd.DataFrame(
        {
            "CERES minus eight models, globe, reflected sunlight (W m-2)": ceres,
            "SeaWiFS minus eight models, ocean 60 S-60 N, reflected sunlight (W m-2)": seawifs,
        }
    )
    store_panel("ed_fig7a", table.rename_axis("Middle of the half year").reset_index())


def models_in_place_of_the_planet(axis):
    stored = supporting("departures/models_in_place_of_the_planet")

    def largest(group):
        rows = []
        for model, runs in stored[group]["by_run"].items():
            for run, windows in runs.items():
                rows.append((model, run, abs(windows["24"]["largest"]), abs(windows["9"]["largest"])))
        return rows

    older, new = largest("older models"), largest("new models")
    planet = [abs(stored["planet minus eight models"][months]["largest"]) for months in ("24", "9")]
    axis.fill_between([planet[0], 0.95], planet[1], 1.6, color=ORANGE, alpha=0.14, lw=0)
    for rows, colour, alpha in ((older, GREY, 0.8), (new, BLUE, 0.9)):
        x, y = [row[2] for row in rows], [row[3] for row in rows]
        axis.plot(x, y, ls="none", marker="o", ms=4.4, color=colour, alpha=alpha, mec=SURFACE, mew=0.4)
    axis.plot(*planet, ls="none", marker="D", ms=11, mfc="none", mec=INK, mew=2)
    axis.set_xlim(0, 0.95)
    axis.set_ylim(0, 1.6)
    axis.set_xticks((0, 0.3, 0.6, 0.9))
    axis.set_yticks((0, 0.5, 1.0, 1.5))
    axis.set_xlabel(f"Largest departure over two years,\n{WATTS}")
    axis.set_ylabel(f"Largest over nine months, {WATTS}")
    axis.text(0.66, 1.16, "the planet", weight="bold", fontsize=8, va="center", ha="right")
    note = f"{stored['new models']['models']} new models, {stored['new models']['runs']} runs"
    axis.text(0.93, 0.2, note, color=BLUE, weight="bold", fontsize=8, va="center", ha="right")
    note = f"{stored['older models']['models']} older models"
    axis.text(0.93, 0.08, note, color="#6f6d68", weight="bold", fontsize=8, va="center", ha="right")
    axis.text(0.935, 1.19, "farther", color="#b34a1f", fontsize=7.6, va="center", ha="right")
    title(axis, "b  How rare is this?", size=9, pad=6)
    grid(axis)
    rows = [("Planet minus eight models", "", *planet)]
    rows += [("New models", f"{model} {run}", x, y) for model, run, x, y in new]
    rows += [("Older models", f"{model} {run}", x, y) for model, run, x, y in older]
    columns = [
        "Group",
        "Run",
        "Largest departure over 24 months (W m-2)",
        "Largest departure over 9 months (W m-2)",
    ]
    store_panel("ed_fig7b", pd.DataFrame(rows, columns=columns))


def before_2002(axis):
    stored = supporting("early_record/real_winds")["30S-30N"]
    axis.axhline(0, color=MUTED, lw=0.8)
    axis.axhline(stored["ceres"], color=INK, lw=2)
    axis.text(2.02, stored["ceres"] + 0.02, "CERES", weight="bold", ha="right", va="bottom", fontsize=8)
    rows = [("CERES", "", stored["ceres"])]
    for centre, kind, colour, label in (
        (0.45, "refC1", GREY, "Models given the observed ocean only"),
        (1.4, "refC1SD", BLUE, "Models given the observed ocean and winds"),
    ):
        groups = {}
        for model, runs in stored["models"].items():
            if kind in runs:  # the two resolutions of EMAC have one vote together
                groups.setdefault("EMAC" if model.startswith("EMAC") else model, []).append(
                    runs[kind]["change"]
                )
        values = {model: float(np.mean(changes)) for model, changes in groups.items()}
        points = sorted(values.values())
        summary = stored["summary"][f"{kind}, all"]
        mean, half_width = summary["mean"], summary["half_width"]
        ends = [centre - 0.3, centre + 0.3]
        axis.plot(ends, [mean, mean], color=colour, lw=2)
        axis.fill_between(ends, mean - half_width, mean + half_width, color=colour, alpha=0.18, lw=0)
        axis.plot(
            swarm(points, centre), points, ls="none", marker="o", ms=5, color=colour, mec=SURFACE, mew=0.6
        )
        rows += [(label, model, value) for model, value in values.items()]
        rows += [(label, "mean", mean), (label, "90 % half-width of the mean", half_width)]
    axis.set_xlim(-0.05, 2.05)
    axis.set_ylim(-0.42, 0.95)
    axis.set_xticks((0.45, 1.4), ("real ocean\nonly", "real ocean\nand winds"))
    axis.tick_params(axis="x", length=0, labelcolor=INK, labelsize=8)
    axis.set_ylabel(f"Reflected sunlight,\n{WATTS}")
    title(axis, "c  Before 2002, tropics", size=9, pad=6)
    grid(axis, "y")
    columns = [
        "Group",
        "Model",
        "Reflected sunlight 30 S-30 N, March 2000-April 2002 minus 2003-2009 (W m-2)",
    ]
    store_panel("ed_fig7c", pd.DataFrame(rows, columns=columns))


def two_swings(axis):
    stored = supporting("departures/change_of_each_group")
    groups = (
        ("satellites", "the planet", INK),
        ("drawn to the real atmosphere", "models drawn to the real atmosphere", BLUE),
        ("seasonal forecasts, second month", "seasonal forecasts, second month", ORANGE),
        ("given only the ocean surface", "models given only the ocean surface", GREY),
    )
    axis.axhline(0, color=MUTED, lw=0.8)
    rows = []
    for k, (swing, label) in enumerate(
        (("earlier", "Nov 2016 to Jul 2017"), ("peak", "Sep 2019 to May 2020"))
    ):
        for j, (group, name, colour) in enumerate(groups):
            centre = k * 4.9 + j
            ends = [centre - 0.36, centre + 0.36]
            value = stored[group][swing][0]
            members = {member: entry[swing][0] for member, entry in stored[group]["members"].items()}
            points = sorted(members.values())
            axis.plot(ends, [value, value], color=colour, lw=2.4 if points else 4)
            rows.append((label, name, "mean", value))
            if points:
                half_width = stored[group]["spread of the members"][swing][1]
                axis.fill_between(ends, value - half_width, value + half_width, color=colour, alpha=0.2, lw=0)
                places = swarm(points, centre, 0.16, 0.05)
                axis.plot(places, points, ls="none", marker="o", ms=3.6, color=colour, alpha=0.5, mew=0)
                rows.append((label, name, "90 % half-width of the mean", half_width))
                rows += [(label, name, member, x) for member, x in members.items()]
            above = value > 0
            height = max([*points, value]) + 0.05 if above else min([*points, value]) - 0.05
            axis.text(
                centre, height, signed(value), ha="center", va="bottom" if above else "top", fontsize=7.6
            )
        axis.text(k * 4.9 + 1.5, -0.82, label, ha="center", va="top", fontsize=8)
    for j, (_, name, colour) in enumerate(groups):
        axis.text(-0.5, -0.12 - 0.155 * j, name, color=colour, fontsize=8, va="center", weight="bold")
    axis.set_xlim(-0.6, 8.5)
    axis.set_ylim(-0.78, 1.02)
    axis.set_xticks([])
    axis.set_ylabel(f"Absorbed sunlight above\nthe own line, {WATTS}")
    title(axis, "d  Two equal swings of the planet", size=9, pad=6)
    grid(axis, "y")
    columns = ["Swing", "Group", "Member", "Absorbed sunlight above the own line of 2003-2017 (W m-2)"]
    store_panel("ed_fig7d", pd.DataFrame(rows, columns=columns))


# --- 8 ------------------------------------------------------------------------------------------------------------------

SHORT_NAMES = {
    "GFDL AM4": "GFDL",
    "ACCESS-ESM1-6": "ACCESS",
    "UKCM2-0-LL": "UKCM2",
    "UKESM1-3-LL": "UKESM1-3",
    "ICON-XPP-1-1": "ICON",
    "CanESM5-1": "CanESM5",
}
LABEL_PLACES = {  # shift in points and alignment of the labels in ED Fig. 8a
    "ICON-XPP-1-1": (7, 0, "left", "center"),
    "NorESM2": (0, 7, "center", "bottom"),
    "CanESM5-1": (7, -3, "left", "center"),
    "GFDL AM4": (-4, 5, "right", "bottom"),
    "ACCESS-ESM1-6": (-7, 3, "right", "center"),
    "CESM2": (-4, 5, "right", "bottom"),
    "UKCM2-0-LL": (0, -8, "center", "top"),
    "UKESM1-3-LL": (-3, 7, "right", "bottom"),
    "HadGEM3": (5, -5, "left", "top"),
}


def sensitivity():
    figure, (a, b) = plt.subplots(1, 2, figsize=(9.2, 4.0), gridspec_kw={"wspace": 0.30})
    response_to_warming(a)
    limit_of_sensitivity(b)
    save(figure, "extended_data_figure_8")


def response_to_warming(axis):
    stored = supporting("climate_sensitivity/response_to_warming")
    observed = stored["observed"]
    half_width = float(np.hypot(0.11, 0.10))  # weather and calibration
    models = pd.DataFrame(stored["rows"]).T
    centre = models[["response", "trend"]].mean()
    warming = float(np.mean(list(stored["warming"].values())))
    slope = stored["all"]["slope"][0]
    ends = np.array([0.0, 2.15])
    axis.axhspan(observed - half_width, observed + half_width, color=INK, alpha=0.08, lw=0)
    axis.axhline(observed, color=INK, lw=1.8)
    axis.text(2.13, observed + 0.012, "Satellites", weight="bold", va="bottom", ha="right", fontsize=8)
    axis.plot(ends, centre.trend + slope * (ends - centre.response), color=BLUE, lw=2)
    axis.plot(ends, centre.trend + warming * (ends - centre.response), color=GREY, lw=1.6, ls=DASHED)
    axis.plot(models.response, models.trend, ls="none", marker="o", ms=7, color=BLUE, mec=SURFACE, mew=1)
    for model, row in models.iterrows():
        right, up, across, along = LABEL_PLACES[model]
        label = f"{SHORT_NAMES.get(model, model)}, {stored['sensitivity'][model]:.1f}"
        style = {"textcoords": "offset points", "ha": across, "va": along, "fontsize": 7.2, "color": MUTED}
        axis.annotate(label, (row.response, row.trend), (right, up), **style)
    height = centre.trend + slope * (2.13 - centre.response) + 0.012
    axis.text(2.13, height, "models", color=BLUE, ha="right", va="bottom", fontsize=8, weight="bold")
    height = centre.trend - warming * centre.response - 0.035
    axis.text(0.02, height, "slope of the\nobserved warming", color=MUTED, va="top", fontsize=7.8)
    axis.text(2.13, 0.03, "numbers: climate sensitivity, °C", color=MUTED, ha="right", fontsize=7.8)
    axis.set_xlim(0, 2.15)
    axis.set_ylim(0, 0.95)
    axis.set_xlabel(f"Response of absorbed sunlight to warming, {WATTS} per °C")
    axis.set_ylabel(f"Rise of absorbed sunlight 2003–2018,\ngiven the real ocean, {WATTS} per decade")
    title(axis, "a  Given the real ocean, 2003–2018", size=9, pad=6)
    grid(axis)
    table = pd.DataFrame(
        {
            "Model": models.index,
            "Response of absorbed sunlight to warming (W m-2 per degree C)": models.response.values,
            "Rise of absorbed sunlight 2003-2018 (W m-2 per decade)": models.trend.values,
            "Climate sensitivity (degrees C)": [stored["sensitivity"][model] for model in models.index],
        }
    )
    table.loc[len(table)] = ["Satellites (90 % half-width 0.15)", np.nan, observed, np.nan]
    store_panel("ed_fig8a", table)


def limit_of_sensitivity(axis):
    cases = supporting("climate_sensitivity/limit")["cases"]
    runs = [
        (model, run, SENSITIVITY[model], rise)
        for _, rise, model, run in runs_of_the_test()
        if run != "mean" and model in SENSITIVITY
    ]
    axis.plot(
        [row[2] for row in runs],
        [row[3] for row in runs],
        ls="none",
        marker="o",
        ms=3.6,
        color=BLUE,
        alpha=0.45,
        mec="none",
    )
    ends = np.array([1.2, 6.0])
    axis.plot(ends, UPPER_LIMIT[0] + UPPER_LIMIT[1] * ends, color=BLUE, lw=2)
    height = UPPER_LIMIT[0] + UPPER_LIMIT[1] * 2.95 + 0.06
    axis.text(
        2.95,
        height,
        "upper limit\nof the models",
        color=BLUE,
        ha="right",
        va="bottom",
        fontsize=8,
        weight="bold",
    )
    rows = [("Run of a model", f"{model} {run}", x, y, np.nan) for model, run, x, y in runs]
    for case, colour, place, label, label_height in (
        ("as published", INK, 6.25, "Satellites", 0.88),
        (
            "values of models in both departures",
            ORANGE,
            6.55,
            "values of models\nin the two gaps",
            0.42,
        ),
        ("months of both left out", GREY, 6.85, "months of the\ntwo gaps left out", 1.16),
    ):
        entry = cases[case]
        value, half_width, limit = (
            entry["sunlight"]["trend"],
            entry["sunlight"]["half_width"],
            entry["limit_of_sensitivity_K"],
        )
        low = value - half_width
        axis.plot([place, place], [low, value + half_width], color=colour, lw=2.2, clip_on=False)
        axis.plot(place, value, "o", ms=6.5, color=colour, mec=SURFACE, mew=0.8, clip_on=False)
        axis.plot([limit, place], [low, low], color=colour, lw=1.2, ls=DASHED, clip_on=False)
        axis.plot([limit, limit], [-0.32, low], color=colour, lw=1.2, ls=DASHED)
        axis.text(
            limit + 0.05, -0.285, f"{limit:.1f}", color=colour, weight="bold", va="bottom", fontsize=8.5
        )
        axis.text(7.05, label_height, label, color=colour, weight="bold", va="center", fontsize=8)
        rows.append(("Satellites", label.replace("\n", " "), limit, value, half_width))
    axis.set_xlim(1.2, 6.95)
    axis.set_ylim(-0.32, 1.45)
    axis.set_xlabel("Climate sensitivity of the model, °C")
    axis.set_ylabel(f"Rise of absorbed sunlight 2001–2023,\nfree-running models, {WATTS} per decade")
    title(axis, "b  The lowest sensitivity allowed", size=9, pad=6)
    grid(axis)
    columns = [
        "Kind",
        "Run, or treatment of the satellite record",
        "Climate sensitivity; for the satellites the lowest that is not excluded (degrees C)",
        "Rise of absorbed sunlight 2001-2023 (W m-2 per decade)",
        "90 % half-width (W m-2 per decade)",
    ]
    store_panel("ed_fig8b", pd.DataFrame(rows, columns=columns))


# --- 9 ------------------------------------------------------------------------------------------------------------------


def net_gain():
    stored = supporting("relation/net_gain_of_energy")
    years = pd.DataFrame(stored["years"])
    years.index = years.index.astype(int)
    window = stored["windows"]["2019-2025"]
    explained, by_network = years.forcing + years.ocean, years.forcing + years.network
    figure = plt.figure(figsize=(7.4, 5.9))
    layout = figure.add_gridspec(
        2, 2, height_ratios=(1.1, 1), width_ratios=(1.12, 1), hspace=0.45, wspace=0.66
    )
    a, b, c = (figure.add_subplot(place) for place in (layout[0, :], layout[1, 0], layout[1, 1]))

    shade(a, 2018.5, 2025.6)
    a.plot(years.index, explained, color=BLUE, lw=2)
    a.plot(years.index, by_network, color=GREY, lw=1.4, ls=DASHED)
    a.plot(years.index, years.gain, color=INK, lw=1.6, marker="o", ms=4.5, mec=SURFACE, mew=0.8)
    a.text(2022.6, years.gain[2023], "Satellites", ha="right", va="center", weight="bold")
    a.text(
        2025.75,
        explained[2025],
        "Forcing and the\nocean's contribution",
        va="center",
        color=BLUE,
        weight="bold",
    )
    a.text(
        2004.2,
        0.72,
        "the same with the neural network\nof other authors",
        color=MUTED,
        va="bottom",
        fontsize=8,
    )
    a.plot([2002.9, 2004.0], [0.84, 0.84], color=GREY, lw=1.4, ls=DASHED)
    a.set_xlim(2000.4, 2029.6)
    a.set_xticks(range(2001, 2026, 4))
    a.set_ylabel(f"Net gain of energy, {WATTS}\n{SINCE}")
    title(a, "a  Earth's gain of energy: the same direction, but not certain")
    store_panel(
        "ed_fig9a",
        {
            "Year": years.index,
            "Satellites, net gain (W m-2)": years.gain.values,
            "Forcing and the ocean's contribution, relation (W m-2)": explained.values,
            "Forcing and the ocean's contribution, neural network of Van Loon et al. (W m-2)": by_network.values,
        },
    )

    band = 2 * stored["scatter_of_the_rest_2003_2018"]
    b.axhspan(-band, band, color=GRID, alpha=0.8, lw=0)
    b.bar(years.index, years.rest, 0.62, color=[ORANGE if year >= 2019 else GREY for year in years.index])
    b.plot(years.index, years.rest_network, ls="none", marker="o", ms=4, mfc=SURFACE, mec=INK, mew=0.9)
    b.axhline(0, color=MUTED, lw=0.8)
    b.set_xlim(2000.3, 2025.8)
    b.set_xticks(range(2001, 2026, 6))
    b.set_ylim(-0.85, 1.05)
    b.set_ylabel(f"Satellites minus forcing\nand ocean, {WATTS}")
    note = "Band: two standard deviations of 2003–2018.\nCircles: with the neural network"
    b.text(2001.0, 1.02, note, fontsize=7, color=MUTED, va="top")
    title(b, "b  Not explained")
    store_panel(
        "ed_fig9b",
        {
            "Year": years.index,
            "Satellites minus forcing and ocean, relation (W m-2)": years.rest.values,
            "The same with the neural network of Van Loon et al. (W m-2)": years.rest_network.values,
            "Two standard deviations of 2003-2018 (W m-2)": band,
        },
    )

    parts = [
        ("Forcing", window["forcing"], GREEN),
        ("More sunlight from\nthe warmer ocean", window["ocean_sunlight"], BLUE),
        ("More heat to space", window["ocean_heat"], BLUE),
        ("Not explained", window["rest"], ORANGE),
    ]
    half_width, left = window["half_width"], 0.0
    for row, (name, value, colour) in enumerate(parts):
        last = name == "Not explained"
        c.barh(-row, value, 0.62, left=left, color=colour)
        c.plot([left + value] * 2, [-row - 0.31, -row - 0.69], color=MUTED, lw=0.6)
        label = signed(value) + (f" ± {half_width:.2f}" if last else "")
        c.text(
            max(left, left + value) + (half_width + 0.05 if last else 0.03),
            -row,
            label,
            va="center",
            fontsize=8,
        )
        left += value
    c.errorbar(window["gain"], -3, xerr=half_width, color=INK, lw=1.1, capsize=2.5)
    c.barh(-len(parts), window["gain"], 0.62, color=INK)
    c.text(window["gain"] + 0.03, -len(parts), signed(window["gain"]), va="center", fontsize=8)
    c.set_yticks([-row for row in range(len(parts) + 1)], [name for name, _, _ in parts] + ["Satellites"])
    c.tick_params(axis="y", length=0, labelcolor=INK)
    c.set_xlim(0, 1.35)
    c.set_xlabel(WATTS)
    c.spines["left"].set_visible(False)
    title(c, "c  2019–2025 against 2003–2018", x=-0.42)
    rows = [(name.replace("\n", " "), value, np.nan) for name, value, _ in parts]
    rows[-1] = (*rows[-1][:2], half_width)
    rows.append(("Satellites", window["gain"], np.nan))
    columns = [
        "Part of the change 2019-2025 against 2003-2018",
        "Net gain of energy (W m-2)",
        "90 % half-width (W m-2)",
    ]
    store_panel("ed_fig9c", pd.DataFrame(rows, columns=columns))
    for axis in (a, b):
        grid(axis, "y")
    grid(c, "x")
    save(figure, "extended_data_figure_9")


# --- 10 -----------------------------------------------------------------------------------------------------------------


def outlook():
    medium = supporting("climate_sensitivity/outlook")["medium"]
    summary = medium["summary"]
    planet = from_base(satellite_years(2001, 2025).absorbed)
    models = pd.DataFrame({model: years_of(entry["yearly"]) for model, entry in medium["models"].items()})
    mean, lowest, highest = models.mean(axis=1), models.min(axis=1), models.max(axis=1)
    figure, (a, b) = plt.subplots(
        1, 2, figsize=(7.4, 3.1), width_ratios=(1.45, 1), gridspec_kw={"wspace": 0.27}
    )
    a.axvspan(2025.5, 2060.5, color=GRID, alpha=0.35, lw=0)
    a.fill_between(models.index, lowest, highest, color=BLUE, alpha=0.15, lw=0)
    a.plot(models.index, mean, color=BLUE, lw=2)
    a.plot(planet.index, planet, color=INK, lw=2)
    a.text(2020.6, planet[2023] + 0.12, "Satellites", ha="right", weight="bold")
    a.text(2026.5, 3.05, f"{models.shape[1]} models, medium path\n(mean and range)", va="bottom", color=BLUE)
    a.text(2026.5, 4.15, "future", color=MUTED, va="top")
    a.set_xlim(2000.5, 2060.5)
    a.set_ylim(-1, 4.3)
    a.set_ylabel(f"Absorbed sunlight, {WATTS}\n{SINCE}")
    title(a, "a  Earth goes on darkening", size=9, pad=6)
    store_panel(
        "ed_fig10a",
        {
            "Year": models.index,
            "Satellites, absorbed sunlight (W m-2)": planet.reindex(models.index).values,
            "Six models on a medium path of emissions, mean (W m-2)": mean.values,
            "Lowest model (W m-2)": lowest.values,
            "Highest model (W m-2)": highest.values,
        },
    )

    rows = []
    for place, (period, label) in enumerate((("past", "2003–2025"), ("next", "2026–2050"))):
        below = 0
        for key, colour, name in (
            (f"by_warming_{period}", BLUE, "warming"),
            (f"emissions_{period}", ORANGE, "changed\nemissions"),
            (f"sun_{period}", GREY, "sun's cycle"),
        ):
            value, half_width = summary[key]
            b.bar(place, value, 0.56, bottom=below, color=colour, edgecolor=SURFACE, linewidth=1.5)
            if value > 0.1:
                text = f"{value:.2f}\n± {half_width:.2f}"
                b.text(place, below + value / 2, text, ha="center", va="center", color=SURFACE, fontsize=8)
            if place == 0:
                b.text(-0.34, below + value / 2, name, ha="right", va="center", fontsize=8)
            below += value
            rows.append((label.replace("–", "-"), name.replace("\n", " "), value, half_width))
        total = summary[period]
        b.text(place, below + 0.012, f"{total[0]:.2f}", ha="center", va="bottom", weight="bold")
        rows.append((label.replace("–", "-"), "all", total[0], total[1]))
    b.set_xticks((0, 1), ("2003–2025", "2026–2050"))
    b.tick_params(axis="x", length=0, labelcolor=INK)
    b.set_xlim(-1.45, 1.4)
    b.set_ylim(0, 0.68)
    b.set_ylabel(f"Pace, {WATTS} per decade")
    title(b, "b  What sets the pace", size=9, pad=6)
    columns = [
        "Years",
        "Part",
        "Pace of absorbed sunlight (W m-2 per decade)",
        "90 % half-width (W m-2 per decade)",
    ]
    store_panel("ed_fig10b", pd.DataFrame(rows, columns=columns))
    for axis in (a, b):
        grid(axis, "y")
    save(figure, "extended_data_figure_10")


FIGURES = {
    "observed_ocean": observed_ocean,
    "halves": halves,
    "methods": methods,
    "winds": winds,
    "clouds": clouds,
    "droplets": droplets,
    "departures": departures,
    "sensitivity": sensitivity,
    "net_gain": net_gain,
    "outlook": outlook,
}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
