"""Figures 1 to 4 of the paper, and the plotted numbers of every panel.

  1  departure     globe and tropics against ocean, sea ice and changed emissions, and what these do not explain
  2  evidence      the budget of 2022-2025; the surplus of the tropics by models, single instruments and reanalyses
  3  year_2026     a constant amount on top of the ocean's contribution; the year 2026, calculated and measured
  4  causes        where the surplus lies, sunlight and droplets by year, candidate causes

Reads   results/ of scripts 02 to 08, work/sunlight_left.npz (script 06); Fig. 1 also what scripts 02 and 03 read,
        Fig. 4 the land masks in data/raw/{era5_invariant,oisst_sst}
Writes  figures/figure_1.png and .pdf to figure_4, results/figure_data/fig1a.csv to fig4c.csv
Usage   python analysis/09_figures.py [departure] [evidence] [year_2026] [causes]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight import droplets
from sunlight.grids import BELTS
from sunlight.models import new_models_global, teachers_belt, teachers_global
from sunlight.months import decimal_year, mean_of, yearly
from sunlight.ocean import predictors
from sunlight.paths import RAW, RESULTS, WORK, read_json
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
from sunlight.relation import in_place_of_planet, learn, root_mean_square
from sunlight.satellites import ERROR_OF_THE_NEWEST_INSTRUMENT
from sunlight.statistics import Z90

WATTS = "W m$^{-2}$"
SINCE = "(change from the 2003–2018 mean)"


def monthly_table(folder):
    return pd.read_csv(RESULTS / folder / "months.csv", index_col=0)


def by_year(series):
    """Yearly means indexed by whole numbers."""
    years = yearly(series)
    return pd.Series(years.values, years.index.astype(int))


# --- Figure 1 -----------------------------------------------------------------------------------------------------------


def range_of_single_years(teachers, emissions_half_width, years):
    """90 % half-width of ocean plus emissions for single years.

    Every teacher in the place of the planet, and the error of the emissions, which grows with the distance from 2011.
    Years before 2003 get the error of the relation in 2003.
    """
    left_out = learn(predictors()[:"2014-12"], teachers.mean(axis=1)).left_out
    windows = {str(year): (f"{year}-01", f"{year}-12") for year in range(2003, 2026)}
    strays = in_place_of_planet(teachers, left_out, windows)
    widths = {}
    for year in years:
        relation = Z90 * root_mean_square(strays[str(max(year, 2003))])
        widths[year] = float(np.hypot(relation, emissions_half_width * abs(year + 0.5 - 2011) / 10))
    return pd.Series(widths)


def tropics_by_year():
    """Yearly budget of the tropics and of the rest of the Earth, 2001-2025, and January to September 2026."""
    table = monthly_table("tropics")["2001-01":"2025-12"]
    years = table.groupby(table.index.str[:4]).mean()
    years.index = years.index.astype(int)
    measured = read_json("year_2026", "measured")
    for belt in ("tropics", "beyond_30"):
        for part, key in (("satellites", "measured"), ("rest", "rest")):
            years.loc[2026, f"{belt} {part}"] = measured[belt]["January to September 2026"][key]
    return years


def departure():
    globe = pd.DataFrame(read_json("ocean_and_budget", "budget")["years"])
    globe.index = globe.index.astype(int)
    globe["explained"] = globe.ocean + globe.emissions
    width = range_of_single_years(teachers_global(), 0.20, globe.index)
    latest = read_json("year_2026", "measured")["globe"]["January to September 2026"]
    globe.loc[2026, ["satellites", "explained"]] = latest["measured"], latest["predicted_without_surplus"]
    width.loc[2026] = latest["half_width"]
    explained = globe.explained
    new_models = new_models_global()
    new_models = by_year(sum(new_models.values()) / len(new_models)).loc[2001:]
    years = tropics_by_year()
    planet, rest, beyond = years["tropics satellites"], years["tropics rest"], years["beyond_30 rest"]
    explained_tropics = planet - rest
    width_tropics = range_of_single_years(teachers_belt(BELTS["tropics"]), 0.12, range(2001, 2026))
    width_tropics.loc[2026] = read_json("year_2026", "prediction")["tropics"]["January to September 2026"][
        "half_width"
    ]

    figure = plt.figure(figsize=(7.4, 7.7))
    layout = figure.add_gridspec(3, 1, height_ratios=(1.1, 1.1, 0.95), hspace=0.36)
    a, b, c = (figure.add_subplot(layout[row]) for row in range(3))
    line = {"color": INK, "lw": 1.6, "marker": "o", "ms": 4.5, "mec": SURFACE, "mew": 0.8}
    label = "Ocean, ice and\nchanged emissions"

    a.fill_between(globe.index, explained - width, explained + width, color=BLUE, alpha=0.15, lw=0)
    a.plot(globe.index, explained, color=BLUE, lw=2)
    a.plot(new_models.index, new_models, color=GREY, lw=1.4, ls=DASHED)
    a.plot(globe.index, globe.satellites, **line)
    a.plot(2026, globe.satellites[2026], "o", ms=5, mfc=SURFACE, mec=INK, mew=1.3)
    a.text(2022.6, globe.satellites[2023], "Satellites", ha="right", va="center", color=INK, weight="bold")
    a.text(2026.9, explained[2026] - 0.12, label, va="center", color=BLUE, weight="bold")
    a.text(
        2026.9,
        globe.satellites[2026] + 0.05,
        "January–September 2026",
        va="center",
        color=MUTED,
        fontsize=7.5,
    )
    note = "Eight models given the observed\nocean and emissions (to 2021)"
    a.text(2004.4, 0.98, note, color=MUTED, va="center", fontsize=8)
    a.plot([2002.9, 2004.1], [1.06, 1.06], color=GREY, lw=1.4, ls=DASHED)
    a.set_ylim(-0.95, 2.05)
    title(a, "a  Globe: explained until 2018, then darker", pad=6)
    store_panel(
        "fig1a",
        {
            "Year (2026: January to September)": globe.index,
            "Satellites, globe (W m-2)": globe.satellites.values,
            "Ocean, ice and changed emissions (W m-2)": explained.values,
            "90 % half-width of single years (W m-2)": width.reindex(globe.index).values,
            "Eight models given the observed ocean and emissions (W m-2)": new_models.reindex(
                globe.index
            ).values,
        },
    )

    low, high = explained_tropics - width_tropics, explained_tropics + width_tropics
    b.fill_between(years.index, low, high, color=BLUE, alpha=0.15, lw=0)
    for year in years.index[years.index >= 2019]:
        ends = [explained_tropics[year], planet[year]]
        b.plot([year, year], ends, color=ORANGE, lw=5, alpha=0.45, solid_capstyle="butt")
    b.plot(years.index, explained_tropics, color=BLUE, lw=2)
    b.plot(years.index, planet, **line)
    b.plot(2026, planet[2026], "o", ms=5, mfc=SURFACE, mec=INK, mew=1.3)
    b.text(2022.6, planet[2023], "Satellites", ha="right", va="center", color=INK, weight="bold")
    b.text(2026.9, explained_tropics[2026] - 0.02, label, va="center", color=BLUE, weight="bold")
    b.text(2026.9, planet[2026] + 0.05, "January–September 2026", va="center", color=MUTED, fontsize=7.5)
    b.set_ylim(-0.85, 1.25)
    title(b, "b  Tropics (30° S–30° N): explained until 2018, then a surplus", pad=6)
    store_panel(
        "fig1b",
        {
            "Year (2026: January to September)": years.index,
            "Satellites, 30 S-30 N (W m-2 of the global mean)": planet.values,
            "Ocean, ice and changed emissions, 30 S-30 N (W m-2 of the global mean)": explained_tropics.values,
            "90 % half-width of single years (W m-2)": width_tropics.reindex(years.index).values,
        },
    )

    since_2003 = years.index >= 2003
    band = 2 * rest.loc[2003:2018].std()
    x = years.index[since_2003]
    c.fill_between([2000.4, 2026.6], -band, band, color=GRID, alpha=0.8, lw=0)
    c.plot([2000.4, 2026.6], [0, 0], color=INK, lw=0.8)
    c.plot(x, beyond[since_2003], color=GREY, lw=1.5, marker="s", ms=3.6, mec=SURFACE, mew=0.7)
    c.plot(x, rest[since_2003], color=ORANGE, lw=2.1, marker="o", ms=5, mec=SURFACE, mew=0.7)
    c.plot(2026, rest[2026], "o", ms=5.4, mfc=SURFACE, mec=ORANGE, mew=1.5)
    c.plot(2026, beyond[2026], "s", ms=4.4, mfc=SURFACE, mec=GREY, mew=1.2)
    c.set_ylim(-0.36, 0.68)
    c.text(2026.9, 0.33, "tropics", color=ORANGE, weight="bold", va="center")
    c.text(2026.9, 0.14, "beyond 30°", color=MUTED, weight="bold", va="center")
    title(c, "c  What ocean, ice and emissions do not explain", pad=6)
    store_panel(
        "fig1c",
        {
            "Year (2026: January to September)": x,
            "Tropics, not explained (W m-2 of the global mean)": rest[since_2003].values,
            "Beyond 30 degrees, not explained (W m-2 of the global mean)": beyond[since_2003].values,
            "Two standard deviations of the tropics in 2003-2018 (W m-2)": band,
        },
    )
    for axis in (a, b, c):
        shade(axis, 2018.5, 2026.6)
        axis.set_xlim(2000.4, 2031.8)
        axis.set_xticks(range(2001, 2027, 5))
        grid(axis, "y")
    label = f"Absorbed sunlight, change from the 2003–2018 mean, {WATTS} of the global mean"
    figure.text(0.028, 0.5, label, rotation=90, ha="center", va="center", fontsize=8.5, color=INK)
    save(figure, "figure_1")


# --- Figure 2 -----------------------------------------------------------------------------------------------------------


def evidence():
    figure = plt.figure(figsize=(7.4, 7.2))
    layout = figure.add_gridspec(
        2, 2, height_ratios=(1, 1.22), width_ratios=(1, 1.06), hspace=0.40, wspace=0.44
    )
    a, b, c = (figure.add_subplot(place) for place in (layout[0, 0], layout[0, 1], layout[1, :]))
    draw_budget(a)
    draw_reanalyses(b)
    draw_surplus(c)
    save(figure, "figure_2")


def draw_budget(axis):
    """Parts of the change of 2022-2025 against 2003-2018, globe."""
    result = read_json("ocean_and_budget", "budget")
    oceans = result["oceans"]["2022-2025"]["all_teachers"]
    window = result["windows"]["2022-2025"]
    without_error = (
        window["rest"] - ERROR_OF_THE_NEWEST_INSTRUMENT * 3 / 4
    )  # from 2023 on: three of the four years
    box = axis.get_position()
    axis.set_position([box.x0 + 0.10, box.y0, box.width - 0.10, box.height])

    def together(word):
        return sum(value for name, value in oceans.items() if name.startswith(word))

    parts = [
        ("Northern Pacific", oceans["northern Pacific"], BLUE),
        ("Northern Atlantic", oceans["northern Atlantic"], BLUE),
        ("Southern oceans", together("southern"), BLUE),
        ("Lost sea ice", together("ice"), BLUE),
        ("Tropical oceans", together("tropical") + oceans.get("northern Indian", 0), BLUE),
        ("Changed emissions", window["emissions"], GREEN),
        ("Not explained", window["rest"], ORANGE),
    ]
    left = 0.0
    for row, (name, value, colour) in enumerate(parts):
        last = name == "Not explained"
        axis.barh(-row, value, 0.62, left=left, color=colour, alpha=0.45 if last else 1.0)
        axis.plot([left + value] * 2, [-row - 0.31, -row - 0.69], color=MUTED, lw=0.6)
        if last:
            axis.barh(-row, without_error, 0.62, left=left, color=ORANGE)
        axis.text(max(left, left + value) + 0.03, -row, signed(value), va="center", fontsize=8, color=INK)
        left += value
    total = window["satellites"]
    axis.barh(-len(parts), total, 0.62, color=INK)
    axis.text(total + 0.03, -len(parts), signed(total), va="center", fontsize=8, color=INK)
    axis.set_yticks([-row for row in range(len(parts) + 1)], [name for name, _, _ in parts] + ["Satellites"])
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.set_xlim(0, 1.85)
    axis.set_xlabel(WATTS)
    axis.spines["left"].set_visible(False)
    title(axis, "a  Globe, 2022–2025 against 2003–2018", x=-0.66)
    grid(axis, "x")
    rows = [(name, value) for name, value, _ in parts]
    rows += [
        (
            "Not explained, with the best estimate of the error of the newest instrument taken out",
            without_error,
        ),
        ("Satellites", total),
    ]
    columns = ["Part of the change 2022-2025 against 2003-2018, globe", "Absorbed sunlight (W m-2)"]
    store_panel("fig2a", pd.DataFrame(rows, columns=columns))


def draw_reanalyses(axis):
    """Sunlight of the tropics less the ECMWF model, by year above the line of 2003-2018: satellites and reanalyses."""
    stored = read_json("instruments_and_reanalyses", "step_in_2019")["tropics"]

    def years_of(name):
        values = pd.Series(stored[name]["years_above_line"])
        return pd.Series(values.values, values.index.astype(int))

    single = pd.DataFrame(stored["single runs less the others"]["years_above_line"]).T
    band = float(single[:16].values.std() * Z90)
    shade(axis, 2018.5, 2023.6)
    axis.axhspan(-band, band, color=GRID, alpha=0.8, lw=0, zorder=0)
    axis.axhline(0, color=INK, lw=0.7)
    families = {
        "ERA5": "family IFS",
        "MERRA-2 and MERRA-2 GMI": "family GEOS",
        "JRA-3Q and JRA-55": "family JMA",
        "NOAA replay": "family GFS",
        "NCEP-DOE Reanalysis 2": "family NCEP 1990s",
    }
    table = {
        "Satellites": years_of("satellites"),
        "Mean of five families of reanalyses": years_of("five families"),
    }
    for label, name in families.items():
        table[label] = years_of(name)
        axis.plot(table[label].index, table[label], color=GREEN, lw=0.9, alpha=0.45)
    mean, planet = table["Mean of five families of reanalyses"], table["Satellites"]
    axis.plot(mean.index, mean, color=GREEN, lw=2.8)
    axis.plot(planet.index, planet, color=INK, lw=1.7, marker="o", ms=4.2, mec=SURFACE, mew=0.7)
    axis.text(2003.0, 0.93, "Satellites (CERES)", color=INK, weight="bold", fontsize=8, va="center")
    axis.text(2003.0, 0.80, "Reanalyses without CERES", color=GREEN, weight="bold", fontsize=8, va="center")
    axis.text(2003.0, 0.685, "thin: each of five families", color=MUTED, fontsize=7, va="center")
    axis.set_xlim(2002.4, 2023.7)
    axis.set_xticks(range(2003, 2024, 5))
    axis.set_ylim(-0.75, 1.03)
    axis.set_ylabel(f"Difference from the\nECMWF model, {WATTS}", labelpad=1)
    title(axis, "b  Tropics, by year")
    grid(axis, "y")
    columns = {
        f"{name} less ECMWF model, 30 S-30 N (W m-2 of the global mean)": values
        for name, values in table.items()
    }
    panel = pd.DataFrame(columns).rename_axis("Year").reset_index()
    panel["90 % range of single ECMWF runs, half-width (W m-2)"] = band
    store_panel("fig2b", panel)


def draw_surplus(axis):
    """The surplus of the tropics and what is left beyond 30 degrees, by models, single instruments and reanalyses."""
    surplus = read_json("tropics", "surplus")
    alone = read_json("instruments_and_reanalyses", "single_instruments")
    air = read_json("instruments_and_reanalyses", "reanalyses")

    def of_relation(belt):
        window = surplus["relation"][belt]["windows"]["2019-2025"]
        return window["rest"], window["half_width"]

    def of_model(model, belt, window):
        return surplus["over_observed_ocean"][model][belt]["line"][window]

    both = ("tropics", "beyond_30")
    groups = {
        "Satellites less models": [
            ("Relation between ocean and sunlight", "2019–2025", *(of_relation(belt) for belt in both)),
            *(
                (name, window.replace("-", "–"), *(of_model(model, belt, window) for belt in both))
                for name, model, window in (
                    ("ECMWF model over the observed ocean", "ECMWF IFS", "2019-2023"),
                    ("E3SM version 3, the same", "E3SM 3.0", "2019-2022"),
                    ("Eight new models, the same", "new models", "2019-2021"),
                )
            ),
        ],
        "Single instruments": [
            (f"CERES on {name} alone", "2019–2021", alone[f"{name}, relation"]["line"]["2019-2021"], None)
            for name in ("Terra", "Aqua")
        ],
        "Reanalyses less model": [
            (
                "Five families, without CERES",
                "2019–2023",
                *(air[belt]["five families less ECMWF model"]["line"]["2019-2023"] for belt in both),
            )
        ],
    }
    box = axis.get_position()
    axis.set_position([box.x0 + 0.31, box.y0, box.width - 0.31, box.height])
    axis.axvline(0, color=INK, lw=0.9)
    height, rows = 0.0, []
    for heading, entries in groups.items():
        axis.text(-0.99, height + 0.02, heading, va="center", fontsize=8, color=INK, weight="bold")
        height -= 0.72
        for name, window, in_tropics, outside in entries:
            for shift, values, colour in (
                (0.15 if outside else 0, in_tropics, ORANGE),
                (-0.15, outside, GREY),
            ):
                if values:
                    value, width = values
                    ends = [value - width, value + width]
                    axis.plot(ends, [height + shift] * 2, color=colour, lw=2.2, solid_capstyle="butt")
                    axis.plot(value, height + shift, "o", ms=5.6, color=colour, mec=SURFACE, mew=0.9)
            axis.text(-0.53, height, name, ha="right", va="center", fontsize=8, color=INK)
            axis.text(-0.51, height, window, va="center", fontsize=7, color=MUTED)
            outside = outside or (np.nan, np.nan)
            rows.append((heading, name, window.replace("–", "-"), *in_tropics, *outside))
            height -= 0.86
        height -= 0.35
    axis.set_xlim(-0.36, 0.72)
    axis.set_ylim(height + 0.70, 0.75)
    axis.set_yticks([])
    axis.spines["left"].set_visible(False)
    axis.set_xlabel(f"Not explained, {WATTS} of the global mean")
    axis.text(0.33, 0.42, "tropics", color=ORANGE, weight="bold", ha="center", fontsize=8.5)
    axis.text(-0.02, 0.42, "beyond 30°", color=MUTED, weight="bold", ha="right", fontsize=8.5)
    title(axis, "c  The surplus of the tropics, by models, instruments and reanalyses", x=-0.57)
    grid(axis, "x")
    columns = [
        "Group",
        "Method",
        "Years",
        "Tropics, not explained (W m-2 of the global mean)",
        "Tropics, 90 % half-width (W m-2)",
        "Beyond 30 degrees, not explained (W m-2 of the global mean)",
        "Beyond 30 degrees, 90 % half-width (W m-2)",
    ]
    store_panel("fig2c", pd.DataFrame(rows, columns=columns))


# --- Figure 3 -----------------------------------------------------------------------------------------------------------

YEAR_LABELS = {  # shifts of the labels in Fig. 3a
    "2019": (0.02, 0.04, "left"),
    "2020": (-0.02, 0.055, "right"),
    "2021": (0.0, 0.07, "right"),
    "2022": (0.03, -0.045, "left"),
    "2023": (-0.025, 0.02, "right"),
    "2024": (-0.02, 0.05, "right"),
    "2025": (0.03, -0.02, "left"),
    "2026": (0.0, -0.085, "center"),
}


def three_months(series):
    """Running means over three months, given for the month in the middle."""
    return series.rolling(3, center=True).mean().dropna()


def year_2026():
    prediction, measured = read_json("year_2026", "prediction"), read_json("year_2026", "measured")
    surplus = read_json("tropics", "surplus")["relation"]["tropics"]["windows"]["2019-2025"]["rest"]
    figure = plt.figure(figsize=(7.4, 6.5))
    layout = figure.add_gridspec(
        2, 2, height_ratios=(1, 1.02), width_ratios=(1, 1.02), hspace=0.44, wspace=0.42
    )
    draw_constant_amount(figure.add_subplot(layout[0, 0]), prediction, measured, surplus)
    draw_predictions(figure.add_subplot(layout[0, 1]), prediction, measured)
    draw_months(figure.add_subplot(layout[1, :]), prediction, measured, surplus)
    save(figure, "figure_3")


def draw_constant_amount(axis, prediction, measured, surplus):
    """Tropics by year: satellites less changed emissions against the ocean's contribution."""
    before = monthly_table("tropics")["2003-01":"2025-12"]
    ocean, rest = yearly(before["tropics ocean"]), yearly(before["tropics rest"])
    ocean["2026"] = prediction["tropics"]["January to September 2026"]["ocean"]
    rest["2026"] = measured["tropics"]["January to September 2026"]["rest"]
    observed = ocean + rest
    since = ocean.index >= "2019"
    ends = np.array([-0.36, 0.52])
    axis.plot(ends, ends, color=MUTED, lw=1.2)
    axis.plot(ends, ends + surplus, color=ORANGE, lw=1.6)
    axis.plot(ocean[~since], observed[~since], "o", ms=5, color=GREY, mec=SURFACE, mew=0.7)
    axis.plot(ocean[since], observed[since], "o", ms=6, color=ORANGE, mec=SURFACE, mew=0.7)
    for year, (right, up, side) in YEAR_LABELS.items():
        place = ocean[year] + right, observed[year] + up
        axis.text(*place, year, fontsize=7, color=ORANGE, ha=side, va="center")
    axis.set_xlim(-0.4, 0.58)
    axis.set_ylim(-0.5, 1.06)
    axis.set_xlabel(f"Ocean’s contribution, {WATTS}")
    axis.set_ylabel(f"Satellites less emissions, {WATTS}")
    axis.text(-0.37, 0.96, "2019–2026", color=ORANGE, weight="bold", fontsize=8.5)
    axis.text(0.57, -0.42, "2003–2018", color=MUTED, weight="bold", fontsize=8.5, ha="right")
    title(axis, "a  A constant amount on top")
    grid(axis)
    store_panel(
        "fig3a",
        {
            "Year (2026: January to September)": ocean.index,
            "Ocean's contribution, 30 S-30 N (W m-2 of the global mean)": ocean.values,
            "Satellites less changed emissions, 30 S-30 N (W m-2 of the global mean)": observed.values,
        },
    )


def draw_predictions(axis, prediction, measured):
    """Sunlight of three periods of 2026, calculated with and without the surplus and measured, for the tropics, for
    the rest of the Earth and for the globe.
    """
    periods = (
        ("Jan–Jul", "January to July 2026"),
        ("Aug–Sep", "August and September 2026"),
        ("Oct", "October 2026"),
    )
    rows, top = [], 0.0
    for belt, name in (("tropics", "Tropics"), ("beyond_30", "Beyond 30°"), ("globe", "Globe")):
        axis.text(-1.16, top + 0.37, name, va="center", fontsize=8.2, color=INK, weight="bold")
        for row, (label, period) in enumerate(periods):
            height = top - 0.36 * row
            told = prediction[belt][period]
            value, width, without = told["predicted"], told["half_width"], told["predicted_without_surplus"]
            seen = measured[belt].get(period, {}).get("measured")
            to_come = seen is None
            style = {"lw": 1.4, "ls": (0, (3, 1.6))} if to_come else {"lw": 2}
            axis.text(-0.08, height, label, ha="right", va="center", fontsize=7.4, color=MUTED)
            axis.plot(
                [value - width, value + width], [height] * 2, color=ORANGE, solid_capstyle="butt", **style
            )
            for x, colour, size in ((without, BLUE, 4.6), (value, ORANGE, 5.8)):
                face, edge = (SURFACE, colour) if to_come else (colour, SURFACE)
                axis.plot(x, height, "o", ms=size, mfc=face, mec=edge, mew=1.4 if to_come else 0.8)
            if not to_come:
                axis.plot(seen, height, "D", ms=4.6, color=INK, mec=SURFACE, mew=0.8)
            rows.append(
                {
                    "Region": name.replace("°", " degrees"),
                    "Period": period,
                    "Calculated with the surplus (W m-2 of the global mean)": value,
                    "90 % half-width (W m-2)": width,
                    "Calculated without the surplus (W m-2 of the global mean)": without,
                    "Measured (W m-2 of the global mean)": np.nan if to_come else seen,
                }
            )
        top -= 1.42
    axis.axvline(0, color=INK, lw=0.7)
    axis.set_xlim(0, 3.55)
    axis.set_ylim(-3.75, 1.62)
    axis.set_yticks([])
    axis.spines["left"].set_visible(False)
    axis.set_xlabel(f"Change from the 2003–2018 mean, {WATTS}")
    legend = (
        ("measured", "D", INK, SURFACE),
        ("with the surplus", "o", ORANGE, SURFACE),
        ("without it", "o", BLUE, SURFACE),
        ("not yet released", "o", SURFACE, ORANGE),
    )
    for row, (label, marker, face, edge) in enumerate(legend):
        height = 1.42 - 0.31 * row
        axis.plot(2.2, height, marker, ms=4.8, mfc=face, mec=edge, mew=1.2)
        axis.text(2.32, height, label, fontsize=7, va="center")
    title(axis, "b  2026, calculated and measured", x=-0.33)
    grid(axis, "x")
    store_panel("fig3b", rows)


def draw_months(axis, prediction, measured, surplus):
    """Sunlight of the tropics in means of three months, with and without the surplus, and as measured."""
    past = monthly_table("tropics")[:"2025-12"].dropna()
    ocean, emissions = (pd.Series(prediction["months"]["tropics"][part]) for part in ("ocean", "emissions"))
    rest = pd.Series(measured["tropics"]["rest_by_month"])["2026-01":]
    explained = pd.concat(
        [past["tropics satellites"] - past["tropics rest"], (ocean + emissions)["2026-01":]]
    )
    planet = pd.concat([past["tropics satellites"], (rest + ocean + emissions).dropna()])
    told, seen = three_months(explained)["2024-01":], three_months(planet)["2024-01":]
    predicted = told.index >= "2025-12"
    x = decimal_year(told.index)
    shade(axis, 2026, 2026 + 10 / 12, alpha=0.55)
    axis.fill_between(x, told, told + surplus, color=ORANGE, alpha=0.22, lw=0)
    axis.plot(x, told, color=BLUE, lw=2)
    axis.plot(x[~predicted], (told + surplus)[~predicted], color=ORANGE, lw=2)
    axis.plot(x[predicted], (told + surplus)[predicted], color=ORANGE, lw=2, ls=DASHED)
    axis.plot(decimal_year(seen.index), seen, color=INK, lw=1.6, marker="o", ms=3.6, mec=SURFACE, mew=0.6)
    october = prediction["tropics"]["October 2026"]
    style = {"color": ORANGE, "lw": 1.6, "capsize": 3, "marker": "o", "ms": 6.5, "mfc": SURFACE, "mew": 1.6}
    axis.errorbar(2026 + 9.5 / 12, october["predicted"], october["half_width"], mec=ORANGE, **style)
    axis.set_xlim(2024.05, 2027.12)
    axis.set_ylim(-0.42, 2.42)
    axis.set_xticks([2024.5, 2025.5, 2026.5], ["2024", "2025", "2026"])
    axis.tick_params(axis="x", length=0)
    for year in (2025, 2026):
        axis.axvline(year, color=MUTED, lw=0.6)
    axis.axhline(0, color=INK, lw=0.8)
    axis.set_ylabel(
        f"Sunlight absorbed between 30° S and\n30° N, {WATTS} of the global mean\n(change from the 2003–2018 mean)"
    )
    axis.text(2025.42, 0.94, "Satellites", color=INK, weight="bold", ha="center")
    note = "calculated before\nthe data were read"
    axis.text(2026.025, 2.24, note, color=MUTED, fontsize=7.5, va="center")
    note = "October 2026,\nnot yet released"
    axis.text(2026.885, 2.24, note, color=MUTED, fontsize=7.5, va="center")
    bold = {"weight": "bold", "va": "center", "fontsize": 8}
    axis.text(2026.885, told.iloc[-1] - 0.02, "Ocean and\nemissions", color=BLUE, **bold)
    axis.text(2026.885, told.iloc[-1] + surplus + 0.13, "with the\nsurplus", color=ORANGE, **bold)
    title(axis, "c  The tropics month by month")
    grid(axis, "y")
    rows = pd.DataFrame(
        {
            "Month in the middle of three": told.index,
            "Ocean, ice and changed emissions, 30 S-30 N (W m-2 of the global mean)": told.values,
            "The same with the surplus of 2019-2025 (W m-2 of the global mean)": (told + surplus).values,
            "Satellites (W m-2 of the global mean)": seen.reindex(told.index).values,
            "Calculated for October 2026 (W m-2 of the global mean)": np.nan,
            "Its 90 % half-width (W m-2)": np.nan,
        }
    )
    rows.iloc[-1, -2:] = october["predicted"], october["half_width"]
    store_panel("fig3c", rows)


# --- Figure 4 -----------------------------------------------------------------------------------------------------------

DIVERGING = LinearSegmentedColormap.from_list(
    "sunlight", ["#184f95", "#6da7ec", "#f0efec", "#ec835a", "#a8321a"]
)


def map_of_the_surplus():
    """Sunlight left by ocean and winds over the sea, 2019-2023 less 2003-2018: means over 3 by 3 boxes of 5 degrees."""
    stored = np.load(WORK / "sunlight_left.npz")
    months, left = stored["months"].astype(str), stored["planet"].astype("f8")
    change = np.nanmean(left[(months >= "2019-01") & (months <= "2023-12")], 0) - np.nanmean(
        left[months <= "2018-12"], 0
    )
    share, _ = droplets.sea_cells()
    sea = (share > 0.33).reshape(24, 72)
    weights = (np.cos(np.deg2rad(droplets.BOX_LATITUDE)) * share).reshape(24, 72) * sea
    values = np.where(sea, change.reshape(24, 72), 0)

    def neighbours(field):
        padded = np.pad(field, ((1, 1), (0, 0)))
        return sum(np.roll(padded[1 + i : 25 + i], j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1))

    return np.where(sea, neighbours(values * weights) / np.maximum(neighbours(weights), 1e-9), np.nan)


def draw_map(figure, place):
    field = map_of_the_surplus()
    axis = figure.add_subplot(place)
    mesh = axis.pcolormesh(
        np.arange(0, 361, 5),
        np.arange(-60, 61, 5),
        field,
        cmap=DIVERGING,
        vmin=-5,
        vmax=5,
        shading="flat",
        rasterized=True,
    )
    mask = xr.open_dataset(RAW / "oisst_sst" / "lsmask.oisst.nc").lsmask.isel(time=0)[::4, ::4]
    axis.contourf(mask.lon, mask.lat, (mask.values != 1).astype(float), levels=[0.5, 1.5], colors=["#d5d4cf"])
    for latitude in (-30, 30):
        axis.axhline(latitude, color=INK, lw=0.6, ls=(0, (3, 2)))
    axis.set_xlim(0, 360)
    axis.set_ylim(-60, 60)
    axis.set_xticks([])
    axis.set_yticks([-60, -30, 0, 30, 60], ["60° S", "30° S", "0°", "30° N", "60° N"], fontsize=7)
    for side in ("top", "right"):
        axis.spines[side].set_visible(True)
    title(axis, "a  Not explained by ocean and winds", pad=6)
    box = axis.get_position()
    bar = figure.add_axes([box.x0 + 0.06, box.y0 - 0.026, box.width - 0.12, 0.011])
    figure.colorbar(mesh, cax=bar, orientation="horizontal", ticks=[-4, -2, 0, 2, 4])
    bar.tick_params(labelsize=7, length=2)
    bar.set_xlabel(f"{WATTS} of the place, 2019–2023 less 2003–2018", fontsize=7.5, labelpad=1)
    longitude, latitude = np.meshgrid(np.arange(2.5, 360, 5), np.arange(-57.5, 60, 5))
    table = pd.DataFrame(
        {
            "Longitude (degrees east)": longitude.ravel(),
            "Latitude (degrees north)": latitude.ravel(),
            "Absorbed sunlight not explained by ocean and winds (W m-2 of the place)": field.ravel(),
        }
    )
    store_panel("fig4a", table.dropna())


def draw_years(figure, place):
    """Sunlight of the tropics beyond ocean and emissions, and droplets beyond the models, by year."""
    rows = place.subgridspec(2, 1, hspace=0.30)
    rest = monthly_table("tropics")["tropics rest"].dropna()
    rest = rest - mean_of(rest, ("2003-01", "2018-12"))
    rest = by_year(rest["2003-01":"2025-12"])
    top, bottom = figure.add_subplot(rows[0]), figure.add_subplot(rows[1])
    for axis in (top, bottom):
        shade(axis, 2018.5, 2025.8, GREY, 0.13)
        axis.axhline(0, color=INK, lw=0.7)
        axis.set_xlim(2002.3, 2025.8)
        axis.set_xticks(range(2003, 2026, 5))
        axis.tick_params(labelsize=7.5)
        grid(axis, "y")
    top.plot(rest.index, rest, color=ORANGE, lw=1.8, marker="o", ms=4, mec=SURFACE, mew=0.6)
    top.set_xticklabels([])
    top.set_ylim(-0.32, 0.72)
    top.text(
        2003.0,
        0.55,
        f"Sunlight of the tropics, {WATTS}",
        fontsize=7.6,
        color=ORANGE,
        weight="bold",
        va="center",
    )
    title(top, "b  Beyond ocean and reported emissions", x=-0.06, pad=6)

    stored = read_json("droplets_and_causes", "since_2019")["satellites_less_models"]
    table = {
        "Year": rest.index,
        "Sunlight of the tropics not explained (W m-2 of the global mean)": rest.values,
    }
    for satellite, colour, last in (("Aqua", INK, 2021), ("Terra", BLUE, 2020)):
        years = pd.Series(stored[f"{satellite} less mean of three models, tropical seas"]["years"])
        years.index = years.index.astype(int)
        before = years.loc[:2018]
        line = np.polyfit(before.index, before, 1)
        years = years - before.mean()
        ends = [2003, last + 0.3]
        bottom.plot(ends, np.polyval(line, ends) - before.mean(), color=colour, lw=1, ls=(0, (4, 3)))
        bottom.plot(years.index, years, color=colour, lw=0, marker="o", ms=4, mec=SURFACE, mew=0.6)
        height = np.polyval(line, last) - before.mean()
        bottom.text(last + 0.7, height, satellite, fontsize=7.6, color=colour, weight="bold", va="center")
        table[f"Droplets of the tropical seas, {satellite} less three models (%)"] = years.reindex(
            rest.index
        ).values
        table[f"Line of 2003-2018, {satellite} (%)"] = np.where(
            rest.index <= last, np.polyval(line, rest.index) - before.mean(), np.nan
        )
    bottom.set_ylim(-7.5, 7.2)
    bottom.text(
        2003.0, 5.6, "Droplets of tropical clouds, %", fontsize=7.6, color=INK, weight="bold", va="center"
    )
    store_panel("fig4b", table)


def draw_causes(figure, place):
    result = read_json("droplets_and_causes", "causes")
    surplus, surplus_width = result["surplus"]
    axis = figure.add_subplot(place)
    box = axis.get_position()
    axis.set_position([box.x0 + 0.33, box.y0, box.width - 0.45, box.height])
    axis.axvspan(surplus - surplus_width, surplus + surplus_width, color=ORANGE, alpha=0.16, lw=0)
    axis.axvline(surplus, color=ORANGE, lw=1.6)
    axis.axvline(0, color=INK, lw=0.9)
    for row, cause in enumerate(result["candidates"]):
        value, width = cause["value"], cause["half_width"]
        axis.plot([value - width, value + width], [-row, -row], color=INK, lw=2, solid_capstyle="butt")
        axis.plot(value, -row, "o", ms=6, color=INK, mec=SURFACE, mew=0.9)
        name = cause["name"].replace(", by ", ", by the count of ")
        axis.text(-0.205, -row, name, ha="right", va="center", fontsize=8.2, color=INK)
        written = "0.00" if abs(value) < 0.005 else signed(value)
        axis.text(
            0.73, -row, f"{written} ± {width + 1e-9:.2f}", ha="right", va="center", fontsize=7.6, color=MUTED
        )
    value, width = result["all_together"]
    row = len(result["candidates"]) + 0.25
    axis.plot([value - width, value + width], [-row, -row], color=INK, lw=3.2, solid_capstyle="butt")
    axis.plot(value, -row, "D", ms=6.5, color=INK, mec=SURFACE, mew=0.9)
    bold = {"va": "center", "ha": "right", "color": INK, "weight": "bold"}
    axis.text(-0.205, -row, "All together, with the count of Aqua", fontsize=8.2, **bold)
    axis.text(0.73, -row, f"{signed(value)} ± {width:.2f}", fontsize=7.6, **bold)
    axis.set_xlim(-0.19, 0.5)
    axis.set_ylim(-row - 0.65, 1.05)
    axis.set_yticks([])
    axis.spines["left"].set_visible(False)
    axis.text(surplus + 0.008, 0.72, "the surplus", color=ORANGE, weight="bold", fontsize=8.5, va="center")
    axis.set_xlabel(f"Sunlight absorbed in the tropics since 2019, {WATTS} of the global mean")
    title(axis, "c  What could cause the surplus?", x=-1.03)
    grid(axis, "x")
    rows = [{"name": "The surplus, winds taken out", "value": surplus, "half_width": surplus_width}]
    rows += [
        *result["candidates"],
        {"name": "All together, with the count of Aqua", "value": value, "half_width": width},
    ]
    table = pd.DataFrame(rows)
    table.columns = ["Candidate cause", "Best value (W m-2 of the global mean)", "90 % half-width (W m-2)"]
    store_panel("fig4c", table)


def causes():
    figure = plt.figure(figsize=(7.4, 6.9))
    layout = figure.add_gridspec(
        2, 2, height_ratios=(0.72, 1), width_ratios=(1.25, 1), hspace=0.52, wspace=0.22
    )
    draw_map(figure, layout[0, 0])
    draw_years(figure, layout[0, 1])
    draw_causes(figure, layout[1, :])
    save(figure, "figure_4")


FIGURES = {"departure": departure, "evidence": evidence, "year_2026": year_2026, "causes": causes}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
