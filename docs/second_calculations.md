# Second calculations

The key numbers of the article were calculated a second time with separate code from the same source files, without use of the
first code or its results. W m⁻² of the global mean unless stated otherwise; ranges are 90%.

| Quantity | Main calculation | Second calculation |
|---|---|---|
| Globe, not explained, 2022–2025 | 0.53 ± 0.38 | 0.56 ± 0.37 |
| Globe, simpler version, 2022–2025 | 0.36 ± 0.30 | 0.40 ± 0.28 |
| Globe, relation learned from 35 other models, 2019–2025 | 0.50 ± 0.30 | 0.33 ± 0.28 |
| Tropics, four methods | 0.32 to 0.34 | 0.29 to 0.35 |
| Beyond 30°, four methods | 0.03 to 0.18 | 0.00 to 0.19 |
| Tropics if (nearly) all emissions acted there, 2019–2025 | 0.10 | 0.17 |
| Constant amount in the tropics, relation / ECMWF model, 2019–2025 | 0.33 ± 0.08 / – | 0.28 to 0.29 ± 0.09 / 0.33 ± 0.10 |
| Five families of reanalyses / four centres, tropics, 2019–2021 | 0.41 ± 0.14 / – | – / 0.30 ± 0.32 |
| Globe, January to July 2026, with / without the surplus | 1.66 ± 0.52 / 1.23 | 1.64 ± 0.43 / 1.09 |
| Globe, January to September 2026, with / without the surplus (measured 1.70) | 1.77 ± 0.50 / 1.34 | 1.74 / 1.20 |
| Tropics, January to September 2026, change of the surplus against 2019–2025 | −0.14 ± 0.32 | −0.18 |
| Contribution of winds to the surplus, 2019–2023 | −0.01 ± 0.08 | −0.03 ± 0.13 |
| Surplus of the tropics with the effect of winds removed, 2019–2023 | 0.33 ± 0.15 | 0.39 ± 0.18 |
| Model that resolves storms (X-SHiELD), 2019–2023 less 2014–2018 | 0.08 ± 0.16 | 0.05 ± 0.18 |
| Higher / low clouds of the tropics by CERES, 2019–2021 | 0.23 ± 0.12 / 0.09 ± 0.17 | 0.20 ± 0.13 / 0.06 ± 0.15 |
| Error of CERES on NOAA-20 since 2023, globe | −0.03 ± 0.11 | −0.10 ± 0.15 (used) |
| Globe, May 2000 to April 2002 | −0.43 ± 0.29 | −0.42 ± 0.40 |
| Net gain of energy that is not explained, 2019–2025 | 0.35 ± 0.45 | 0.46 |
| Light let in per unit of ln(droplet number), UKESM1-0-LL / MIROC6 / MRI-ESM2-0 (W m⁻² of the place) | −11.7 / −26.3 / −25.4 | −11.4 / −27.1 / −25.6 |
| Droplets lost beyond reported emissions since 2019, Aqua / Terra (%) | 0.8 ± 1.8 / 0.8 ± 1.9 | 0.9 (−1.0 to 2.7) / 1.0 (−1.0 to 3.0) |
| Terra less Aqua, droplet number, 2003–2020 (% per decade) | +2.9 ± 0.4 | +2.9 ± 0.2 (one standard error) |

The scripts and results are in `second_calculations.zip` of the archive ([doi:10.5281/zenodo.25638177](https://doi.org/10.5281/zenodo.25638177)):

| Folder | Questions |
|---|---|
| `1_budget_tropics_reanalyses` | relation between ocean and sunlight, budget of the globe and of the tropics, constant amount or stronger response, clouds by height, reanalyses, water vapour and haze |
| `2_newest_instrument_and_clouds` | error of CERES on NOAA-20 from five kinds of checks; low and higher clouds of the globe |
| `3_year_2026_winds_storms_droplets` | the calculation for 2026, winds, the model that resolves storms, droplets and sulphate from place to place |
| `4_droplets_in_models` | what a lost droplet lets in where the cause is known; ordinary years; warming at 700 hPa |
| `5_droplet_counts_and_surplus` | Terra, Aqua, Suomi NPP and NOAA-20 against each other; the surplus with the effect of the winds removed; is there a break in 2019 |
