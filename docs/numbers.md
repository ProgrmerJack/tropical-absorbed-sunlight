# Where every number of the paper is stored

`python docs/check_numbers.py` compares the printed numbers with the stored results and writes this file from
`docs/numbers.csv`. Result files are `results/<file>.json`; a `~` begins a pattern for several keys.


## Main (introduction)

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Rise of absorbed sunlight, 2001–2025, W m⁻² per decade | 0.88 ± 0.21 | `supporting/relation/further_numbers: trend_absorbed_2001_2025` |  | `supporting/relation/further_numbers.py` |

## Models follow the satellites until 2018

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| New models and their runs | 8 models, 28 runs | `models_and_satellites/agreement: runs > ~.*` | `len(a) ; sum(a)` | `analysis/01_models_and_satellites.py` |
| Centres of the new models | 6 | `models_and_satellites/agreement: without_centre > ~.* > correlation` | `len(a)` | `analysis/01_models_and_satellites.py` |
| Correlation of yearly values, 2003–2018, with and without trends | 0.96; 0.91 | `models_and_satellites/agreement: absorbed_sunlight > correlation`<br>`models_and_satellites/agreement: absorbed_sunlight > correlation_without_trends` |  | `analysis/01_models_and_satellites.py` |
| Trend of absorbed sunlight, satellites and models, W m⁻² per decade | 0.58; 0.56 | `models_and_satellites/agreement: absorbed_sunlight > trend_satellites > 0`<br>`models_and_satellites/agreement: absorbed_sunlight > trend_models` |  | `analysis/01_models_and_satellites.py` |
| Trend of the difference, satellites less models | 0.02 ± 0.11 | `models_and_satellites/agreement: absorbed_sunlight > trend_difference` |  | `analysis/01_models_and_satellites.py` |
| Single models: smallest and largest trend of the difference | −0.25 to 0.42 | `models_and_satellites/agreement: trend_difference_by_model > ~.*` | `min(a) ; max(a)` | `analysis/01_models_and_satellites.py` |
| Trend of the difference, outgoing heat | 0.03 ± 0.17 | `models_and_satellites/agreement: outgoing_heat_as_gain > trend_difference` |  | `analysis/01_models_and_satellites.py` |
| Trend of the difference, energy imbalance | 0.05 ± 0.20 | `models_and_satellites/agreement: energy_imbalance > trend_difference` |  | `analysis/01_models_and_satellites.py` |
| Trend of the difference for every start in 2003–2007 and end in 2013–2018, smallest and largest | −0.18 to 0.10 | `models_and_satellites/agreement: trend_difference_other_periods > ~200[3-7]-201[3-8]` | `min(a) ; max(a)` | `analysis/01_models_and_satellites.py` |
| Models of the previous generation | 44 | `supporting/models_and_satellites/older_generation: older models > models` |  | `supporting/models_and_satellites/older_generation.py` |
| Darkening that the models miss between 50° and 60° S, W m⁻² per decade | 0.86 ± 0.44 | `supporting/models_and_satellites/belts: -60 > all > difference` |  | `supporting/models_and_satellites/belts_and_free_running.py` |
| Rise of 2003–2018 that comes with the warming ocean alone, two estimates, W m⁻² per decade | 0.19; 0.32 | `clouds/by_field: relations > sunlight > trend_2003_2018 > ocean`<br>`supporting/emissions/three_estimates: pairs > ~.* > fixed_emissions` | `a ; mean(b)` | `analysis/07_clouds.py`<br>`supporting/emissions/share_of_changed_emissions.py` |
| Effect of changed emissions, four earlier models run in pairs, W m⁻² per decade | 0.33 ± 0.03 | `supporting/emissions/three_estimates: pairs_of_runs` |  | `supporting/emissions/share_of_changed_emissions.py` |

## The ocean’s contribution

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Correlation in left-out years of 1870–2014 | 0.92 | `ocean_and_budget/budget: left_out_years > correlation` |  | `analysis/02_ocean_and_budget.py` |
| The relation learned from the years to 1979 follows the satellites as well as the new models do | yes | `ocean_and_budget/budget: learned_until > 1979 > correlation_satellites`<br>`ocean_and_budget/budget: correlation_new_models_satellites` | `a >= b` | `analysis/02_ocean_and_budget.py` |
| Absorbed sunlight of 2022–2025, change from 2003–2018, W m⁻² | 1.32 | `ocean_and_budget/budget: windows > 2022-2025 > satellites` |  | `analysis/02_ocean_and_budget.py` |
| Contribution of the ocean and its ice | 0.46 | `ocean_and_budget/budget: windows > 2022-2025 > ocean` |  | `analysis/02_ocean_and_budget.py` |
| Contribution of changed emissions, by the assessed forcing and as a straight line | 0.34; 0.42 | `ocean_and_budget/budget: windows > 2022-2025 > emissions`<br>`supporting/relation/further_numbers: emissions_as_a_line > 2022-2025` |  | `analysis/02_ocean_and_budget.py`<br>`supporting/relation/further_numbers.py` |
| Share of the change explained by ocean and emissions, % | 60 to 66 | `ocean_and_budget/budget: windows > 2022-2025`<br>`supporting/relation/further_numbers: emissions_as_a_line > 2022-2025` | `100 * (a['ocean'] + a['emissions']) / a['satellites'] ; 100 * (a['ocean'] + b) / a['satellites']` | `analysis/02_ocean_and_budget.py`<br>`supporting/relation/further_numbers.py` |
| What is left in 2022–2025, and with the emissions as a straight line, W m⁻² | 0.53 ± 0.38; 0.45 | `ocean_and_budget/budget: windows > 2022-2025 > rest`<br>`ocean_and_budget/budget: windows > 2022-2025 > half_width`<br>`supporting/relation/further_numbers: rest > emissions as a line > 2022-2025` |  | `analysis/02_ocean_and_budget.py`<br>`supporting/relation/further_numbers.py` |
| In no year from 1870 to 2022 had the ocean darkened the planet as much as in 2023 | yes | `ocean_and_budget/budget: ocean_since_1870 > ~18\d\d\|19\d\d\|20[01]\d\|202[0-2]`<br>`ocean_and_budget/budget: ocean_since_1870 > 2023` | `max(a) < b` | `analysis/02_ocean_and_budget.py` |

## A surplus in the tropics since 2019

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Globe, not explained in 2019–2025, W m⁻² | 0.43 ± 0.33 | `ocean_and_budget/budget: windows > 2019-2025 > rest`<br>`ocean_and_budget/budget: windows > 2019-2025 > half_width` |  | `analysis/02_ocean_and_budget.py` |
| Globe, above zero in all seven years from 2019 to 2025 | yes | `ocean_and_budget/budget: windows > ~2019\|202[0-5] > rest` | `min(a) > 0` | `analysis/02_ocean_and_budget.py` |
| Tropics, not explained in 2019–2025, W m⁻² of the global mean | 0.33 ± 0.20 | `tropics/surplus: relation > tropics > windows > 2019-2025 > rest`<br>`tropics/surplus: relation > tropics > windows > 2019-2025 > half_width` |  | `analysis/03_tropics.py` |
| Windows of seven years in the models | 984 | `ocean_and_budget/budget: positions_of_the_planet` | `8 * a` | `analysis/02_ocean_and_budget.py` |
| Independent cases among them: eight models times separate spans of 23 years in 1870–2014 | 50 | `ocean_and_budget/budget: positions_of_the_planet` | `8 * (a + 22) / 23` | `analysis/02_ocean_and_budget.py` |
| No model shows a remainder as large, globe and tropics | yes | `ocean_and_budget/budget: teachers_in_place_of_planet > 2019-2025 > share_as_far > 0`<br>`tropics/surplus: relation > tropics > windows > 2019-2025 > share_of_teachers_as_far` | `a == 0 ; b == 0` | `analysis/02_ocean_and_budget.py`<br>`analysis/03_tropics.py` |
| Chance of as much for the globe, uncertainty of the emissions included, % | 0.7 | `ocean_and_budget/budget: teachers_in_place_of_planet > 2019-2025 > chance_with_emissions > 0` | `100 * a` | `analysis/02_ocean_and_budget.py` |
| Tropics, satellites less the ECMWF model, 2019–2023 | 0.32 ± 0.18 | `tropics/surplus: over_observed_ocean > ECMWF IFS > tropics > line > 2019-2023` |  | `analysis/03_tropics.py` |
| Tropics, satellites less E3SM version 3, 2019–2022 | 0.33 ± 0.25 | `tropics/surplus: over_observed_ocean > E3SM 3.0 > tropics > line > 2019-2022` |  | `analysis/03_tropics.py` |
| Tropics, satellites less the eight new models, 2019–2021 | 0.34 ± 0.17 | `tropics/surplus: over_observed_ocean > new models > tropics > line > 2019-2021` |  | `analysis/03_tropics.py` |
| Share of the emissions’ effect that falls in the tropics, % | 31 | `tropics/surplus: relation > tropics > share_of_emissions` | `100 * a` | `analysis/03_tropics.py` |
| Left in the tropics if all of the effect of the emissions fell there | 0.10 | `tropics/surplus: relation > tropics > windows > 2019-2025 > rest`<br>`tropics/surplus: relation > tropics > share_of_emissions`<br>`ocean_and_budget/budget: windows > 2019-2025 > emissions` | `a - (1 - b) * c` | `analysis/03_tropics.py`<br>`analysis/02_ocean_and_budget.py` |
| CERES on Terra alone, tropics, 2019–2021 | 0.31 ± 0.19 | `instruments_and_reanalyses/single_instruments: Terra, relation > line > 2019-2021` |  | `analysis/04_instruments_and_reanalyses.py` |
| CERES on Aqua alone, tropics, 2019–2021 | 0.28 ± 0.16 | `instruments_and_reanalyses/single_instruments: Aqua, relation > line > 2019-2021` |  | `analysis/04_instruments_and_reanalyses.py` |
| MISR, clouds over the sea 60° S–60° N scaled with CERES, 2019–2021 | 0.29 ± 0.16 | `supporting/clouds/misr_60S_60N: watts > globe > all > 2019-2021` |  | `supporting/clouds/clouds_of_the_globe.py` |
| Error of CERES on NOAA-20 from 2023 on, globe (the value of the second calculation is used) | 0.1 ± 0.15 | `second_calculations.zip, 2_newest_instrument_and_clouds/results.json` |  |  |
| Reanalyses, mean of five families, correlation of the years with the satellites, 2003–2023 and before 2019 | 0.87; 0.63 | `instruments_and_reanalyses/step_in_2019: tropics > correlation of the years, satellites and five families > 2003-2023`<br>`instruments_and_reanalyses/step_in_2019: tropics > correlation of the years, satellites and five families > 2003-2018` |  | `analysis/04_instruments_and_reanalyses.py` |
| Reanalyses, mean of five families less the ECMWF model, tropics, 2019–2023 | 0.40 ± 0.13 | `instruments_and_reanalyses/reanalyses: tropics > five families less ECMWF model > line > 2019-2023` |  | `analysis/04_instruments_and_reanalyses.py` |
| Smallest and largest of the five families | 0.29 and 0.49 | `instruments_and_reanalyses/reanalyses: tropics > families less ECMWF model > ~.* > line > 2019-2023 > 0` | `min(a) ; max(a)` | `analysis/04_instruments_and_reanalyses.py` |
| Reanalyses beyond 30° | −0.04 ± 0.27 | `instruments_and_reanalyses/reanalyses: beyond_30 > five families less ECMWF model > line > 2019-2023` |  | `analysis/04_instruments_and_reanalyses.py` |
| Single systems, smallest (JRA-3Q) and largest (JRA-55) | −0.04 to 0.72 | `instruments_and_reanalyses/reanalyses: tropics > systems less ECMWF model > ~.* > line > 2019-2023 > 0` | `min(a) ; max(a)` | `analysis/04_instruments_and_reanalyses.py` |
| Reanalyses, tropics, trends of 2003–2018 not removed | 0.10 ± 0.29 | `instruments_and_reanalyses/reanalyses: tropics > five families less ECMWF model > no_line > 2019-2023` |  | `analysis/04_instruments_and_reanalyses.py` |
| Beyond 30°, not explained in 2019–2022 | −0.05 ± 0.18 | `tropics/surplus: relation > beyond_30 > windows > 2019-2022 > rest`<br>`tropics/surplus: relation > beyond_30 > windows > 2019-2022 > half_width` |  | `analysis/03_tropics.py` |
| Beyond 30°, not explained in 2023–2025 | 0.29 ± 0.23 | `tropics/surplus: relation > beyond_30 > windows > 2023-2025 > rest`<br>`tropics/surplus: relation > beyond_30 > windows > 2023-2025 > half_width` |  | `analysis/03_tropics.py` |

## No sign of a stronger response in the tropics

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Slope of the tropics’ sunlight on the ocean’s contribution, 2003–2018 | 1.07 ± 0.26 | `tropics/surplus_or_stronger_response: tropics > before > slope` |  | `analysis/03_tropics.py` |
| Ocean’s contribution in the tropics, mean of 2019–2025, W m⁻² | 0.02 | `tropics/surplus: relation > tropics > windows > 2019-2025 > ocean` |  | `analysis/03_tropics.py` |
| It is negative in the mean of 2019–2022 | yes | `tropics/surplus: relation > tropics > windows > 2019-2022 > ocean` | `a < 0` | `analysis/03_tropics.py` |
| Left in 2019–2026: a constant, and a multiple of the ocean’s contribution | 0.31 ± 0.10; 0.05 ± 0.40 | `year_2026/constant_or_stronger_response: tropics > fits > 2019-2026 > constant`<br>`year_2026/constant_or_stronger_response: tropics > fits > 2019-2026 > slope` |  | `analysis/05_year_2026.py` |
| Remainder of the tropics on global temperature, 2003–2018, W m⁻² per °C | 0.2 ± 0.3 | `year_2026/response_to_temperature: tropics, HadCRUT5 > slope_before_2019` |  | `analysis/05_year_2026.py` |
| The same for the warming since, W m⁻² | 0.06 | `year_2026/response_to_temperature: tropics, HadCRUT5 > slope_before_2019 > 0`<br>`year_2026/response_to_temperature: tropics, HadCRUT5 > warming_to_2019_2025` | `a * b` | `analysis/05_year_2026.py` |
| Correlation of the remainder with global temperature, 2003–2026 | 0.67 | `year_2026/response_to_temperature: tropics, HadCRUT5 > correlation` |  | `analysis/05_year_2026.py` |
| Squared error of left-out years: constant amount and response to temperature, (W m⁻²)² | 0.012; 0.022 | `year_2026/response_to_temperature: tropics, HadCRUT5 > error_of_left_out_years > step in 2019`<br>`year_2026/response_to_temperature: tropics, HadCRUT5 > error_of_left_out_years > response to temperature` |  | `analysis/05_year_2026.py` |
| Squared error of left-out years: constant surplus, stronger response to the ocean, one slope | 0.013; 0.042; 0.037 | `year_2026/constant_or_stronger_response: tropics > error_of_left_out_years > constant surplus since 2019`<br>`year_2026/constant_or_stronger_response: tropics > error_of_left_out_years > stronger response since 2019`<br>`year_2026/constant_or_stronger_response: tropics > error_of_left_out_years > one slope for all years` |  | `analysis/05_year_2026.py` |
| The same for the globe | 0.026; 0.034; 0.039 | `year_2026/constant_or_stronger_response: globe > error_of_left_out_years > constant surplus since 2019`<br>`year_2026/constant_or_stronger_response: globe > error_of_left_out_years > stronger response since 2019`<br>`year_2026/constant_or_stronger_response: globe > error_of_left_out_years > one slope for all years` |  | `analysis/05_year_2026.py` |
| Beyond 30° a response to temperature describes the years better than a step | yes | `year_2026/response_to_temperature: beyond_30, HadCRUT5 > error_of_left_out_years > response to temperature`<br>`year_2026/response_to_temperature: beyond_30, HadCRUT5 > error_of_left_out_years > step in 2019` | `a < b` | `analysis/05_year_2026.py` |
| Central Pacific (Niño 3.4), January and October 2026, °C | −0.6; 3.3 | `year_2026/prediction: nino34 > months > 2026-01`<br>`year_2026/prediction: nino34 > months > 2026-10` |  | `analysis/05_year_2026.py` |
| October 2026 is warmer than any month of the record before | yes | `year_2026/prediction: nino34 > highest_month_of_earlier_years > ~.*`<br>`year_2026/prediction: nino34 > months > 2026-10` | `max(a) < b` | `analysis/05_year_2026.py` |
| Tropics, January to September 2026, calculated with and without the surplus | 1.01 ± 0.38; 0.67 | `year_2026/prediction: tropics > January to September 2026 > predicted`<br>`year_2026/prediction: tropics > January to September 2026 > half_width`<br>`year_2026/prediction: tropics > January to September 2026 > predicted_without_surplus` |  | `analysis/05_year_2026.py` |
| Tropics, January to September 2026, measured | 0.87 | `year_2026/measured: tropics > January to September 2026 > measured` |  | `analysis/05_year_2026.py` |
| Globe, January to September 2026, calculated with and without the surplus | 1.77 ± 0.50; 1.34 | `year_2026/prediction: globe > January to September 2026 > predicted`<br>`year_2026/prediction: globe > January to September 2026 > half_width`<br>`year_2026/prediction: globe > January to September 2026 > predicted_without_surplus` |  | `analysis/05_year_2026.py` |
| Globe, January to September 2026, measured | 1.70 | `year_2026/measured: globe > January to September 2026 > measured` |  | `analysis/05_year_2026.py` |
| Tropics, January to July 2026, calculated with the surplus, and measured | 0.92; 0.92 | `year_2026/prediction: tropics > January to July 2026 > predicted`<br>`year_2026/measured: tropics > January to July 2026 > measured` |  | `analysis/05_year_2026.py` |
| Tropics, August and September 2026, calculated with and without the surplus, and measured | 1.32; 0.99; 0.69 | `year_2026/prediction: tropics > August and September 2026 > predicted`<br>`year_2026/prediction: tropics > August and September 2026 > predicted_without_surplus`<br>`year_2026/measured: tropics > August and September 2026 > measured` |  | `analysis/05_year_2026.py` |
| Surplus of the tropics, mean of 2024–2026 and of 2019–2023 | 0.22; 0.37 | `tropics/surplus: relation > tropics > windows > ~2024\|2025 > rest`<br>`year_2026/measured: tropics > January to September 2026 > rest`<br>`tropics/surplus: relation > tropics > windows > ~2019\|202[0-3] > rest` | `(sum(a) + b) / 3 ; mean(c)` | `analysis/03_tropics.py`<br>`analysis/05_year_2026.py` |
| October 2026, tropics, calculated with and without the surplus | 1.63 ± 0.70; 1.29 | `year_2026/prediction: tropics > October 2026 > predicted`<br>`year_2026/prediction: tropics > October 2026 > half_width`<br>`year_2026/prediction: tropics > October 2026 > predicted_without_surplus` |  | `analysis/05_year_2026.py` |

## Neither winds nor unresolved storms

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Yearly weather of the tropics’ sunlight that the pressure pattern tells in left-out runs, share of the variance | 0.69 | `winds_and_storms/skill_in_runs: tropics > share_of_variance` |  | `analysis/06_winds_and_storms.py` |
| Months of 2003–2018 on the real planet: correlation and slope | 0.69; 0.98 | `winds_and_storms/planet: tropics > mean > correlation_months`<br>`winds_and_storms/planet: tropics > mean > slope_months` |  | `analysis/06_winds_and_storms.py` |
| Contribution of the winds to the surplus of 2019–2023 | −0.01 ± 0.08 | `droplets_and_causes/causes: candidates > 0 > value`<br>`droplets_and_causes/causes: candidates > 0 > half_width` |  | `analysis/08_droplets_and_causes.py` |
| Surplus with the effect of the winds removed, 2019–2023, and its size in standard errors | 0.33 ± 0.15; 3.9 | `droplets_and_causes/causes: surplus`<br>`droplets_and_causes/causes: surplus_in_standard_errors` | `a[0] ; a[1] ; b` | `analysis/08_droplets_and_causes.py` |
| The same by a second calculation | 0.39 ± 0.18 | `second_calculations.zip, 5_droplet_counts_and_surplus/results.md` |  |  |
| No model run treated in the same way reaches a third of this (largest 0.09) | 0.09 | `second_calculations.zip, 5_droplet_counts_and_surplus/results.md` |  |  |
| Planet, 2019–2023 less 2014–2018, relative to the ECMWF model, winds removed | 0.32 | `winds_and_storms/storms: tropics > planet > winds_out` |  | `analysis/06_winds_and_storms.py` |
| X-SHiELD, the same | 0.08 ± 0.16 | `winds_and_storms/storms: tropics > X-SHiELD > winds_out`<br>`droplets_and_causes/causes: candidates > 1 > half_width` |  | `analysis/06_winds_and_storms.py`<br>`analysis/08_droplets_and_causes.py` |
| Tropical storms moved into the night, 2019–2023 | −0.005 ± 0.021 | `winds_and_storms/storms_by_hour: hours > no_line > 2019-2023` |  | `analysis/06_winds_and_storms.py` |
| The same with the amount of ice cloud left free | 0.18 ± 0.19 | `winds_and_storms/storms_by_hour: hours_and_amount > no_line > 2019-2023` |  | `analysis/06_winds_and_storms.py` |

## In the clouds

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Tropics without clouds, satellites less the ECMWF model, 2019–2023 | −0.02 ± 0.06 | `clouds/tropics_against_ecmwf: tropics > sunlight without clouds > line > 2019-2023` |  | `analysis/07_clouds.py` |
| Effect of the clouds of the tropics, the same | 0.34 ± 0.17 | `clouds/tropics_against_ecmwf: tropics > effect of clouds > line > 2019-2023` |  | `analysis/07_clouds.py` |
| Clouds of the tropics above 3 km, 2019–2021, by CERES and by MISR | 0.23 ± 0.12; 0.19 ± 0.15 | `clouds/by_height: ceres > middle_and_high > line > 2019-2021`<br>`clouds/by_height: misr > above 3 km > line` |  | `analysis/07_clouds.py` |
| Low clouds of the tropics by CERES, 2019–2021 | 0.1 ± 0.17 | `clouds/by_height: ceres > low > line > 2019-2021` |  | `analysis/07_clouds.py` |
| Outgoing heat of the tropics beyond that of the ECMWF model, 2019–2023 | 0.23 ± 0.18 | `supporting/tropics/heat_and_net_gain: tropics > heat > line > 2019-2023` | `-a[0] ; a[1]` | `supporting/tropics/against_ecmwf_runs.py` |

## No single cause is strong enough

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Droplets missing beyond the new models and the line of 2003–2018, Aqua and Terra, % | 0.8 ± 1.8; 0.8 ± 1.9 | `droplets_and_causes/since_2019: satellites_less_models > Aqua less mean of three models, tropical seas > above_line > per_cent`<br>`droplets_and_causes/since_2019: satellites_less_models > Terra less mean of three models, tropical seas > above_line > per_cent` | `-a[0] ; a[1] ; -b[0] ; b[1]` | `analysis/08_droplets_and_causes.py` |
| Candidate cause: Winds | −0.01 ± 0.08 | `droplets_and_causes/causes: candidates > 0 > value`<br>`droplets_and_causes/causes: candidates > 0 > half_width` |  | `analysis/08_droplets_and_causes.py` |
| Candidate cause: Storms that models do not resolve | 0.08 ± 0.16 | `droplets_and_causes/causes: candidates > 1 > value`<br>`droplets_and_causes/causes: candidates > 1 > half_width` |  | `analysis/08_droplets_and_causes.py` |
| Candidate cause: Storms shifted into the night | 0.00 ± 0.02 | `droplets_and_causes/causes: candidates > 2 > value`<br>`droplets_and_causes/causes: candidates > 2 > half_width` |  | `analysis/08_droplets_and_causes.py` |
| Candidate cause: Volcanoes gone quiet | 0.04 ± 0.05 | `droplets_and_causes/causes: candidates > 3 > value`<br>`droplets_and_causes/causes: candidates > 3 > half_width` |  | `analysis/08_droplets_and_causes.py` |
| Candidate cause: Drier air | 0.07 ± 0.09 | `droplets_and_causes/causes: candidates > 4 > value`<br>`droplets_and_causes/causes: candidates > 4 > half_width` |  | `analysis/08_droplets_and_causes.py` |
| Candidate cause: Stability of the air | −0.07 ± 0.04 | `droplets_and_causes/causes: candidates > 5 > value`<br>`droplets_and_causes/causes: candidates > 5 > half_width` |  | `analysis/08_droplets_and_causes.py` |
| Candidate cause: Newest instrument | 0.01 ± 0.02 | `droplets_and_causes/causes: candidates > 6 > value`<br>`droplets_and_causes/causes: candidates > 6 > half_width` |  | `analysis/08_droplets_and_causes.py` |
| Candidate cause: Air cleaner than reported, by Aqua | 0.05 ± 0.13 | `droplets_and_causes/causes: candidates > 7 > value`<br>`droplets_and_causes/causes: candidates > 7 > half_width` |  | `analysis/08_droplets_and_causes.py` |
| Candidate cause: Air cleaner than reported, by Terra | 0.06 ± 0.13 | `droplets_and_causes/causes: candidates > 8 > value`<br>`droplets_and_causes/causes: candidates > 8 > half_width` |  | `analysis/08_droplets_and_causes.py` |
| Air cleaner than reported, measured from the mean of 2003–2018, by Aqua and by Terra | 0.18 ± 0.15; 0.01 ± 0.11 | `droplets_and_causes/since_2019: satellites_less_models > Aqua less mean of three models, tropical seas > above_mean > sunlight_of_the_globe`<br>`droplets_and_causes/since_2019: satellites_less_models > Terra less mean of three models, tropical seas > above_mean > sunlight_of_the_globe` |  | `analysis/08_droplets_and_causes.py` |
| Water vapour over the tropical seas, microwave record less the ECMWF model, 2019–2023, % | −0.5 ± 0.4 | `droplets_and_causes/water_vapour: difference_per_cent > line > 2019-2023` |  | `analysis/08_droplets_and_causes.py` |
| All candidates together | 0.17 ± 0.25 | `droplets_and_causes/causes: all_together` |  | `analysis/08_droplets_and_causes.py` |

## Two gaps, not a trend

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| The planet reflected more than the new models until the middle of 2002, W m⁻² | 0.73 ± 0.18 | `supporting/early_record/dates_of_the_departures: CERES minus models, globe, 2000-2018 > size`<br>`supporting/early_record/dates_of_the_departures: CERES minus models, globe, 2000-2018 > half_width` | `-a ; b` | `supporting/early_record/dates_of_the_departures.py` |
| Share of this gap that is made by early CERES, two estimates and the upper end of the range, % (a fifth to a third; at most about half) | 23 to 33; 53 | `supporting/early_record/deserts_and_plateau: share of the early gap > deserts, all sky > share_of_the_gap`<br>`supporting/early_record/deserts_and_plateau: share of the early gap > deserts, without clouds > share_of_the_gap`<br>`supporting/early_record/deserts_and_plateau: share of the early gap > deserts, without clouds > highest_share` | `100 * a ; 100 * b ; 100 * c` | `supporting/early_record/deserts_and_plateau.py` |
| Trend of reflected sunlight 2001–2021: share that the eight models give, % | 55 (32 to 78) | `supporting/departures/runs_drawn_to_the_atmosphere: 2001-2021, eight models > share_of_the_models` | `100 * a[0] ; 100 * a[1] ; 100 * a[2]` | `supporting/departures/runs_drawn_to_the_atmosphere.py` |
| Lowest climate sensitivity not excluded: published test repeated, °C | 3.0 | `supporting/climate_sensitivity/limit: cases > as published > limit_of_sensitivity_K` |  | `supporting/climate_sensitivity/limit.py` |
| The same with the months of the two gaps left out, °C | 2.2 | `supporting/climate_sensitivity/limit: cases > months of both left out > limit_of_sensitivity_K` |  | `supporting/climate_sensitivity/limit.py` |
| Trend of absorbed sunlight 2001–2023 in the full record and with the months left out, W m⁻² per decade | 0.82 ± 0.20; 0.84 ± 0.40 | `supporting/climate_sensitivity/limit: cases > as published > sunlight > trend`<br>`supporting/climate_sensitivity/limit: cases > as published > sunlight > half_width`<br>`supporting/climate_sensitivity/limit: cases > months of both left out > sunlight > trend`<br>`supporting/climate_sensitivity/limit: cases > months of both left out > sunlight > half_width` |  | `supporting/climate_sensitivity/limit.py` |
| The same with the values of the models in the two gaps, °C | 1.4 to 2.0 | `supporting/climate_sensitivity/limit: cases > values of models in both departures > limit_of_sensitivity_K`<br>`supporting/climate_sensitivity/limit: cases > values of models in both departures, least favourable > with_the_published_width > limit_of_sensitivity_K` |  | `supporting/climate_sensitivity/limit.py` |

## Discussion

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Present energy imbalance (2019–2025), W m⁻² | 1.3 | `supporting/relation/further_numbers: imbalance > 2019-2025` |  | `supporting/relation/further_numbers.py` |
| The surplus is a quarter of it, % | 25 | `tropics/surplus: relation > tropics > windows > 2019-2025 > rest`<br>`supporting/relation/further_numbers: imbalance > 2019-2025` | `100 * a / b` | `analysis/03_tropics.py`<br>`supporting/relation/further_numbers.py` |
| Growth of the forcing by carbon dioxide from 2016 to 2025, W m⁻² | 0.31 | `supporting/relation/further_numbers: forcing_by_carbon_dioxide_2016_to_2025` |  | `supporting/relation/further_numbers.py` |
| Warming of the coming decades if all of the surplus were kept (1.8 °C for 3.93 W m⁻²), °C | 0.15 | `tropics/surplus: relation > tropics > windows > 2019-2025 > rest` | `a * 1.8 / 3.93` | `analysis/03_tropics.py` |
| Net gain that is left in the tropics, 2019–2023 | 0.09 ± 0.20 | `supporting/tropics/heat_and_net_gain: tropics > net gain > line > 2019-2023` |  | `supporting/tropics/against_ecmwf_runs.py` |
| More than half of the surplus returns as heat | yes | `supporting/tropics/heat_and_net_gain: tropics > heat > line > 2019-2023`<br>`supporting/tropics/heat_and_net_gain: tropics > sunlight > line > 2019-2023` | `-a[0] / b[0] > 0.5` | `supporting/tropics/against_ecmwf_runs.py` |
| Pace of the darkening after 2025 as a share of that of 2003–2025, six models, % | 72 (60 to 83) | `supporting/climate_sensitivity/outlook: medium > summary > ratio` | `100 * a[0] ; 100 * a[1] ; 100 * a[2]` | `supporting/climate_sensitivity/outlook.py` |

## Methods: Models given the observed ocean

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| ECMWF model against satellites and new models, 2003–2018, correlation without trends | 0.84; 0.88 | `supporting/models_to_2025/ecmwf_and_e3sm: ECMWF IFS > test_2003_2018 > corrected` |  | `supporting/models_to_2025/models_that_know_the_ocean.py` |
| E3SM version 3, the same | 0.71; 0.87 | `supporting/models_to_2025/ecmwf_and_e3sm: E3SM 3.0 > test_2003_2018 > corrected` |  | `supporting/models_to_2025/models_that_know_the_ocean.py` |

## Methods: Relation between ocean and absorbed sunlight

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Error of a yearly mean in left-out blocks, W m⁻² | 0.09 | `ocean_and_budget/budget: left_out_years > error` |  | `analysis/02_ocean_and_budget.py` |
| Slope of the models on the relation in left-out years | 0.99 ± 0.06 | `supporting/relation/further_numbers: teachers_on_the_relation_left_out_years` |  | `supporting/relation/further_numbers.py` |

## Methods: Contribution of the emissions

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Assessed forcing by volcanoes, not counted, 2019–2021 and 2022–2025, W m⁻² | −0.11; −0.06 | `ocean_and_budget/budget: windows > 2019-2021 > volcanoes_assessed_not_counted`<br>`ocean_and_budget/budget: windows > 2022-2025 > volcanoes_assessed_not_counted` |  | `analysis/02_ocean_and_budget.py` |

## Methods: Errors from models in the place of the planet

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Positions of the planet between 1870 and 2014 | 123 | `ocean_and_budget/budget: positions_of_the_planet` |  | `analysis/02_ocean_and_budget.py` |
| Largest departure of a model over seven and over four years, W m⁻² | 0.39; 0.48 | `ocean_and_budget/budget: teachers_in_place_of_planet > 2019-2025 > largest`<br>`ocean_and_budget/budget: teachers_in_place_of_planet > 2022-2025 > largest` |  | `analysis/02_ocean_and_budget.py` |

## Methods: Tropics

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Correlation in left-out years, tropics and beyond 30° | 0.90; 0.95 | `tropics/surplus: relation > tropics > correlation_left_out_years`<br>`tropics/surplus: relation > beyond_30 > correlation_left_out_years` |  | `analysis/03_tropics.py` |
| Tropics without removing the line: ECMWF model, E3SM, new models | 0.44 ± 0.12; 0.34 ± 0.18; 0.36 ± 0.13 | `tropics/surplus: over_observed_ocean > ECMWF IFS > tropics > no_line > 2019-2023`<br>`tropics/surplus: over_observed_ocean > E3SM 3.0 > tropics > no_line > 2019-2022`<br>`tropics/surplus: over_observed_ocean > new models > tropics > no_line > 2019-2021` |  | `analysis/03_tropics.py` |

## Methods: Calculation for 2026

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Contribution of the emissions, January to July 2026, tropics and beyond | 0.16; 0.36 | `year_2026/prediction: tropics > January to July 2026 > emissions`<br>`year_2026/prediction: beyond_30 > January to July 2026 > emissions` |  | `analysis/05_year_2026.py` |
| Surplus used: mean of 2019–2025, tropics and beyond | 0.33; 0.09 | `year_2026/prediction: tropics > January to July 2026 > surplus`<br>`year_2026/prediction: beyond_30 > January to July 2026 > surplus` |  | `analysis/05_year_2026.py` |
| The ocean’s contribution in the tropics, August to October 2026 | 0.91 | `year_2026/prediction: tropics > August to October 2026 > ocean` |  | `analysis/05_year_2026.py` |
| Largest contribution of the ocean in a single month before 2026 | 0.56 | `year_2026/measured: largest_part_of_the_ocean_before_2026_tropics` |  | `analysis/05_year_2026.py` |

## Methods: Winds

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Correlation in left-out runs, months and twelve-month means | 0.78; 0.83 | `winds_and_storms/skill_in_runs: tropics > correlation_months`<br>`winds_and_storms/skill_in_runs: tropics > correlation_twelve_months` |  | `analysis/06_winds_and_storms.py` |
| Winds in the surplus of 2019–2023 by JRA-3Q, MERRA-2 and ERA5 | 0.01; −0.06; 0.03 | `winds_and_storms/planet: tropics > JRA-3Q > line > 2019-2023 > winds`<br>`winds_and_storms/planet: tropics > MERRA-2 > line > 2019-2023 > winds`<br>`winds_and_storms/planet: tropics > ERA5 > line > 2019-2023 > winds` |  | `analysis/06_winds_and_storms.py` |
| Surplus without the effect of the winds, range by the scatter of the months | 0.33 ± 0.13 | `winds_and_storms/planet: tropics > mean > line > 2019-2023 > without_winds` |  | `analysis/06_winds_and_storms.py` |

## Methods: Droplets

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Droplets missing beyond the line and the models, Aqua and Terra, % | 0.8 ± 1.8; 0.8 ± 1.9 | `droplets_and_causes/since_2019: satellites_less_models > Aqua less mean of three models, tropical seas > above_line > per_cent`<br>`droplets_and_causes/since_2019: satellites_less_models > Terra less mean of three models, tropical seas > above_line > per_cent` | `-a[0] ; a[1] ; -b[0] ; b[1]` | `analysis/08_droplets_and_causes.py` |
| Absorbed sunlight per unit of the logarithm of the droplet number: UKESM1-0-LL, MIROC6, MRI-ESM2-0, W m⁻² of the place | −11.7; −26.3; −25.4 | `droplets_and_causes/lost_droplets_in_models: known_cause > UKESM1-0-LL`<br>`droplets_and_causes/lost_droplets_in_models: known_cause > MIROC6`<br>`droplets_and_causes/lost_droplets_in_models: known_cause > MRI-ESM2-0` |  | `analysis/08_droplets_and_causes.py` |
| Per cent of droplets lost: smallest and largest gain of sunlight over the tropical seas, W m⁻² | 0.12 to 0.26 | `droplets_and_causes/lost_droplets_in_models: known_cause > ~.*` | `-max(a) / 100 ; -min(a) / 100` | `analysis/08_droplets_and_causes.py` |

## Methods: Candidate causes

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Water vapour, sunlight that went with it in 2003–2018, W m⁻² per % | −0.15 ± 0.16 | `droplets_and_causes/water_vapour: sunlight_per_per_cent > slope`<br>`droplets_and_causes/water_vapour: sunlight_per_per_cent > half_width` |  | `analysis/08_droplets_and_causes.py` |
| Warming at 700 hPa, ERA5, JRA-3Q, MERRA-2, °C | 0.32; 0.25; 0.31 | `droplets_and_causes/stability: reanalyses > ERA5`<br>`droplets_and_causes/stability: reanalyses > JRA-3Q`<br>`droplets_and_causes/stability: reanalyses > MERRA-2` |  | `analysis/08_droplets_and_causes.py` |
| The same in twelve runs of five models, smallest and largest, °C | 0.17 to 0.21 | `droplets_and_causes/stability: models > ~.*` | `min(a) ; max(a)` | `analysis/08_droplets_and_causes.py` |

## Methods: The newest instrument

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Lamp and sun on board, W m⁻² | −0.02 ± 0.20 | `supporting/instruments/newest: witnesses > 1 lamp and sun on board > error`<br>`supporting/instruments/newest: witnesses > 1 lamp and sun on board > half_width` |  | `supporting/instruments/newest.py` |
| Cloud-free sky, W m⁻² | −0.08 ± 0.20 | `supporting/instruments/newest: witnesses > 2 cloud-free sky > error`<br>`supporting/instruments/newest: witnesses > 2 cloud-free sky > half_width` |  | `supporting/instruments/newest.py` |
| Aqua in matched footprints, W m⁻² | 0.16 ± 0.30 | `supporting/instruments/newest: witnesses > 3 Aqua, matched footprints > error`<br>`supporting/instruments/newest: witnesses > 3 Aqua, matched footprints > half_width` |  | `supporting/instruments/newest.py` |
| CERES on Suomi NPP, W m⁻² | −0.08 ± 0.25 | `supporting/instruments/newest: witnesses > 4 CERES on Suomi NPP > error`<br>`supporting/instruments/newest: witnesses > 4 CERES on Suomi NPP > half_width` |  | `supporting/instruments/newest.py` |
| Camera beside it, W m⁻² | −0.28 ± 0.66 | `supporting/instruments/newest: witnesses > 5 camera beside it, product and raw data > error`<br>`supporting/instruments/newest: witnesses > 5 camera beside it, product and raw data > half_width` |  | `supporting/instruments/newest.py` |
| Weighted sum of the five | −0.03 ± 0.11 | `supporting/instruments/newest: sum`<br>`supporting/instruments/newest: half_width` |  | `supporting/instruments/newest.py` |
| The value of the second calculation, which is used | −0.10 ± 0.15 | `second_calculations.zip, 2_newest_instrument_and_clouds/results.json` |  |  |

## Methods: Climate sensitivity and the full record

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Limit by the published test with its own data, °C | 2.97 | `supporting/climate_sensitivity/limit: cases > as published > limit_of_sensitivity_K` |  | `supporting/climate_sensitivity/limit.py` |

## Extended Data figures

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Extended Data Fig. 1: Models given the observed ocean (plotted numbers: results/figure_data/ed_fig1*.csv) |  | `models_and_satellites/agreement`<br>`supporting/models_to_2025/model_tied_to_the_ocean`<br>`supporting/emissions/older_models` |  | `analysis/01_models_and_satellites.py`<br>`supporting/models_to_2025/model_tied_to_the_ocean.py`<br>`supporting/emissions/share_of_changed_emissions.py` |
| Extended Data Fig. 2: Warming ocean and changed emissions; aerosol by latitude (plotted numbers: results/figure_data/ed_fig2*.csv) |  | `clouds/by_field`<br>`supporting/emissions/three_estimates`<br>`supporting/emissions/seasonal_forecasts`<br>`supporting/emissions/cleaner_air_by_latitude` |  | `analysis/07_clouds.py`<br>`supporting/emissions/share_of_changed_emissions.py`<br>`supporting/models_and_satellites/belts_and_free_running.py` |
| Extended Data Fig. 3: Eight methods for the globe; years (plotted numbers: results/figure_data/ed_fig3*.csv) |  | `ocean_and_budget/budget`<br>`supporting/relation/further_numbers`<br>`supporting/relation/second_set_of_teachers`<br>`supporting/models_to_2025/beyond_the_ocean`<br>`supporting/clouds/misr_60S_60N` |  | `analysis/02_ocean_and_budget.py`<br>`supporting/relation/further_numbers.py`<br>`supporting/relation/second_set_of_teachers.py`<br>`supporting/models_to_2025/models_that_know_the_ocean.py`<br>`supporting/clouds/clouds_of_the_globe.py` |
| Extended Data Fig. 4: Winds; model that resolves storms (plotted numbers: results/figure_data/ed_fig4*.csv) |  | `winds_and_storms/planet`<br>`winds_and_storms/storms` |  | `analysis/06_winds_and_storms.py` |
| Extended Data Fig. 5: Sunlight with and without clouds; clouds by height; droplets (plotted numbers: results/figure_data/ed_fig5*.csv) |  | `clouds/tropics_against_ecmwf`<br>`clouds/by_height`<br>`droplets_and_causes/counts_by_year` |  | `analysis/07_clouds.py`<br>`analysis/08_droplets_and_causes.py` |
| Extended Data Fig. 6: Droplets from place to place; a lost droplet; Terra and Aqua (plotted numbers: results/figure_data/ed_fig6*.csv) |  | `supporting/droplets/ordinary_years`<br>`droplets_and_causes/lost_droplets_in_models`<br>`supporting/droplets/man_made_sulphur`<br>`supporting/droplets/sulphur_and_plumes`<br>`supporting/droplets/satellites_against_each_other` |  | `supporting/droplets/ordinary_years.py`<br>`analysis/08_droplets_and_causes.py`<br>`supporting/droplets/sulphur.py`<br>`supporting/droplets/terra_and_aqua.py` |
| Extended Data Fig. 7: The two gaps (plotted numbers: results/figure_data/ed_fig7*.csv) |  | `supporting/early_record/dates_of_the_departures`<br>`supporting/early_record/seawifs_pass_time`<br>`supporting/departures/models_in_place_of_the_planet`<br>`supporting/early_record/real_winds`<br>`supporting/departures/change_of_each_group` |  | `supporting/early_record/dates_of_the_departures.py`<br>`supporting/early_record/seawifs.py`<br>`supporting/departures/models_in_place_of_the_planet.py`<br>`supporting/early_record/real_winds.py`<br>`supporting/departures/what_each_group_did.py` |
| Extended Data Fig. 8: Response to warming; limit on climate sensitivity (plotted numbers: results/figure_data/ed_fig8*.csv) |  | `supporting/climate_sensitivity/response_to_warming`<br>`supporting/climate_sensitivity/limit` |  | `supporting/climate_sensitivity/response_to_warming.py`<br>`supporting/climate_sensitivity/limit.py` |
| Extended Data Fig. 9: Net gain of energy (plotted numbers: results/figure_data/ed_fig9*.csv) |  | `supporting/relation/net_gain_of_energy`<br>`supporting/relation/ninth_model` |  | `supporting/relation/net_gain_of_energy.py`<br>`supporting/relation/ninth_model.py` |
| Extended Data Fig. 10: Outlook (plotted numbers: results/figure_data/ed_fig10*.csv) |  | `supporting/climate_sensitivity/outlook` |  | `supporting/climate_sensitivity/outlook.py` |

## Supplementary Note 1: Models and runs

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| More runs of one model |  | `supporting/models_to_2025/more_runs_of_mri_esm3` |  | `supporting/models_to_2025/models_that_know_the_ocean.py` |
| CESM3; CAM6 |  | `supporting/models_to_2025/cesm3`<br>`supporting/models_to_2025/cam6` |  | `supporting/models_to_2025/cesm3.py`<br>`supporting/models_to_2025/models_that_know_the_ocean.py` |
| Previous generation |  | `supporting/models_and_satellites/older_generation`<br>`supporting/early_record/models_given_the_ocean` |  | `supporting/models_and_satellites/older_generation.py`<br>`supporting/early_record/models_given_the_ocean.py` |
| Free-running models |  | `supporting/models_and_satellites/free_running` |  | `supporting/models_and_satellites/belts_and_free_running.py` |
| A model tied to the observed ocean |  | `supporting/models_to_2025/model_tied_to_the_ocean` |  | `supporting/models_to_2025/model_tied_to_the_ocean.py` |

## Supplementary Note 2: Further tests of the agreement in 2003–2018

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Weather of a single run, single centres, older models with a shortfall |  | `models_and_satellites/agreement`<br>`supporting/models_and_satellites/belts`<br>`supporting/models_to_2025/cesm3`<br>`supporting/emissions/older_models` |  | `analysis/01_models_and_satellites.py`<br>`supporting/models_and_satellites/belts_and_free_running.py`<br>`supporting/models_to_2025/cesm3.py`<br>`supporting/emissions/share_of_changed_emissions.py` |
| Temperature at 700 hPa in 2019 and 2020 |  | `supporting/departures/warming_of_the_air` |  | `supporting/departures/warming_of_the_air.py` |

## Supplementary Note 3: Models given the ocean of their own world

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| All numbers |  | `supporting/departures/ocean_of_the_own_world` |  | `supporting/departures/ocean_of_the_own_world.py` |

## Supplementary Note 4: Share of changed emissions

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| A third or a half from the ocean; pairs of runs |  | `clouds/by_field`<br>`supporting/emissions/three_estimates` |  | `analysis/07_clouds.py`<br>`supporting/emissions/share_of_changed_emissions.py` |
| Forecasts |  | `supporting/emissions/seasonal_forecasts`<br>`supporting/emissions/three_estimates` |  | `supporting/emissions/share_of_changed_emissions.py` |

## Supplementary Note 5: Tests of the relation between ocean and sunlight

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Satellites; strength |  | `ocean_and_budget/budget`<br>`supporting/relation/further_numbers` |  | `analysis/02_ocean_and_budget.py`<br>`supporting/relation/further_numbers.py` |
| A ninth model |  | `supporting/relation/ninth_model` |  | `supporting/relation/ninth_model.py` |

## Supplementary Note 6: Variants of the budget

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Where the ocean acts; chance; emissions |  | `ocean_and_budget/budget`<br>`supporting/relation/further_numbers` |  | `analysis/02_ocean_and_budget.py`<br>`supporting/relation/further_numbers.py` |
| A simpler version |  | `supporting/relation/simpler_version` |  | `supporting/relation/simpler_version.py` |

## Supplementary Note 7: A second set of teaching models

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| All numbers |  | `supporting/relation/second_set_of_teachers` |  | `supporting/relation/second_set_of_teachers.py` |

## Supplementary Note 8: Models run over the observed ocean beyond 2021

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Which models are read; what they leave; models learned by machine |  | `supporting/models_to_2025/test_2003_2018`<br>`supporting/models_to_2025/ecmwf_and_e3sm`<br>`supporting/models_to_2025/beyond_the_ocean`<br>`supporting/models_to_2025/seasonal_forecasts`<br>`supporting/models_to_2025/cam6`<br>`supporting/relation/further_numbers` |  | `supporting/models_to_2025/models_that_know_the_ocean.py`<br>`supporting/relation/further_numbers.py` |

## Supplementary Note 9: Variants for the tropics

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Years; where the emissions act; without the line |  | `tropics/surplus`<br>`supporting/relation/second_set_of_teachers` |  | `analysis/03_tropics.py`<br>`supporting/relation/second_set_of_teachers.py` |
| Beyond 30° in 2019–2021: new models and relation, W m⁻² | 0.18 ± 0.16; −0.04 | `tropics/surplus: over_observed_ocean > new models > beyond_30 > line > 2019-2021`<br>`tropics/surplus: relation > beyond_30 > windows > ~2019\|2020\|2021 > rest` | `a[0] ; a[1] ; mean(b)` | `analysis/03_tropics.py` |
| Maps |  | `supporting/tropics/maps_of_two_periods` |  | `supporting/tropics/against_ecmwf_runs.py` |

## Supplementary Note 10: Constant surplus, stronger response, and the date

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| To the end of 2025 |  | `tropics/surplus_or_stronger_response` |  | `analysis/03_tropics.py` |
| With 2026; global temperature |  | `year_2026/constant_or_stronger_response`<br>`year_2026/response_to_temperature`<br>`year_2026/measured` |  | `analysis/05_year_2026.py` |
| Date |  | `supporting/tropics/step_or_rise` |  | `supporting/tropics/against_ecmwf_runs.py` |

## Supplementary Note 11: Variants of the prediction for 2026

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| All numbers of the first calculation |  | `year_2026/prediction`<br>`year_2026/measured`<br>`year_2026/variants` |  | `analysis/05_year_2026.py` |

## Supplementary Note 12: Winds

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| In the model; on the planet; globe |  | `winds_and_storms/skill_in_runs`<br>`winds_and_storms/planet` |  | `analysis/06_winds_and_storms.py` |
| A model with observed winds |  | `instruments_and_reanalyses/reanalyses` |  | `analysis/04_instruments_and_reanalyses.py` |

## Supplementary Note 13: Storms

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| A model that resolves storms; storms by the hour |  | `winds_and_storms/storms`<br>`winds_and_storms/storms_by_hour` |  | `analysis/06_winds_and_storms.py` |

## Supplementary Note 14: Reanalyses

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Surplus; limits |  | `instruments_and_reanalyses/reanalyses`<br>`instruments_and_reanalyses/step_in_2019` |  | `analysis/04_instruments_and_reanalyses.py` |
| ERA5 from 2020 on |  | `supporting/tropics/humidity_of_the_records`<br>`instruments_and_reanalyses/step_in_2019` |  | `supporting/tropics/humidity_and_haze.py`<br>`analysis/04_instruments_and_reanalyses.py` |

## Supplementary Note 15: Water vapour and haze of the tropics since 2019

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Water vapour; haze |  | `droplets_and_causes/water_vapour`<br>`supporting/tropics/water_vapour_and_new_models`<br>`supporting/tropics/haze` |  | `analysis/08_droplets_and_causes.py`<br>`supporting/tropics/humidity_and_haze.py` |

## Supplementary Note 16: Cloud-free sky, clouds and outgoing heat

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Tropics; globe |  | `clouds/tropics_against_ecmwf`<br>`clouds/against_ecmwf` |  | `analysis/07_clouds.py` |
| Cloud-free sky and clouds; early gap; outgoing heat |  | `clouds/by_field` |  | `analysis/07_clouds.py` |
| Heat against the ECMWF model |  | `supporting/tropics/heat_and_net_gain` |  | `supporting/tropics/against_ecmwf_runs.py` |

## Supplementary Note 17: Clouds of the tropics by height

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| CERES, MISR, second yardstick, globe, AIRS |  | `clouds/by_height`<br>`supporting/clouds/ceres_layers_globe`<br>`supporting/clouds/misr_60S_60N`<br>`supporting/clouds/airs` |  | `analysis/07_clouds.py`<br>`supporting/clouds/clouds_of_the_globe.py` |

## Supplementary Note 18: Droplets over all oceans

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Satellites; reported emissions; worth; cloud cover |  | `droplets_and_causes/counts_by_year`<br>`droplets_and_causes/since_2019`<br>`supporting/droplets/worldwide`<br>`supporting/clouds/cover` |  | `analysis/08_droplets_and_causes.py`<br>`supporting/droplets/worldwide.py`<br>`supporting/clouds/clouds_of_the_globe.py` |
| Droplets over the tropical seas since 2019 against the line of 2003–2018, Aqua and Terra, % | −2.2 ± 1.6; −1.5 ± 1.9 | `droplets_and_causes/since_2019: each_by_itself > tropical seas > Aqua > per_cent`<br>`droplets_and_causes/since_2019: each_by_itself > tropical seas > Terra > per_cent` |  | `analysis/08_droplets_and_causes.py` |
| The same, mean of three new models, % | −1.4 ± 1.1 | `droplets_and_causes/since_2019: each_by_itself > tropical seas > mean of three models > per_cent` |  | `analysis/08_droplets_and_causes.py` |

## Supplementary Note 19: Droplets and sunlight from place to place

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Since 2019; in ordinary years; by weather alone |  | `supporting/droplets/ordinary_years`<br>`winds_and_storms/map` |  | `supporting/droplets/ordinary_years.py`<br>`analysis/06_winds_and_storms.py` |

## Supplementary Note 20: What a lost droplet lets in

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| All numbers |  | `droplets_and_causes/lost_droplets_in_models` |  | `analysis/08_droplets_and_causes.py` |

## Supplementary Note 21: Droplets beyond reported emissions

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Line or mean; other satellites and seas |  | `droplets_and_causes/since_2019`<br>`droplets_and_causes/counts_by_year` |  | `analysis/08_droplets_and_causes.py` |

## Supplementary Note 22: Terra and Aqua drift apart

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| All numbers |  | `supporting/droplets/satellites_against_each_other`<br>`supporting/droplets/evenness_of_the_drift` |  | `supporting/droplets/terra_and_aqua.py` |

## Supplementary Note 23: Sulphur from industry and volcanoes

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Industrial sulphur; two plumes that ended |  | `supporting/droplets/man_made_sulphur`<br>`supporting/droplets/sulphur_and_plumes` |  | `supporting/droplets/sulphur.py` |
| All volcanoes; downwind against upwind |  | `droplets_and_causes/volcanoes`<br>`supporting/droplets/volcanoes`<br>`supporting/droplets/volcanoes_downwind` |  | `analysis/08_droplets_and_causes.py`<br>`supporting/droplets/volcanoes.py` |

## Supplementary Note 24: The newest instrument

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Five checks and their sum |  | `supporting/instruments/newest`<br>`supporting/instruments/newest_raw_radiances` |  | `supporting/instruments/newest.py` |

## Supplementary Note 25: CERES and VIIRS in 2023

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| May and June 2023; water vapour and further witnesses |  | `supporting/instruments/june_2023`<br>`supporting/instruments/water_vapour_and_further_witnesses` |  | `supporting/instruments/cameras.py` |

## Supplementary Note 26: Ocean-colour instruments

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| MODIS against MERIS |  | `supporting/instruments/drift_of_cameras` |  | `supporting/instruments/cameras.py` |

## Supplementary Note 27: Dates and sizes

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Dates; pattern |  | `supporting/early_record/dates_of_the_departures`<br>`supporting/departures/regional_pattern` |  | `supporting/early_record/dates_of_the_departures.py`<br>`supporting/departures/regional_pattern.py` |

## Supplementary Note 28: Models in the place of the planet

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| All numbers |  | `supporting/departures/models_in_place_of_the_planet`<br>`supporting/departures/runs_against_sister_runs` |  | `supporting/departures/models_in_place_of_the_planet.py` |

## Supplementary Note 29: The years before mid-2002

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Models |  | `supporting/early_record/models_given_the_ocean` |  | `supporting/early_record/models_given_the_ocean.py` |
| How much of the early gap is made by early CERES |  | `supporting/early_record/seawifs_pass_time`<br>`supporting/early_record/deserts_and_plateau `<br>`supporting/early_record/crossing_time` |  | `supporting/early_record/seawifs.py`<br>`?`<br>`supporting/early_record/crossing_time.py` |
| Error of early CERES by SeaWiFS, deserts with few clouds (all sky; without clouds) and the plateau, % | 0.16 ± 0.18; 0.53 ± 0.44; 0.61 ± 0.29; −0.32 ± 0.53 | `supporting/early_record/deserts_and_plateau: share of the early gap > SeaWiFS`<br>`supporting/early_record/deserts_and_plateau: deserts, clouds below 15 % > CERES Terra > change`<br>`supporting/early_record/deserts_and_plateau: deserts, clouds below 15 % > CERES Terra > half_width`<br>`supporting/early_record/deserts_and_plateau: deserts, clouds below 15 % > CERES Terra, cloud-free > change`<br>`supporting/early_record/deserts_and_plateau: deserts, clouds below 15 % > CERES Terra, cloud-free > half_width`<br>`supporting/early_record/deserts_and_plateau: Antarctic plateau, December and January > EBAF > change`<br>`supporting/early_record/deserts_and_plateau: Antarctic plateau, December and January > EBAF > half_width` |  | `supporting/early_record/deserts_and_plateau.py` |
| Together, with the deserts’ all-sky and cloud-free flux, % | 0.17 ± 0.16; 0.24 ± 0.15 | `supporting/early_record/deserts_and_plateau: share of the early gap > deserts, all sky > error_per_cent`<br>`supporting/early_record/deserts_and_plateau: share of the early gap > deserts, without clouds > error_per_cent` |  | `supporting/early_record/deserts_and_plateau.py` |
| How much the real winds added |  | `supporting/early_record/real_winds` |  | `supporting/early_record/real_winds.py` |

## Supplementary Note 30: The dark years 2019 and 2020

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Size; coupled models |  | `supporting/departures/second_departure`<br>`supporting/departures/by_year` |  | `supporting/departures/second_departure.py`<br>`supporting/departures/by_year.py` |
| Runs drawn to the observed atmosphere |  | `supporting/departures/runs_drawn_to_the_atmosphere`<br>`supporting/departures/belts_of_drawn_runs` |  | `supporting/departures/runs_drawn_to_the_atmosphere.py` |
| Forecasts of six centres; what each group did by itself |  | `supporting/departures/forecasts_of_six_centres`<br>`supporting/departures/change_of_each_group` |  | `supporting/departures/forecasts_of_six_centres.py`<br>`supporting/departures/what_each_group_did.py` |

## Supplementary Note 31: Net gain of energy

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Budget, error, variants, heat of the ocean; against the ECMWF model |  | `supporting/relation/net_gain_of_energy`<br>`supporting/tropics/heat_and_net_gain` |  | `supporting/relation/net_gain_of_energy.py`<br>`supporting/tropics/against_ecmwf_runs.py` |

## Supplementary Note 32: Response to warming and the limit on climate sensitivity

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| Response to warming |  | `supporting/climate_sensitivity/response_to_warming`<br>`supporting/climate_sensitivity/response_of_the_planet` |  | `supporting/climate_sensitivity/response_to_warming.py` |
| Limit on climate sensitivity |  | `supporting/climate_sensitivity/limit` |  | `supporting/climate_sensitivity/limit.py` |
| Limit with the months left out and an interval as narrow as in the full record, °C | 3.1 | `supporting/climate_sensitivity/limit: cases > months of both left out > with_the_published_width > limit_of_sensitivity_K` |  | `supporting/climate_sensitivity/limit.py` |

## Supplementary Note 33: Outlook to 2050

| Statement | Printed | Result file: key | Calculation | Script |
|---|---|---|---|---|
| All numbers |  | `supporting/climate_sensitivity/outlook` |  | `supporting/climate_sensitivity/outlook.py` |
