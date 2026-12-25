# The tropics absorb more sunlight than warming and known emissions explain

Code and results of the paper by Abduxoliq Ashuraliyev (Independent Researcher, Open Data Initiative, Tashkent).

Earth absorbs ever more sunlight. Eight climate models that are given the observed ocean surface and the reported emissions
follow the satellites from 2003 to 2018. In 2019–2025 the tropics absorbed 0.33 ± 0.20 W m⁻² of the global mean more than ocean
and emissions explain. The surplus lies in the clouds. It shows no sign of growing with ocean or global temperature, and no
single cause that could be tested is strong enough.

## Look up a number

[`docs/numbers.md`](docs/numbers.md) leads from the printed numbers of the article, and from every Supplementary Note, to their
result files, keys and scripts. `python docs/check_numbers.py` compares the printed numbers with the stored results; it needs no
data and no packages.

The numbers behind every panel of every figure are in [`results/figure_data`](results/figure_data).

## Where to start reading

| Script | Section of the article | Figures |
|---|---|---|
| [`analysis/01_models_and_satellites.py`](analysis/01_models_and_satellites.py) | Models follow the satellites until 2018 | 1a, ED 1 |
| [`analysis/02_ocean_and_budget.py`](analysis/02_ocean_and_budget.py) | The ocean's contribution | 1a, 2a, ED 3 |
| [`analysis/03_tropics.py`](analysis/03_tropics.py) | A surplus in the tropics since 2019 | 1b, 1c, 2c |
| [`analysis/04_instruments_and_reanalyses.py`](analysis/04_instruments_and_reanalyses.py) | the same: single satellites, reanalyses | 2b, 2c |
| [`analysis/05_year_2026.py`](analysis/05_year_2026.py) | No sign of a stronger response in the tropics | 3 |
| [`analysis/06_winds_and_storms.py`](analysis/06_winds_and_storms.py) | Neither winds nor unresolved storms | 4a, ED 4 |
| [`analysis/07_clouds.py`](analysis/07_clouds.py) | In the clouds | ED 5 |
| [`analysis/08_droplets_and_causes.py`](analysis/08_droplets_and_causes.py) | No single cause is strong enough | 4b, 4c, ED 5c, ED 6 |

The heart of the method is short: [`sunlight/relation.py`](sunlight/relation.py) learns how absorbed sunlight depends on the
pattern of the sea surface temperature and on the area of the sea ice, from climate models in which nothing else changes.

Three words in the code: the *teachers* are the eight climate models from which this relation is learned; the *rest* is what the
ocean and the changed emissions do not explain; a model *in the place of the planet* is treated as if it were the satellite
record, which shows how large a rest arises by chance.

```
sunlight/        shared functions: satellites, models, ocean, relation, winds, droplets, statistics, plots
analysis/        the main argument, one script per section, in the order of the article; 00 prepares, 09 and 10 draw the figures
supporting/      everything else that the Extended Data and the Supplementary Information report, by topic
results/         stored results of all scripts, the plotted numbers of all figures, and small series used as input
figures/         the figures of the article
docs/            numbers.md (statement -> result -> script), second_calculations.md
download/        one script per source that fetches and reduces the input; restore_archive.py gets the reduced data
data/            input data (README.md: every source, its address and licence); not part of this repository
```

## Run it again

Python 3.12 or newer, about 35 GB of disk space, 8 GB of memory; about half an hour with five processes.

```
pip install -r requirements.txt
python download/restore_archive.py                               # reduced input data from Zenodo, 28 GB
python download/small_records.py rss_vapor zelinka_ecs           # two open sources that are not ours to pass on
python check.py                                                  # runs everything in a folder of its own and compares all numbers
```

`bash run_all.sh` runs everything in place and overwrites the stored results. A single section can be run by itself, e.g.
`python analysis/03_tropics.py`; the header of every script names what it reads and writes. Random numbers have fixed seeds.

136 of the 144 result files follow from the archive and these two sources. The other eight also need seasonal forecasts,
chemistry–climate models or data of the camera MERIS, for which the providers ask for an account; they are left out when these
data are missing. `data/README.md` tells how to get them.

## Data

The reduced data are archived at Zenodo, [doi:10.5281/zenodo.25638177](https://doi.org/10.5281/zenodo.25638177); what derives
from the reanalysis JRA-3Q is in a record of its own, [doi:10.5281/zenodo.25629236](https://doi.org/10.5281/zenodo.25629236).
[`data/README.md`](data/README.md) lists every source, its address and licence, and the few sources that may not be passed on.

## The calculations for 2026

The sunlight of 2026 was calculated from the ocean, the emissions and an unchanged surplus before the satellite data were read
for this purpose (Methods, "Calculation for 2026", says what was known at the time). The stored calculations, with their times,
are in the archive (`calculations_for_2026.json`) and in [`results/year_2026`](results/year_2026). Those for October 2026 can be tested as soon as the satellite data are released.

## Second calculations

The key numbers were calculated a second time with separate code. [`docs/second_calculations.md`](docs/second_calculations.md)
compares the results; the scripts are in the archive (`second_calculations.zip`).

## Licence and citation

Code: MIT ([LICENSE](LICENSE)). Data: see [`data/README.md`](data/README.md). Please cite the paper and the archive
([CITATION.cff](CITATION.cff)). Questions: jack00040008@outlook.com
