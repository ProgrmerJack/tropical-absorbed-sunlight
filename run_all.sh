#!/usr/bin/env bash
# Runs every analysis in the order in which the scripts need each other's results. About half an hour with five processes, 8 GB of memory.
# Usage: bash run_all.sh               everything
#        bash run_all.sh analysis      the main argument and the four figures of the article
#        bash run_all.sh supporting    the rest and the figures of the Extended Data; uses the results of the main argument
#
# Some supporting scripts read data that are not in the archive, most of them because the providers ask for an account (data/README.md).
# They, or the stages that need the data, are left out when these are missing; what other scripts need of them is then read from the
# stored results.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
PYTHON=${PYTHON:-python}
what=${1:-both}

if [[ ! -f data/raw/rss_vapor/merged_vapor_1988-2025.nc ]]; then
    echo "data/raw/rss_vapor is missing. Run first:  python download/small_records.py rss_vapor zelinka_ecs"
    exit 1
fi

run() {
    echo "== $*"
    "$PYTHON" "$@"
}

run_with() { # folder under data/, script, stages of the script that can do without this folder
    local folder=$1 script=$2
    shift 2
    if [[ -d data/$folder ]]; then
        run "$script"
    elif (($#)); then
        echo "== data/$folder is missing, a part of the next script is left out"
        run "$script" "$@"
    else
        echo "== $script is left out: data/$folder is missing"
    fi
}

if [[ $what != supporting ]]; then
    run analysis/00_prepare.py
    run analysis/01_models_and_satellites.py
    run analysis/02_ocean_and_budget.py
    run analysis/03_tropics.py
    run analysis/04_instruments_and_reanalyses.py
    run analysis/05_year_2026.py
    run analysis/06_winds_and_storms.py
    run analysis/07_clouds.py
    run analysis/08_droplets_and_causes.py
    run analysis/09_figures.py
fi

if [[ $what != analysis ]]; then
    run supporting/relation/simpler_version.py
    run supporting/relation/second_set_of_teachers.py
    run supporting/relation/ninth_model.py
    run supporting/relation/net_gain_of_energy.py
    run supporting/relation/strength_of_the_globe.py
    run supporting/models_and_satellites/belts_and_free_running.py
    run supporting/models_and_satellites/older_generation.py
    run_with extract/c3s_toa supporting/models_to_2025/models_that_know_the_ocean.py test beyond direct cam6 more_runs
    run supporting/models_to_2025/model_tied_to_the_ocean.py
    run supporting/models_to_2025/cesm3.py
    run supporting/departures/by_year.py
    run supporting/relation/further_numbers.py
    run_with extract/c3s_toa supporting/emissions/share_of_changed_emissions.py older
    run supporting/tropics/against_ecmwf_runs.py
    run supporting/tropics/humidity_and_haze.py
    run supporting/clouds/clouds_of_the_globe.py
    run supporting/droplets/worldwide.py
    run supporting/droplets/ordinary_years.py
    run supporting/droplets/sulphur.py
    run supporting/droplets/volcanoes.py
    run supporting/droplets/terra_and_aqua.py
    run supporting/early_record/seawifs.py
    run supporting/early_record/dates_of_the_departures.py
    run supporting/early_record/models_given_the_ocean.py
    run supporting/early_record/deserts_and_plateau.py
    run supporting/early_record/crossing_time.py
    run_with raw/ccmi1_rsut supporting/early_record/real_winds.py
    run_with extract/meris_par supporting/instruments/cameras.py alone june witnesses
    run supporting/instruments/newest.py
    run_with extract/c3s_toa supporting/departures/second_departure.py
    run supporting/departures/models_in_place_of_the_planet.py
    run supporting/departures/ocean_of_the_own_world.py
    run supporting/departures/regional_pattern.py
    run supporting/departures/runs_drawn_to_the_atmosphere.py
    run_with extract/c3s_toa supporting/departures/what_each_group_did.py
    run_with extract/s2s_days supporting/departures/forecasts_of_six_centres.py
    run supporting/departures/warming_of_the_air.py
    run supporting/climate_sensitivity/outlook.py
    run_with raw/zelinka_ecs supporting/climate_sensitivity/response_to_warming.py
    run_with raw/zelinka_ecs supporting/climate_sensitivity/limit.py
    run analysis/10_extended_data_figures.py
fi
