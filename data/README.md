# Input data

The scripts read reduced data: monthly means, selected fields, boxes or belts. They are archived at Zenodo and are unpacked into this folder by

```
python download/restore_archive.py            # everything, 28 GB
python download/restore_archive.py --list     # names and sizes of the single sources
python download/restore_archive.py NAME ...   # single sources
```

- Main record: <https://doi.org/10.5281/zenodo.25638177> (CC BY 4.0).
- What derives from the reanalysis JRA-3Q: <https://doi.org/10.5281/zenodo.25629236> (CC BY-NC-SA 4.0).

`raw/` holds files as their providers publish them, `extract/` what the scripts in `download/` have reduced. Most folders contain a `MANIFEST.json` or `CATALOGUE.json` with the address and the
checksum of every original file. Please cite the original products as well.

## Satellites

| Folder | Content | Source | Licence |
|---|---|---|---|
| `raw/ceres_ebaf_ed4.2.1` | CERES EBAF Edition 4.2.1, March 2000 to July 2026 | NASA Atmospheric Science Data Center, [doi:10.5067/TERRA-AQUA-NOAA20/CERES/EBAF_L3B004.2.1](https://doi.org/10.5067/TERRA-AQUA-NOAA20/CERES/EBAF_L3B004.2.1) | NASA, open without restriction (CC0) |
| `raw/ceres_ebaf_toa_ed4.2.1` | CERES EBAF-TOA Edition 4.2.1, March 2000 to September 2026 | NASA Atmospheric Science Data Center, [doi:10.5067/TERRA-AQUA-NOAA20/CERES/EBAF-TOA_L3B004.2.1](https://doi.org/10.5067/TERRA-AQUA-NOAA20/CERES/EBAF-TOA_L3B004.2.1) | NASA, open without restriction (CC0) |
| `extract/fbct42_ta_4a` | CERES flux by cloud type, Terra and Aqua, Edition 4A: selected fields | NASA Atmospheric Science Data Center, [doi:10.5067/Terra-Aqua/CERES/FLUXBYCLDTYP-MONTH_L3.004A](https://doi.org/10.5067/Terra-Aqua/CERES/FLUXBYCLDTYP-MONTH_L3.004A) | NASA, open without restriction (CC0) |
| `extract/fbct42_n20_1b` | CERES flux by cloud type, NOAA-20, Edition 1B: selected fields | NASA Atmospheric Science Data Center, [doi:10.5067/NOAA20/CERES/FLUXBYCLDTYP-MONTH_L3.001B](https://doi.org/10.5067/NOAA20/CERES/FLUXBYCLDTYP-MONTH_L3.001B) | NASA, open without restriction (CC0) |
| `extract/ssf1deg_terra` | CERES SSF1deg-Month, Terra alone, Edition 4A: reflected and incoming sunlight | NASA Atmospheric Science Data Center, [doi:10.5067/TERRA/CERES/SSF1DEGMONTH_L3.004A](https://doi.org/10.5067/TERRA/CERES/SSF1DEGMONTH_L3.004A) | NASA, open without restriction (CC0) |
| `extract/ssf1deg_aqua` | CERES SSF1deg-Month, Aqua alone, Edition 4A | NASA Atmospheric Science Data Center, [doi:10.5067/AQUA/CERES/SSF1DEGMONTH_L3.004A](https://doi.org/10.5067/AQUA/CERES/SSF1DEGMONTH_L3.004A) | NASA, open without restriction (CC0) |
| `extract/ssf1deg_aqua_sw` | the same, sunlight, later years | NASA Atmospheric Science Data Center, [doi:10.5067/AQUA/CERES/SSF1DEGMONTH_L3.004A](https://doi.org/10.5067/AQUA/CERES/SSF1DEGMONTH_L3.004A) | NASA, open without restriction (CC0) |
| `extract/ssf1deg_n20_sw` | CERES SSF1deg-Month, NOAA-20, Edition 1C: sunlight | NASA Atmospheric Science Data Center, [doi:10.5067/NOAA20/CERES/SSF1DEGMONTH_L3.001C](https://doi.org/10.5067/NOAA20/CERES/SSF1DEGMONTH_L3.001C) | NASA, open without restriction (CC0) |
| `extract/ssf_terra` | CERES footprints of Terra on the 15th of each month (SSF Edition 4A): sunlight, clouds and the radiances of MODIS | NASA Atmospheric Science Data Center, [doi:10.5067/TERRA/CERES/SSF_Terra-FM1_L2.004A](https://doi.org/10.5067/TERRA/CERES/SSF_Terra-FM1_L2.004A) | NASA, open without restriction (CC0) |
| `extract/ssf_aqua` | the same, Aqua | NASA Atmospheric Science Data Center, [doi:10.5067/AQUA/CERES/SSF-FM3_L2.004A](https://doi.org/10.5067/AQUA/CERES/SSF-FM3_L2.004A) | NASA, open without restriction (CC0) |
| `extract/ssf_n20` | the same, NOAA-20 (Edition 1C), with the radiances of VIIRS | NASA Atmospheric Science Data Center, [doi:10.5067/NOAA20/CERES/SSF-FM6_L2.001C](https://doi.org/10.5067/NOAA20/CERES/SSF-FM6_L2.001C) | NASA, open without restriction (CC0) |
| `extract/syn1deg_mhour_lw` | CERES SYN1deg-MHour Edition 4B: monthly means for every hour of the day, selected fields | NASA Atmospheric Science Data Center, [doi:10.5067/TERRA-AQUA-NOAA20/CERES/SYN1deg-MHour_L3.004B](https://doi.org/10.5067/TERRA-AQUA-NOAA20/CERES/SYN1deg-MHour_L3.004B) | NASA, open without restriction (CC0) |
| `extract/misr_cod_g` | MISR histograms of cloud-top height and optical depth (MIL3MCOD) | NASA Atmospheric Science Data Center, [doi:10.5067/TERRA/MISR/MIL3MCOD.001](https://doi.org/10.5067/TERRA/MISR/MIL3MCOD.001) | NASA, open without restriction (CC0) |
| `extract/misr_mal` | MISR albedo (MIL3MAL version 6) | NASA Atmospheric Science Data Center, [doi:10.5067/Terra/MISR/MIL3MAL_L3.006](https://doi.org/10.5067/Terra/MISR/MIL3MAL_L3.006) | NASA, open without restriction (CC0) |
| `extract/misr_mal_spec` | the same in four bands and broadband | NASA Atmospheric Science Data Center, [doi:10.5067/Terra/MISR/MIL3MAL_L3.006](https://doi.org/10.5067/Terra/MISR/MIL3MAL_L3.006) | NASA, open without restriction (CC0) |
| `extract/myd08_m3` | MODIS on Aqua, MYD08_M3 collection 6.1: selected fields | NASA LAADS DAAC, [doi:10.5067/MODIS/MYD08_M3.061](https://doi.org/10.5067/MODIS/MYD08_M3.061) | NASA, open without restriction (CC0) |
| `extract/mod08_m3` | MODIS on Terra, MOD08_M3 collection 6.1: selected fields | NASA LAADS DAAC, [doi:10.5067/MODIS/MOD08_M3.061](https://doi.org/10.5067/MODIS/MOD08_M3.061) | NASA, open without restriction (CC0) |
| `extract/cldprop_snpp` | VIIRS on Suomi NPP, continuity cloud product | NASA LAADS DAAC, [doi:10.5067/VIIRS/CLDPROP_M3_VIIRS_SNPP.011](https://doi.org/10.5067/VIIRS/CLDPROP_M3_VIIRS_SNPP.011) | NASA, open without restriction (CC0) |
| `extract/cldprop_n20` | VIIRS on NOAA-20, continuity cloud product | NASA LAADS DAAC, [doi:10.5067/VIIRS/CLDPROP_M3_VIIRS_NOAA20.011](https://doi.org/10.5067/VIIRS/CLDPROP_M3_VIIRS_NOAA20.011) | NASA, open without restriction (CC0) |
| `extract/airs_clouds` | AIRS version 7, monthly: cloud cover by height | NASA GES DISC, [doi:10.5067/UBENJB9D3T2H](https://doi.org/10.5067/UBENJB9D3T2H) | NASA, open without restriction (CC0) |
| `extract/seawifs_par` | SeaWiFS, daylight at the sea surface (PAR), monthly, averaged to 1° | NASA Ocean Biology DAAC, <https://oceancolor.gsfc.nasa.gov> | NASA, open without restriction (CC0) |
| `extract/aqua_par` | MODIS on Aqua, the same | NASA Ocean Biology DAAC, <https://oceancolor.gsfc.nasa.gov> | NASA, open without restriction (CC0) |
| `extract/terra_par` | MODIS on Terra, the same | NASA Ocean Biology DAAC, <https://oceancolor.gsfc.nasa.gov> | NASA, open without restriction (CC0) |
| `extract/npp_par` | VIIRS on Suomi NPP, the same | NASA Ocean Biology DAAC, <https://oceancolor.gsfc.nasa.gov> | NASA, open without restriction (CC0) |
| `extract/n20_par` | VIIRS on NOAA-20, the same | NASA Ocean Biology DAAC, <https://oceancolor.gsfc.nasa.gov> | NASA, open without restriction (CC0) |
| `extract/epic_par` | EPIC on DSCOVR, daylight at the sea surface, version 2 | NASA Atmospheric Science Data Center, [doi:10.5067/EPIC/DSCOVR/PAR_L3.02](https://doi.org/10.5067/EPIC/DSCOVR/PAR_L3.02) | NASA, open without restriction (CC0) |
| `extract/omps_npp_par` | OMPS on Suomi NPP, reflectivity at 331 nm | NASA GES DISC, [doi:10.5067/7Y7KSA1QNQP8](https://doi.org/10.5067/7Y7KSA1QNQP8) | NASA, open without restriction (CC0) |
| `extract/omps_n20_par` | OMPS on NOAA-20, reflectivity at 331 nm | NASA GES DISC, [doi:10.5067/RR4EW2HSBAH4](https://doi.org/10.5067/RR4EW2HSBAH4) | NASA, open without restriction (CC0) |
| `raw/so2_catalogue` | catalogue of large sources of sulphur dioxide, MSAQSO2L4 version 2 | NASA GES DISC, [doi:10.5067/MEASURES/SO2/DATA406](https://doi.org/10.5067/MEASURES/SO2/DATA406) | NASA, open without restriction (CC0) |
| `raw/deutloff2026` | ice cloud of the tropics by local hour, from the infrared channels of weather satellites | J. Deutloff, [doi:10.5281/zenodo.22920629](https://doi.org/10.5281/zenodo.22920629) | CC BY 4.0 |

## Reanalyses

| Folder | Content | Source | Licence |
|---|---|---|---|
| `raw/era5_toa_sw_gdex` | ERA5, sunlight at the top of the atmosphere, monthly | ECMWF / Copernicus, via NSF NCAR, [doi:10.24381/cds.f17050d7](https://doi.org/10.24381/cds.f17050d7) | Copernicus licence, free with attribution |
| `extract/era5_recent.nc` | ERA5, sunlight from January 2022, sampled hours | ECMWF / Copernicus, via Google Cloud (gcp-public-data-arco-era5) | Copernicus licence, free with attribution |
| `raw/era5_state_gdex` | ERA5, pressure at sea level and temperature at 700 hPa, monthly | ECMWF / Copernicus, via NSF NCAR, [doi:10.24381/cds.f17050d7](https://doi.org/10.24381/cds.f17050d7) | Copernicus licence, free with attribution |
| `raw/era5_monthly` | ERA5, monthly fields at the surface, 2020–2025 | ECMWF / Copernicus, [doi:10.24381/cds.f17050d7](https://doi.org/10.24381/cds.f17050d7) | Copernicus licence, free with attribution |
| `raw/era5_invariant` | ERA5, land–sea mask | ECMWF / Copernicus, [doi:10.24381/cds.adbb2d47](https://doi.org/10.24381/cds.adbb2d47) | Copernicus licence, free with attribution |
| `raw/era5_gdex_plt` | ERA5, temperature at 100 hPa, 2010 | ECMWF / Copernicus, via NSF NCAR, [doi:10.24381/cds.6860a573](https://doi.org/10.24381/cds.6860a573) | Copernicus licence, free with attribution |
| `raw/era5_gdex_q` | ERA5, temperature at nine further pressure levels, 2010 | the same | Copernicus licence, free with attribution |
| `raw/era5_kernels_huang2023` | radiative kernels made from ERA5 | H. Huang and Y. Huang, [doi:10.5194/essd-15-3001-2023](https://doi.org/10.5194/essd-15-3001-2023) | CC BY 4.0 |
| `extract/m2_rad` | MERRA-2, sunlight at the top of the atmosphere (M2TMNXRAD) | NASA GES DISC, [doi:10.5067/OU3HJDS973O0](https://doi.org/10.5067/OU3HJDS973O0) | NASA, open without restriction (CC0) |
| `extract/m2tmnxslv` | MERRA-2, pressure and winds near the surface (M2TMNXSLV) | NASA GES DISC, [doi:10.5067/AP1B0BA5PD2K](https://doi.org/10.5067/AP1B0BA5PD2K) | NASA, open without restriction (CC0) |
| `extract/m2tmnxaer` | MERRA-2, aerosol (M2TMNXAER) | NASA GES DISC, [doi:10.5067/FH9A0MLJPC7N](https://doi.org/10.5067/FH9A0MLJPC7N) | NASA, open without restriction (CC0) |
| `extract/m2_tlev` | MERRA-2, temperature at pressure levels (M2IMNPASM) | NASA GES DISC, [doi:10.5067/2E096JV59PK7](https://doi.org/10.5067/2E096JV59PK7) | NASA, open without restriction (CC0) |
| `extract/merra2_gmi.nc` | MERRA-2 GMI, sunlight, zonal means | NASA Goddard Space Flight Center, <https://acd-ext.gsfc.nasa.gov/Projects/GEOSCCM/MERRA2GMI/> | NASA, open without restriction (CC0) |
| `raw/jra55_uswrf` | JRA-55, reflected sunlight, monthly | Japan Meteorological Agency, via NSF NCAR, [doi:10.5065/D60G3H5B](https://doi.org/10.5065/D60G3H5B) | CC BY 4.0 |
| `raw/ncep_r2` | NCEP–DOE Reanalysis 2, reflected sunlight | NOAA Physical Sciences Laboratory, <https://psl.noaa.gov> | US government, public domain |
| `extract/ufs_replay` | replay of the forecast model GEFS version 13, sunlight and heat at the top of the atmosphere, zonal means | NOAA, s3://noaa-ufs-gefsv13replay-pds | US government, public domain |
| `extract/jra3q_mon` | JRA-3Q, pressure, temperature and humidity near the surface and at 700 hPa, monthly | Japan Meteorological Agency, via NSF NCAR, [doi:10.5065/AVTZ-1H78](https://doi.org/10.5065/AVTZ-1H78) | CC BY-NC-SA 4.0 |
| `extract/jra3q_rad` | JRA-3Q, sunlight at the top of the atmosphere | the same | CC BY-NC-SA 4.0 |
| `extract/jra3q_tlev` | JRA-3Q, temperature at pressure levels | the same | CC BY-NC-SA 4.0 |
| `extract/real_weather_boxes.nc` | reflected sunlight of CERES, models and reanalyses on boxes of 5° | reduced here from the sources of this list | CC BY-NC-SA 4.0 |
| `extract/air_humidity` | `records.nc`: relative humidity of the lower air in five records; `prw/`: water vapour of the new models | reduced here from JRA-3Q, ERA5, MERRA-2, AIRS, CLIMCAPS; models as `cmip7_toa` | CC BY-NC-SA 4.0 (`records.nc`), CC BY 4.0 (`prw/`) |

## Climate models

| Folder | Content | Source | Licence |
|---|---|---|---|
| `extract/cmip7_toa` | new models over the observed ocean (CMIP7, CERESMIP) and MRI-ESM2-0 tied to it: monthly zonal and global means at the top of the atmosphere | Earth System Grid Federation; files, versions and checksums in `CATALOGUE.json` | CC BY 4.0 |
| `extract/amip_maps_1deg` | the same models: maps of reflected sunlight and pressure at sea level | Earth System Grid Federation | CC BY 4.0 |
| `extract/amip_rsut_1deg` | the same models: reflected sunlight, 1° | Earth System Grid Federation | CC BY 4.0 |
| `extract/amip_ta_zonal` | the same models: temperature of the air, zonal means | Earth System Grid Federation | CC BY 4.0 |
| `extract/cmip7_sfc` | the same models: sunlight at the surface, zonal means | Earth System Grid Federation | CC BY 4.0 |
| `extract/amip_piforcing` | teaching models: eight models of CMIP6 over the ocean of 1870–2014 with pre-industrial emissions (`amip-piForcing`), monthly boxes of 5° and global means | Earth System Grid Federation | CC BY 4.0 |
| `extract/amip_longer` | ECMWF IFS, ten runs 1980–2023; E3SM 3.0, three runs; X-SHiELD, 3 km | ECMWF, [doi:10.21957/v75b-4c45](https://doi.org/10.21957/v75b-4c45), via DKRZ; Earth System Grid Federation; <https://huggingface.co/buckets/allenai/ai2cm-xshield> | CC BY 4.0 |
| `extract/droplet_models` | droplet number and size, sunlight, cover and cloud water of CMIP6 and CMIP7 runs (`piClim-control`, `piClim-aer`, `amip`), boxes of 5° over the sea | Earth System Grid Federation and Pangeo; `CATALOGUE.json` | CC BY 4.0 |
| `extract/own_ocean` | runs given the ocean of their own world (`piSST`), with control and `amip` runs: global means | Earth System Grid Federation and Pangeo | CC BY 4.0 |
| `extract/cmip7_ecs` | fourfold carbon dioxide and control runs: global means | Earth System Grid Federation | CC BY 4.0 |
| `extract/cmip7_future` | free-running models, past and scenarios: zonal and global means | Earth System Grid Federation | CC BY 4.0 |
| `raw/myhre2025` | trends of 285 runs of 35 models | G. Myhre and others, [doi:10.5281/zenodo.15087491](https://doi.org/10.5281/zenodo.15087491) | CC BY 4.0 |

## Ocean, ice and emissions

| Folder | Content | Source | Licence |
|---|---|---|---|
| `extract/ace_ocean` | sea temperature on boxes of 10° and 20° and area of the sea ice, monthly, from PCMDI-AMIP 1.1.10, HadISST 1.1, OISST 2.1, ERSSTv5 and COBE-SST 2 | PCMDI and Met Office (input4MIPs), NOAA, Japan Meteorological Agency via NOAA; reduced here | CC BY 4.0 |
| `raw/nsidc_index` | Sea Ice Index version 4 (G02135) | National Snow and Ice Data Center, [doi:10.7265/a98x-0f50](https://doi.org/10.7265/a98x-0f50) | free with citation |
| `raw/igcc2025` | Indicators of Global Climate Change 2025: assessed forcing | C. Smith and others, [doi:10.5281/zenodo.21494229](https://doi.org/10.5281/zenodo.21494229) | CC BY 4.0 |
| `raw/gistemp` | surface temperature, GISTEMP version 4 | NASA GISS, <https://data.giss.nasa.gov/gistemp/> | NASA, open without restriction (CC0) |
| `raw/hadcrut5` | surface temperature, HadCRUT 5.1 | Met Office Hadley Centre, <https://www.metoffice.gov.uk/hadobs/hadcrut5/> | Open Government Licence 3 |
| `raw/ncei_ohc` | heat of the ocean | NOAA National Centers for Environmental Information | US government, public domain |
| `raw/oisst_sst` | land mask of OISST version 2.1 | NOAA Physical Sciences Laboratory, <https://psl.noaa.gov> | US government, public domain |
| `raw/feedback_runs_2026` | yearly net radiation of E3SMv2 and HadGEM3 over the observed ocean and of a neural network | S. Van Loon and others, [doi:10.5281/zenodo.19958908](https://doi.org/10.5281/zenodo.19958908) | MIT licence |

## Not in the archive

The terms of these sources do not allow us to pass them on under the licence of the archive, or do not say so. The scripts in `download/` fetch them; keys are read from environment variables or from a file `.env` in the folder of the code. `run_all.sh` leaves out the scripts and stages whose data are missing; only the water vapour of Remote Sensing Systems, which belongs to the main argument, it asks for.

| Folder | Content | Source | Terms | How to get it |
|---|---|---|---|---|
| `extract/c3s_toa` | seasonal forecasts of six centres | Copernicus Climate Data Store, [doi:10.24381/cds.68dd14c3](https://doi.org/10.24381/cds.68dd14c3) | terms of the contributing centres | `download/forecasts.py seasonal`; free account at the Copernicus Climate Data Store (`CDSAPI_KEY`) |
| `extract/s2s_days` | sub-seasonal repeat forecasts, sunlight absorbed at the surface | ECMWF Data Store, S2S database, <https://ecds.ecmwf.int> | CC BY 4.0 and CC BY-NC 4.0, by centre | `download/forecasts.py s2s`; the same account |
| `raw/ccmi1_rsut` | chemistry–climate models tied to the real winds and free (CCMI-1) | Centre for Environmental Data Analysis, <https://data.ceda.ac.uk/badc/wcrp-ccmi> | registration, CCMI data policy | `download/chemistry_climate_models.py`; free registration at CEDA (`CEDA_TOKEN`) |
| `raw/rss_vapor` | column of water vapour from microwave instruments | Remote Sensing Systems, <https://www.remss.com> | not to be passed on | `download/small_records.py rss_vapor`; open |
| `extract/meris_par` | MERIS, daylight at the sea surface | NASA Ocean Biology DAAC, <https://oceancolor.gsfc.nasa.gov> | terms of ESA | `download/ocean_colour.py meris`; free NASA Earthdata account (`EARTHDATA_TOKEN`) |
| `raw/zelinka_ecs` | climate sensitivities of CMIP6 models | M. D. Zelinka, <https://github.com/mzelinka/cmip56_forcing_feedback_ecs> | none stated | `download/small_records.py zelinka_ecs`; open |
| `learned_models` | own runs of learned atmosphere models over the observed ocean | weights of the authors: <https://huggingface.co/allenai>, <https://github.com/WillyChap/miles-credit> | global means are in `results/series` | `download/learned_models/`; needs a graphics card |

## Small series kept with the code

In `results/series`; global means and sums that were worked out from larger files, or points read from figures.

| File | Content | Source | Script in `download/` |
|---|---|---|---|
| `cmip6_amip_1979_2014.json`, `cmip6_amip_1994_2014.json`, `cmip6_amip_2000_2014.json` | reflected sunlight of one run of each model over the observed ocean, global means by month | CMIP6 models, read from the Pangeo copy on Google Cloud | `older_models.py amip` |
| `cmip6_amip_ocean_belts.json` | the same over the ocean cells that SeaWiFS sees | CMIP6 models, read from the Pangeo copy on Google Cloud | `older_models.py seawifs` |
| `cmip6_abrupt_4xco2.json` | four models after a fourfold rise of carbon dioxide, yearly | CMIP6 models, read from the Pangeo copy on Google Cloud | `older_models.py co2` |
| `cmip6_free_running_2003_2018.json` | models with an ocean of their own, absorbed sunlight | CMIP6 models, read from the Pangeo copy on Google Cloud and ESGF | `older_models.py free` |
| `cam6_goga.json` | ten runs of CAM6 over the observed ocean, to April 2021 | NSF NCAR, dataset d651010, <https://gdex.ucar.edu> | `older_models.py cam6` |
| `hadgem3_decadal_forecasts.json` | ten decadal forecasts of HadGEM3-GC31-MM | Met Office, ESGF | `older_models.py hadgem3` |
| `pairs_of_runs.csv` | runs over the observed ocean with changing and with fixed emissions: CESM2, NorESM2, HadGEM3 and AM4 | [doi:10.11582/2024.00024](https://doi.org/10.11582/2024.00024), [doi:10.5281/zenodo.4784726](https://doi.org/10.5281/zenodo.4784726) | `older_models.py pairs` |
| `cesm3_poster_curves.json` | curves of CESM3/CAM7 with and without observed winds, read from an open poster | D. Fillmore and others, [doi:10.5281/zenodo.24842553](https://doi.org/10.5281/zenodo.24842553), CC BY 4.0 | `cesm3_poster.py` |
| `ceres_lamp_sun_and_aqua.csv` | response of CERES on NOAA-20 to its lamp and to the sun, and Aqua minus NOAA-20, read from the figures of a public talk | CERES Science Team Meeting, October 2026 | `ceres_instrument_slides.py` |
| `sea_temperature_nino34.csv` | sea temperature of the central Pacific by month | OISST 2.1, NOAA | `ocean_surface.py boxes` |
| `ocean_heat_iap.csv` | heat of the world ocean, IAPv4.2, global sums | Institute of Atmospheric Physics, Chinese Academy of Sciences, <http://www.ocean.iap.ac.cn> | `small_records.py iap_ohc` |
| `learned_models.json` | own runs of learned atmosphere models over the observed ocean, global means | see `learned_models` above | `learned_models/ace.py collect` |
| `estimated_drift_of_noaa20.csv` | an earlier estimate by the author of how far CERES on NOAA-20 drifts, from the differences between its channels by day; used only for the diamonds of Extended Data Fig. 1 and for stored variants that the text does not use | CERES | – |

Contains modified Copernicus Climate Change Service information; neither the European Commission nor ECMWF is responsible for any use of it. Contains data of the European Centre for
Medium-Range Weather Forecasts (ECMWF, <https://www.ecmwf.int>; CC BY 4.0) and data of the Japanese Reanalysis for Three Quarters of a Century (Japan Meteorological Agency,
[doi:10.20783/DIAS.645](https://doi.org/10.20783/DIAS.645)), reduced here.
