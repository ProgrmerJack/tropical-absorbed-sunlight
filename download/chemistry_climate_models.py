"""Chemistry-climate models of CCMI-1, tied to analysed winds (refC1SD) and free (refC1): monthly reflected sunlight from 1998.

Writes  data/raw/ccmi1_rsut/<model>__<experiment>__<run>__<version>__<file>
Usage   python download/chemistry_climate_models.py
Needs CEDA_TOKEN (registration at the Centre for Environmental Data Analysis). Not passed on with this repository.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.fetch import add_to_manifest, download, secret, session
from sunlight.paths import RAW

ARCHIVE = "badc/wcrp-ccmi/data/CCMI-1/output"
MODELS = {
    "CMAM": "CCCma/CMAM",
    "CHASER-MIROC-ESM": "CHASER-MIROC-ESM/CHASER-MIROC-ESM",
    "EMAC-L47MA": "MESSy/EMAC-L47MA",
    "EMAC-L90MA": "MESSy/EMAC-L90MA",
    "MRI-ESM1r1": "MRI/MRI-ESM1r1",
    "CCSRNIES-MIROC3.2": "NIES/CCSRNIES-MIROC3.2",
    "GRIMs-CCM": "SNU-ACMG/GRIMs-CCM",
    "UMUKCA-UCAM": "U-CAMBRIDGE/UMUKCA-UCAM",
}


def names_in(folder):
    answer = session().get(f"https://data.ceda.ac.uk/{folder}?json", timeout=60)
    try:
        return [item["name"] for item in answer.json().get("items", [])]
    except ValueError:  # no such folder
        return []


def files_of(model, experiment):
    """Path in the archive and name for the newest version of every run that holds the variable."""
    folder = f"{ARCHIVE}/{MODELS[model]}/{experiment}/mon/atmos/monthly"
    for run in names_in(folder):
        if not re.match(r"r\d+i1p\d+$", run):
            continue
        for version in sorted(names_in(f"{folder}/{run}"), reverse=True):
            place = f"{folder}/{run}/{version}/rsut"
            files = [name for name in names_in(place) if name.endswith(".nc")]
            if files:
                for name in files:
                    if int(name.split("_")[-1][7:11]) >= 1998:  # last year in the file
                        yield f"{place}/{name}", f"{model}__{experiment}__{run}__{version}__{name}"
                break


def main():
    folder = RAW / "ccmi1_rsut"
    connection = session(secret("CEDA_TOKEN"))
    for model in MODELS:
        for experiment in ("refC1SD", "refC1"):
            for place, name in files_of(model, experiment):
                if (folder / name).exists():
                    continue
                address = f"https://dap.ceda.ac.uk/{place}?download=1"
                checksum = download(address, folder / name, connection)
                add_to_manifest(folder, {name: {"url": address, "sha256": checksum}})
                print(f"  {name}", flush=True)


if __name__ == "__main__":
    main()
