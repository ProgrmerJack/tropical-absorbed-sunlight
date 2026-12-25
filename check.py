"""Run the analyses again in a folder of their own and compare every number with the stored results.

Usage   python check.py                  everything (about half an hour), then the comparison
        python check.py analysis         only the main argument, without the Extended Data
        python check.py --compare        only compare what an earlier run has left in again/

The new files go to again/ (results, figures, intermediate files), which is emptied first; the stored ones are neither used nor
touched, except the small published series in results/series, which are input. One line for every
file: how many numbers it holds and by how much the most different one differs. The last line counts the files that agree.
A number agrees if it differs by less than 0.1 % or by less than 0.0001; most agree to the last digit.
"""

import csv
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AGAIN = ROOT / "again"
RELATIVE, ABSOLUTE = 1e-3, 1e-4


def number(value):
    """The value as a number, or None."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def pairs(stored, new, place=""):
    """Every value of two nested results at the same place: (place, stored, new); a missing part counts as None."""
    if isinstance(stored, dict) and isinstance(new, dict):
        for key in stored.keys() | new.keys():
            yield from pairs(stored.get(key), new.get(key), f"{place} > {key}")
    elif isinstance(stored, list) and isinstance(new, list) and len(stored) == len(new):
        for i, (a, b) in enumerate(zip(stored, new)):
            yield from pairs(a, b, f"{place}[{i}]")
    else:
        yield place, stored, new


def read(path):
    if path.suffix == ".json":
        return json.loads(path.read_text())
    with open(path, newline="") as file:
        return [list(row) for row in csv.reader(file)]


def compare(stored, new):
    """Number of values, the largest difference, and the places that do not agree."""
    count, largest, wrong = 0, 0.0, []
    for place, a, b in pairs(read(stored), read(new)):
        x, y = number(a), number(b)
        if x is None or y is None:
            if a != b:
                wrong.append((place, a, b))
            continue
        count += 1
        if math.isnan(x) and math.isnan(y):
            continue
        difference = abs(x - y)
        largest = max(largest, difference)
        if not difference <= max(ABSOLUTE, RELATIVE * abs(x)):
            wrong.append((place, a, b))
    return count, largest, wrong


def main(arguments):
    if "--compare" not in arguments:
        if AGAIN.exists():
            shutil.rmtree(AGAIN)
        part = [argument for argument in arguments if argument == "analysis"]
        environment = os.environ | {"RUN_FOLDER": str(AGAIN), "PYTHON": sys.executable}
        subprocess.run(["bash", str(ROOT / "run_all.sh"), *part], check=True, env=environment)
    files = [p for p in sorted((ROOT / "results").rglob("*")) if p.suffix in (".json", ".csv")]
    agree, differ, absent = 0, 0, 0
    for stored in files:
        name = stored.relative_to(ROOT / "results")
        if name.parts[0] == "series":  # input, not made by these scripts
            continue
        new = AGAIN / "results" / name
        if not new.exists():
            absent += 1
            print(f"not run    {name}")
            continue
        count, largest, wrong = compare(stored, new)
        agree, differ = agree + (not wrong), differ + bool(wrong)
        word = "differs" if wrong else "agrees"
        print(f"{word:10s} {str(name):72s} {count:6d} numbers, largest difference {largest:.1e}")
        for place, a, b in wrong[:3]:
            print(f"           {place}: stored {a}, now {b}")
    print(f"\n{agree} files agree, {differ} differ, {absent} were not made again")
    return bool(differ)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
