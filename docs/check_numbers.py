"""Does every number of the paper follow from the stored results?

Reads docs/numbers.csv, one row per statement:
  section      section of the article, Extended Data figure or Supplementary Note
  statement    what the numbers are
  printed      the numbers as they are printed; "yes" for a statement in words
  source       where they are stored, "folder/file: key > key" under results/; several sources are separated by " ; "
               (a part of a key that begins with ~ is a pattern and collects the values of all keys that match it)
  calculation  empty when the stored values are printed as they are; otherwise how they follow from the sources a, b, c ...

Every value is rounded to the printed decimals and compared. Rows without printed numbers only say where a paragraph is stored.
Writes docs/numbers.md, the same table for reading, with the script that wrote each file.

Usage   python docs/check_numbers.py
"""

import csv
import json
import re
import sys
from functools import cache
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
NUMBER = re.compile(r"[−-]?\d[\d,]*(?:\.\d+)?")
SCRIPTS_OF_THE_ARTICLE = {
    "models_and_satellites": "analysis/01_models_and_satellites.py",
    "ocean_and_budget": "analysis/02_ocean_and_budget.py",
    "tropics": "analysis/03_tropics.py",
    "instruments_and_reanalyses": "analysis/04_instruments_and_reanalyses.py",
    "year_2026": "analysis/05_year_2026.py",
    "winds_and_storms": "analysis/06_winds_and_storms.py",
    "clouds": "analysis/07_clouds.py",
    "droplets_and_causes": "analysis/08_droplets_and_causes.py",
}


@cache
def stored(file):
    """Content of results/<file>.json."""
    return json.loads((RESULTS / f"{file}.json").read_text())


def look_up(source):
    """Value of one source: a number, a list, or for a pattern the list of all values that match."""
    file, path = source.split(": ", 1)
    values = [stored(file)]
    collected = False
    for part in path.split(" > "):
        if part.startswith("~"):
            collected = True
            values = [v for value in values for key, v in value.items() if re.fullmatch(part[1:], key)]
        else:
            values = [value[int(part)] if isinstance(value, list) else value[part] for value in values]
    if not values:
        raise KeyError(source)
    return values if collected else values[0]


def calculated(row):
    """The numbers that should have been printed, in their order."""
    values = [look_up(s) for s in row["source"].split(" ; ")]
    if not row["calculation"]:
        return [number for value in values for number in (value if isinstance(value, list) else [value])]
    names = dict(zip("abcdefgh", values, strict=False))
    tools = {"min": min, "max": max, "sum": sum, "len": len, "abs": abs, "mean": mean, "all": all}
    return [eval(formula, {"__builtins__": {}}, names | tools) for formula in row["calculation"].split(" ; ")]


def agrees(printed, value):
    """Is the printed number the value, rounded to as many decimals as are printed?"""
    text = printed.replace("−", "-").replace(",", "")
    decimals = len(text.split(".")[1]) if "." in text else 0
    return abs(float(text) - value) <= 0.5 * 10**-decimals + 1e-9


def check(row):
    """None if the row holds, otherwise what is wrong."""
    try:
        values = calculated(row)
    except (KeyError, IndexError, FileNotFoundError) as error:
        return f"not found: {error}"
    if row["printed"] == "yes":
        return None if all(values) else f"does not hold: {values}"
    printed = NUMBER.findall(row["printed"])
    if len(printed) != len(values):
        return f"{len(printed)} printed, {len(values)} stored"
    wrong = [f"{p} is stored as {v:.4g}" for p, v in zip(printed, values, strict=True) if not agrees(p, v)]
    return "; ".join(wrong) or None


@cache
def supporting_scripts():
    """Text of every script in supporting/."""
    return {str(p.relative_to(ROOT)): p.read_text() for p in sorted((ROOT / "supporting").rglob("*.py"))}


def script_of(file):
    """The script that writes results/<file>.json."""
    folder, name = file.split("/", 1)
    if folder != "supporting":
        return SCRIPTS_OF_THE_ARTICLE[folder]
    writes = re.compile(rf'store\(\s*f?"{re.escape(name)}"')
    return next((path for path, text in supporting_scripts().items() if writes.search(text)), "?")


def as_table(rows):
    """docs/numbers.md."""
    lines = [
        "# Where every number of the paper is stored",
        "",
        "`python docs/check_numbers.py` compares the printed numbers with the stored results and writes this file from",
        "`docs/numbers.csv`. Result files are `results/<file>.json`; a `~` begins a pattern for several keys.",
        "",
    ]
    section = None
    for row in rows:
        if row["section"] != section:
            section = row["section"]
            lines += [
                "",
                f"## {section}",
                "",
                "| Statement | Printed | Result file: key | Calculation | Script |",
                "|---|---|---|---|---|",
            ]
        files = [source.split(": ", 1)[0] for source in row["source"].split(" ; ") if source]
        scripts = list(dict.fromkeys(script_of(file) for file in files if not file.startswith("second")))
        source = "<br>".join(f"`{s}`" for s in row["source"].split(" ; ") if s)
        formula = f"`{row['calculation']}`" if row["calculation"] else ""
        cells = [row["statement"], row["printed"], source, formula, "<br>".join(f"`{s}`" for s in scripts)]
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    with open(ROOT / "docs" / "numbers.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    checked = [row for row in rows if row["printed"] and not row["source"].startswith("second")]
    problems = [(row, problem) for row in checked if (problem := check(row))]
    for row, problem in problems:
        print(f"{row['section']} | {row['statement']} | {problem}")
    (ROOT / "docs" / "numbers.md").write_text(as_table(rows), encoding="utf-8")
    print(
        f"{len(checked)} statements with numbers, {len(checked) - len(problems)} as stored, {len(problems)} not"
    )
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
