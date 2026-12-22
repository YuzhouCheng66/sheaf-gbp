"""Check the paper catalogue or compile the selected editions in temporary directories."""

import argparse
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


def pages(path):
    env = dict(os.environ, LC_ALL="C")
    text = subprocess.check_output(["pdfinfo", path], text=True, errors="replace", env=env)
    return int(re.search(r"^Pages:\s+(\d+)$", text, flags=re.M)[1])


def records():
    with (ROOT / "catalog.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {r["id"]: r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate paper identifier")
    for row in rows:
        for field in ("pdf", "tex", "experiment", "evidence"):
            base = ROOT if field in ("pdf", "tex") else ROOT.parent
            path = (base / row[field]).resolve()
            if not path.is_relative_to(base) or not path.exists():
                raise ValueError(f"{row['id']} has a missing or invalid {field} path")
        if row["engine"] not in ("pdflatex", "xelatex"):
            raise ValueError(row["engine"])
    return index


def build(row, destination):
    source = ROOT / row["tex"]
    label = row["id"]
    # Pin the dates printed in the archived manuscripts.
    epoch = {
        "gbp_trees": "1797768000",
        "unified": "1797897600",
        "unified_reading": "1797897600",
    }.get(label, "1797854400")
    env = dict(os.environ, TZ="UTC", SOURCE_DATE_EPOCH=epoch, FORCE_SOURCE_DATE="1")
    mode = "-xelatex" if row["engine"] == "xelatex" else "-pdf"
    with tempfile.TemporaryDirectory(prefix="gbp-paper-") as tmp:
        work = Path(tmp) / "project"
        shutil.copytree(source.parent, work,
                        ignore=shutil.ignore_patterns("*.aux", "*.out", "*.log", "*.fls",
                                                      "*.fdb_latexmk", "*.xdv", "*.synctex.gz"))
        pdf = work / source.with_suffix(".pdf").name
        pdf.unlink(missing_ok=True)
        cmd = ["latexmk", mode, "-interaction=nonstopmode", "-halt-on-error",
               "-file-line-error", source.name]
        proc = subprocess.run(cmd, cwd=work, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace")
        if proc.returncode or not pdf.is_file():
            raise RuntimeError(f"{label} failed\n{proc.stdout[-3500:]}")
        log = (work / source.with_suffix(".log").name).read_text(errors="replace")
        for pattern in ("Missing character:", "There were undefined references",
                        "There were undefined citations", "Overfull \\hbox", "Overfull \\vbox"):
            if pattern in log:
                print(f"  Inspect {label} for {pattern}")
        count = pages(pdf)
        if count != int(row["pages"]):
            print(f"  Page count changed from {row['pages']} to {count}")
        target = destination / (label + ".pdf")
        with target.open("xb") as stream, pdf.open("rb") as src:
            shutil.copyfileobj(src, stream)
        print(f"Built {target.name} ({count} pages)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", nargs="*", help="paper identifiers from catalog.csv")
    parser.add_argument("--all", action="store_true", help="build every catalogue entry serially")
    parser.add_argument("--output", type=Path, help="new output directory outside papers/")
    args = parser.parse_args()
    index = records()
    if args.all and args.paper:
        parser.error("Choose --all or a list of identifiers.")
    selected = list(index) if args.all else list(dict.fromkeys(args.paper))
    if not selected and args.output is None:
        for label, row in index.items():
            if pages(ROOT / row["pdf"]) != int(row["pages"]):
                raise ValueError(f"Page count differs for {label}")
            print(f"{label:30} {row['pages']:>3} pages   {row['pdf']}")
        print(f"Verified {len(index)} PDF, source and experiment mappings.")
        return
    if not selected or not args.output or set(selected) - set(index):
        parser.error("Supply valid IDs or --all together with --output NEW_DIRECTORY.")
    destination = args.output.resolve()
    if destination.is_relative_to(ROOT) or destination.exists():
        parser.error("Choose a new directory outside papers/.")
    destination.mkdir(parents=True)
    for label in selected:
        build(index[label], destination)


if __name__ == "__main__":
    main()
