#!/usr/bin/env python3
"""Rebuild the paper's tables and figure data from run directories.

    python scripts/summarize.py --runs runs/paper                     # every artifact, as markdown
    python scripts/summarize.py --runs runs/paper --table tab:ablation_3 --out results/
    python scripts/summarize.py --runs runs/paper --real runs/paper/real --out results/

Runs are found where scripts/sweep.py puts them: <runs>/<group>/<class>/fold<NNNN>_r<seed>
(configs/paper/experiments.yaml); the Real baseline in <real>/<class>/real_baseline.json
(scripts/real_baseline.py; default <runs>/real). How each table reads the runs is in
configs/paper/tables.yaml. Partial results are fine: every cell gives its number of samples, and
what is missing is listed under each table. --out writes one CSV per table and SUMMARY.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reagent import summarize as S  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", default="runs/paper", help="the runs root (default runs/paper)")
    ap.add_argument("--real", default=None, help="the Real baseline root (default <runs>/real)")
    ap.add_argument("--table", action="append", default=None, metavar="LABEL",
                    help="only this artifact (repeatable), e.g. tab:ablation_3")
    ap.add_argument("--out", default=None, help="write SUMMARY.md and one CSV per table here")
    ap.add_argument("--tables", default=str(S.TABLES), help=argparse.SUPPRESS)
    ap.add_argument("--experiments", default=str(S.E.EXPERIMENTS), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    spec = S.load_spec(a.tables)
    if a.table:
        unknown = [t for t in a.table if t not in spec["artifacts"]
                   and not any(k.split("/")[0] == t for k in spec["artifacts"])]
        if unknown:
            print(f"unknown table(s) {unknown}; known: {', '.join(spec['artifacts'])}", file=sys.stderr)
            return 2
    res = S.summarize(a.runs, a.real, labels=a.table, tables_path=a.tables,
                      experiments_path=a.experiments)
    md = S.render_markdown(res, spec)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "SUMMARY.md").write_text(md)
        for p in S.write_csv(res, out):
            print(f"wrote {p}")
        print(f"wrote {out / 'SUMMARY.md'}")
    else:
        print(md, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
