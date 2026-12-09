"""Command line: `pnplo download`, `pnplo study`, `pnplo analyze`."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pnplo", description="Pedestrian vs look-alike study")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download the dataset from Kaggle")
    d.add_argument("--data-dir", type=Path, default=Path("data"))

    s = sub.add_parser("study", help="train and evaluate every model (resumable)")
    s.add_argument("--data-dir", type=Path, default=Path("data"))
    s.add_argument("--runs-dir", type=Path, default=Path("runs"))
    s.add_argument("--size", type=int, default=140)
    s.add_argument("--epochs", type=int, default=20)
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    s.add_argument("--no-leak", action="store_true", help="skip the stop-on-test replication")
    s.add_argument("--only", nargs="+", help="run ids (prefixes) to run, e.g. hog_svm small_cnn")

    a = sub.add_parser("analyze", help="tables, significance tests and figures from runs/")
    a.add_argument("--runs-dir", type=Path, default=Path("runs"))
    a.add_argument("--out-dir", type=Path, default=Path("results"))
    a.add_argument("--data-dir", type=Path, default=Path("data"),
                   help="needed only for the example-errors figure")

    args = p.parse_args(argv)
    if args.cmd == "download":
        from .download import download

        download(args.data_dir)
    elif args.cmd == "study":
        from .study import run_study

        run_study(args.data_dir, args.runs_dir, size=args.size, epochs=args.epochs,
                  seeds=tuple(args.seeds), leak=not args.no_leak, only=args.only)
    else:
        from .analyze import analyze

        analyze(args.runs_dir, args.out_dir, args.data_dir)


if __name__ == "__main__":
    main()
