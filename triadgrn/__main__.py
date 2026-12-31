"""Command-line interface for the two stages of the TriadGRN evaluation protocol."""

import argparse
from pathlib import Path

import torch

from .config import Plan
from .protocol import evaluate, read, select


def main():
    parser = argparse.ArgumentParser(prog="triadgrn", description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for stage in ("select", "evaluate"):
        sub = commands.add_parser(stage)
        sub.add_argument("--data-root", type=Path, default=Path("data"))
        sub.add_argument("--run", required=True, type=Path, help="Run directory, new for select")
        sub.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
        sub.add_argument("--threads", type=int, default=4)
        if stage == "select":
            sub.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    try:
        device = torch.device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    if args.stage == "select":
        select(args.data_root, args.run, Plan.parse(read(args.config)), device)
    else:
        evaluate(args.data_root, args.run, device)


if __name__ == "__main__":
    main()
