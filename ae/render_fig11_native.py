"""Plot native Fig. 11 H100 latency and reorder overhead in exact paper style."""
import argparse
import csv
from pathlib import Path

from paper_plot_styles import plot_fig11_paper_style


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary_csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.summary_csv.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 80
    plot_fig11_paper_style(rows, args.output)


if __name__ == "__main__":
    main()
