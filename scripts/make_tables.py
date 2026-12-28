"""Print the paper's tables from results/; ranges are over seeds.

Table 1, random: mean WER over the random sets that do not contain h1; random sets containing
h1 are left out because blocking h1 alone raises the WER far above blocking C_10 (Table 2).
The last column keeps all 10 sets.
Table 2: the last column, WER with h2 blocked alone, is in the text of the paper.
Table 3: means over seeds; random: the mean over the 10 random sets; noisy: the mean over the
four noisy conditions. The last row, importance, is in the text of the paper.
"""

import argparse
from pathlib import Path
from statistics import mean

from src.model import DECODERS
from src.results import load_json
from src.wer import WordErrors

NAMES = {"llama": "Llama", "gemma": "Gemma", "ministral": "Ministral"}


def value_range(values: list[float], digits: int = 1) -> str:
    return f"{min(values):.{digits}f}–{max(values):.{digits}f}"


def table1(results_dir: Path, decoders: list[str], seeds: list[int]) -> str:
    rows = [
        "| decoder | intact | C_10 blocked | random | random, all 10 sets |",
        "|---|---|---|---|---|",
    ]
    random_sets = load_json(Path("assets/table1_random_heads.json"))
    for decoder in decoders:
        columns: dict[str, list[float]] = {"intact": [], "c10": [], "random": [], "all": []}
        for seed in seeds:
            run = load_json(results_dir / "table1" / f"{decoder}_seed{seed}.json")
            h1 = load_json(results_dir / "heads" / f"{decoder}_seed{seed}.json")["pair"][0]
            without_h1 = [
                w for w, heads in zip(run["random"], random_sets[decoder], strict=True) if h1 not in heads
            ]
            columns["intact"].append(run["intact"])
            columns["c10"].append(run["c10"])
            columns["random"].append(sum(without_h1) / len(without_h1))
            columns["all"].append(sum(run["random"]) / len(run["random"]))
        cells = " | ".join(value_range(v) for v in columns.values())
        rows.append(f"| {NAMES[decoder]} | {cells} |")
    return "\n".join(rows)


def table2(results_dir: Path, decoders: list[str], seeds: list[int]) -> str:
    rows = [
        "| decoder | layer: h1, h2 | -cos | lambda | rho h1 | rho eff. | WER h1 | WER both | WER h2 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for decoder in decoders:
        runs = [load_json(results_dir / "table2" / f"{decoder}_seed{seed}.json") for seed in seeds]
        pairs = set()
        for seed in seeds:
            h1, h2 = load_json(results_dir / "heads" / f"{decoder}_seed{seed}.json")["pair"]
            pairs.add(f"{h1[0]}: H{h1[1]}, H{h2[1]}")
        cells = [value_range([r[k] for r in runs], 2) for k in ("neg_cos", "lambda", "rho_h1", "rho_eff")]
        cells += [value_range([r[k] for r in runs]) for k in ("wer_h1", "wer_both", "wer_h2")]
        rows.append(f"| {NAMES[decoder]} | {' / '.join(sorted(pairs))} | {' | '.join(cells)} |")
    return "\n".join(rows)


def mean_rate(
    runs: list[dict], sets: list[str], conditions: tuple[str, ...], insertions: bool = False
) -> str:
    """Mean WER or insertion rate over runs, sets and conditions."""
    errors = [WordErrors(**run[f"{c} {s}"]) for run in runs for c in conditions for s in sets]
    return f"{mean(e.insertion_rate if insertions else e.wer for e in errors):.1f}"


def table3(results_dir: Path, decoders: list[str], seeds: list[int]) -> str:
    rows = [
        "| decoder | scaled | clean | babble 0 dB WER | babble 0 dB I | noisy WER | noisy I |",
        "|---|---|---|---|---|---|---|",
    ]
    noisy = ("babble:5", "babble:0", "white:5", "white:0")
    groups = {"none": ["none"], "C_k": ["c_k"], "random": [f"random{i}" for i in range(10)]}
    groups |= {"same layers": ["same_layers"], "importance": ["importance"]}
    for decoder in decoders:
        runs = [load_json(results_dir / "table3" / f"{decoder}_seed{seed}.json") for seed in seeds]
        for label, sets in groups.items():
            cells = [
                mean_rate(runs, sets, ("clean",)),
                mean_rate(runs, sets, ("babble:0",)),
                mean_rate(runs, sets, ("babble:0",), insertions=True),
                mean_rate(runs, sets, noisy),
                mean_rate(runs, sets, noisy, insertions=True),
            ]
            name = NAMES[decoder] if label == "none" else ""
            rows.append(f"| {name} | {label} | {' | '.join(cells)} |")
    return "\n".join(rows)


def main() -> None:
    formatter = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=formatter)
    parser.add_argument("table", type=int, choices=[1, 2, 3])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--decoders", nargs="+", choices=list(DECODERS), default=list(DECODERS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    table = {1: table1, 2: table2, 3: table3}[args.table]
    print(table(args.results_dir, args.decoders, args.seeds))


if __name__ == "__main__":
    main()
