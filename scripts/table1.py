"""Table 1: WER when the attention of heads to the speech is blocked.

Writes results/table1/<decoder>_seed<seed>.json:
intact  no heads blocked.
c10     C_10, the 10 heads with the highest prefix_matching in results/heads/<decoder>_seed<seed>.json.
random  the 10 sets of 10 heads of assets/table1_random_heads.json. Each set has one head from the
        layer of each head of C_10, drawn outside the copy-like heads: the top 3 % by prefix-matching
        and by two copying scores, and heads with a retrieval score above 0.1.
Greedy decoding of assets/lists/test-clean-300.
"""

import argparse
from pathlib import Path

import torch

from src.data import load_utterances
from src.heads import top_heads
from src.model import DECODERS, SlamAsr
from src.results import load_json, save_json
from src.wer import word_errors

RANDOM_HEADS = Path("assets/table1_random_heads.json")


def main() -> None:
    formatter = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=formatter)
    parser.add_argument("--decoder", required=True, choices=list(DECODERS))
    parser.add_argument("--seed", required=True, type=int, choices=[1, 2, 3])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--heads-dir", default="results/heads")
    parser.add_argument("--out-dir", default="results/table1")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    heads = load_json(Path(args.heads_dir, f"{args.decoder}_seed{args.seed}.json"))
    c10 = top_heads(torch.tensor(heads["prefix_matching"]), 10)
    random_sets = [[tuple(h) for h in s] for s in load_json(RANDOM_HEADS)[args.decoder]]

    model = SlamAsr(args.decoder, args.seed, args.models_dir, args.ckpt_dir).cuda().eval()
    utterances = load_utterances(args.data_dir, "test-clean", "test-clean-300")
    batches = model.batches(utterances)

    results = {"intact": word_errors(model, batches, utterances).wer}
    print(f"intact: {results['intact']:.2f}", flush=True)
    results["c10"] = word_errors(model, batches, utterances, c10).wer
    print(f"C_10 blocked: {results['c10']:.2f}", flush=True)
    results["random"] = []
    for i, heads_set in enumerate(random_sets):
        results["random"].append(word_errors(model, batches, utterances, heads_set).wer)
        print(f"random set {i}: {results['random'][-1]:.2f}", flush=True)
    save_json(Path(args.out_dir, f"{args.decoder}_seed{args.seed}.json"), results)


if __name__ == "__main__":
    main()
