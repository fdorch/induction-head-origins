"""Table 3: WER and insertions with the outputs of heads scaled by 1.5, under noise.

Writes results/table3/<decoder>_seed<seed>.json with the word errors, insertions and reference
words of each condition and set of scaled heads, over assets/lists/test-clean-400 and
test-other-400. Conditions: clean, and babble or white noise at 5 and 0 dB SNR. Sets:
none         no heads scaled.
c_k          C_k: the top 3 % of heads by prefix_matching (induction_heads of results/heads).
random<i>    10 sets with one head from the layer of each head of C_k, outside C_k.
same_layers  the other heads of the layers of C_k.
importance   the heads with the largest ASR importance, as many as in C_k; h1 and h2 excluded.
"""

import argparse
import random
import zlib
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import torch

from src.data import Utterance, load_utterances, split_ids
from src.heads import Head, top_heads
from src.model import DECODERS, SlamAsr
from src.noise import NoiseBank, add_noise, noise_rng
from src.results import load_json, save_json
from src.wer import WordErrors, word_errors

TEST_SETS = (("test-clean", 20), ("test-other", 21))  # split and noise tag; list assets/lists/<split>-400
CONDITIONS = ("clean", "babble:5", "babble:0", "white:5", "white:0")
ALPHA = 1.5


def random_sets(c_k: list[Head], n_heads: int, n_sets: int = 10) -> list[list[Head]]:
    """Sets with one head, outside c_k, from the layer of each head of c_k."""
    rng = random.Random(zlib.crc32(b"pm_top20"))
    sets = []
    for _ in range(n_sets):
        chosen: dict[int, list[int]] = defaultdict(list)
        for layer, _ in c_k:
            free = [h for h in range(n_heads) if (layer, h) not in c_k and h not in chosen[layer]]
            chosen[layer].append(rng.choice(free))
        sets.append([(layer, h) for layer, heads in chosen.items() for h in heads])
    return sets


def head_sets(heads: dict, n_heads: int) -> dict[str, list[Head]]:
    """The sets of scaled heads, from the head statistics of results/heads."""
    c_k = [tuple(h) for h in heads["induction_heads"]]
    pair = [tuple(h) for h in heads["pair"]]
    importance = torch.tensor(heads["importance"])
    ranked = [h for h in top_heads(importance, importance.numel()) if h not in pair]
    sets = {"none": [], "c_k": c_k}
    sets |= {f"random{i}": s for i, s in enumerate(random_sets(c_k, n_heads))}
    layers = sorted({layer for layer, _ in c_k})
    sets["same_layers"] = [(layer, h) for layer in layers for h in range(n_heads) if (layer, h) not in c_k]
    sets["importance"] = ranked[: len(c_k)]
    return sets


def noisy(
    utterances: list[Utterance], indices: list[int], condition: str, tag: int, bank: NoiseBank
) -> list[Utterance]:
    """The utterances with noise added; the noise of each is fixed by its index in the split."""
    if condition == "clean":
        return utterances
    kind, snr = condition.split(":")
    return [
        replace(u, audio=add_noise(u.audio, kind, float(snr), noise_rng(tag, i, kind, float(snr)), bank))
        for u, i in zip(utterances, indices, strict=True)
    ]


def main() -> None:
    formatter = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=formatter)
    parser.add_argument("--decoder", required=True, choices=list(DECODERS))
    parser.add_argument("--seed", required=True, type=int, choices=[1, 2, 3])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--heads-dir", default="results/heads")
    parser.add_argument("--out-dir", default="results/table3")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    model = SlamAsr(args.decoder, args.seed, args.models_dir, args.ckpt_dir).cuda().eval()
    heads = load_json(Path(args.heads_dir, f"{args.decoder}_seed{args.seed}.json"))
    sets = head_sets(heads, model.lm.config.num_attention_heads)
    bank = NoiseBank(Path(args.data_dir, "noise_bank"))

    counts: dict[str, WordErrors] = defaultdict(WordErrors)
    for split, tag in TEST_SETS:
        utterances = load_utterances(args.data_dir, split, f"{split}-400")
        index = {uid: i for i, uid in enumerate(split_ids(args.data_dir, split))}
        indices = [index[u.id] for u in utterances]
        for condition in CONDITIONS:
            noisy_utterances = noisy(utterances, indices, condition, tag, bank)
            batches = model.batches(noisy_utterances)
            for name, scaled in sets.items():
                errors = word_errors(model, batches, noisy_utterances, scale=dict.fromkeys(scaled, ALPHA))
                counts[f"{condition} {name}"] += errors
                print(f"{split} {condition} {name}: WER {errors.wer:.2f}", flush=True)
    results = {key: asdict(errors) for key, errors in counts.items()}
    save_json(Path(args.out_dir, f"{args.decoder}_seed{args.seed}.json"), results)


if __name__ == "__main__":
    main()
