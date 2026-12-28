"""Table 2: the attention noise cancelling pair h1, h2 of results/heads/<decoder>_seed<seed>.json.

Writes results/table2/<decoder>_seed<seed>.json:
neg_cos       negated median cosine between W_O^h1 v_j and W_O^h2 v_j over the speech positions j.
lambda        least-squares factor in W_O^h2 v_j = -lambda W_O^h1 v_j.
rho_h1        share of the attention of h1 on the speech that falls on the previous word.
rho_eff       the same for the positive part of the effective attention A^h1 - lambda A^h2.
wer_h1, wer_h2, wer_both   WER with the attention of h1, h2 or both to the speech blocked.
The first four are teacher-forced, at the tokens of every word but the first, on the utterances
of assets/lists/test-clean-300 whose transcript has as many words as their alignment.
WER is from greedy decoding of all of them.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import PreTrainedTokenizerBase

from src.data import load_utterances, load_word_times
from src.heads import Head, output_projection
from src.model import DECODERS, Batch, SlamAsr
from src.results import load_json, save_json
from src.wer import word_errors

FRAME = 0.1  # seconds per speech position


def previous_word(
    tok: PreTrainedTokenizerBase, tokens: list[int], words: list[tuple[float, float]], n_speech: int
) -> Tensor | None:
    """(tokens, n_speech) True at the speech positions of the word before the word of each token;
    None if the transcript and the alignment differ in the number of words."""
    if len(tok.decode(tokens).split()) != len(words):
        return None
    centres = torch.arange(n_speech) * FRAME + FRAME / 2
    in_word = torch.stack([(start <= centres) & (centres < end) for start, end in words])
    previous = torch.zeros(len(tokens), n_speech, dtype=torch.bool)
    for k in range(len(tokens)):
        word = len(tok.decode(tokens[: k + 1]).split()) - 1
        if word > 0:
            previous[k] = in_word[word - 1]
    return previous


def rho(maps: list[Tensor], previous: list[Tensor]) -> float:
    """Share of the positive part of attention maps (tokens, speech) on the previous word."""
    on_previous = sum(float((m.clamp(min=0) * p).sum()) for m, p in zip(maps, previous, strict=True))
    return on_previous / sum(float(m.clamp(min=0).sum()) for m in maps)


def pair_statistics(
    model: SlamAsr, batches: list[Batch], words: list[list[tuple[float, float]]], pair: list[Head]
) -> dict[str, float]:
    """neg_cos, lambda, rho_h1 and rho_eff of the pair; words: the word times of each utterance."""
    (layer, h1), (_, h2) = pair
    captured: dict[str, Tensor] = {}

    def record(record_layer: int, probs: Tensor, outputs: Tensor, values: Tensor) -> None:
        if record_layer == layer:
            captured["probs"], captured["values"] = probs[:, [h1, h2]], values[:, h1]

    maps, previous, values = [], [], []  # per utterance
    utterance_words = iter(words)
    with model.heads.intervene(record=record):
        for batch in batches:
            model(batch)
            first_query = captured["probs"].shape[2] - batch.tokens.shape[1]
            for row, (n_tokens, n_speech) in enumerate(zip(batch.lengths - 1, batch.n_speech, strict=True)):
                tokens = batch.tokens[row, :n_tokens].tolist()
                p = previous_word(model.tok, tokens, next(utterance_words), int(n_speech))
                if p is None:
                    continue
                keys = slice(model.speech_start, model.speech_start + int(n_speech))
                queries = slice(first_query, first_query + len(tokens))
                has_previous = p.any(1)
                attention = captured["probs"][row, :, queries, keys]
                maps.append(attention[:, has_previous.to(model.device)].float())
                previous.append(p[has_previous].to(model.device))
                values.append(captured["values"][row, keys].float())

    w_o = output_projection(model.lm, layer)
    v = torch.cat(values)
    a, b = v @ w_o[:, h1].T, v @ w_o[:, h2].T  # (positions, hidden)
    lam = float(-(a * b).sum() / a.pow(2).sum())
    return {
        "neg_cos": -float(F.cosine_similarity(a, b, dim=1).median()),
        "lambda": lam,
        "rho_h1": rho([m[0] for m in maps], previous),
        "rho_eff": rho([m[0] - lam * m[1] for m in maps], previous),
        "n_utterances": len(maps),
    }


def main() -> None:
    formatter = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=formatter)
    parser.add_argument("--decoder", required=True, choices=list(DECODERS))
    parser.add_argument("--seed", required=True, type=int, choices=[1, 2, 3])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--heads-dir", default="results/heads")
    parser.add_argument("--out-dir", default="results/table2")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    heads = load_json(Path(args.heads_dir, f"{args.decoder}_seed{args.seed}.json"))
    h1, h2 = [tuple(h) for h in heads["pair"]]

    model = SlamAsr(args.decoder, args.seed, args.models_dir, args.ckpt_dir).cuda().eval()
    utterances = load_utterances(args.data_dir, "test-clean", "test-clean-300")
    word_times = load_word_times(args.data_dir)
    batches = model.batches(utterances)

    results = pair_statistics(model, batches, [word_times.get(u.id, []) for u in utterances], [h1, h2])
    print(", ".join(f"{k} {v:.4g}" for k, v in results.items()), flush=True)
    for name, block in (("wer_h1", [h1]), ("wer_h2", [h2]), ("wer_both", [h1, h2])):
        results[name] = word_errors(model, batches, utterances, block).wer
        print(f"{name}: {results[name]:.2f}", flush=True)
    save_json(Path(args.out_dir, f"{args.decoder}_seed{args.seed}.json"), results)


if __name__ == "__main__":
    main()
