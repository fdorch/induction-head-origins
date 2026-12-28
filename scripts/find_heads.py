"""Find the heads of one decoder and seed; writes results/heads/<decoder>_seed<seed>.json.

prefix_matching  attention from the second copy of r_i to the first r_{i+1} on [BOS] r r,
                 for 40 sequences r of 50 random tokens (text only).
induction_heads  the top 3 % of heads by prefix_matching, highest first (C_k: the first k).
importance       increase of the teacher-forced cross-entropy on dev-clean-200 when the
                 head's attention to the speech is blocked.
pair             h1: the most important head; h2: the head of its layer whose output is the
                 most anti-aligned with h1's.
pair_cos         mean cosine of h1's output with the output of each head of its layer.
speech_mass      mean attention of each head on the speech.
pair_cos and speech_mass are averaged over the positions that predict transcript tokens.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from src.data import load_utterances
from src.heads import Head, output_projection, top_heads
from src.model import DECODERS, Batch, SlamAsr
from src.results import save_json


def prefix_matching(model: SlamAsr, n_seqs: int = 40, length: int = 50, batch_size: int = 8) -> Tensor:
    """(layers, heads) mean attention from each token of the second copy of r
    to the token that followed it in the first copy."""
    config = model.lm.config
    scores = torch.zeros(config.num_hidden_layers, config.num_attention_heads, device=model.device)
    queries = torch.arange(length + 1, 2 * length)

    def record(layer: int, probs: Tensor, outputs: Tensor, values: Tensor) -> None:
        scores[layer] += probs[:, :, queries, queries - length + 1].mean((0, 2))

    generator = torch.Generator().manual_seed(0)
    n_batches = n_seqs // batch_size
    with model.heads.intervene(record=record):
        for _ in range(n_batches):
            r = torch.randint(1000, 120000, (batch_size, length), generator=generator)
            bos = torch.full((batch_size, 1), config.bos_token_id)
            model.lm(input_ids=torch.cat([bos, r, r], 1).to(model.device))
    return scores / n_batches


def asr_importance(model: SlamAsr, batches: list[Batch], heads_per_pass: int = 8) -> Tensor:
    """(layers, heads) increase of the cross-entropy when the head's attention to the speech is blocked.
    Each forward pass runs heads_per_pass copies of a batch, with a different head blocked in each."""
    config = model.lm.config
    n_heads = config.num_attention_heads
    base = model.cross_entropy(batches)
    importance = torch.zeros(config.num_hidden_layers, n_heads)
    for layer in range(config.num_hidden_layers):
        for start in range(0, n_heads, heads_per_pass):
            group = [(layer, h) for h in range(start, min(start + heads_per_pass, n_heads))]
            with model.heads.intervene(block_per_copy=group):
                ce = model.cross_entropy(batches, copies=len(group))
            importance[layer, start : start + len(group)] = (ce - base).cpu()
        best = int(importance[layer].argmax())
        print(f"layer {layer}: most important head {best} (+{importance[layer, best]:.4f})", flush=True)
    return importance


def speech_mass_and_pair_cos(model: SlamAsr, batches: list[Batch], h1: Head) -> tuple[Tensor, Tensor]:
    """(layers, heads) mean attention on the speech, and (heads,) mean cosine of the output
    contributions of h1 with those of each head of its layer."""
    config = model.lm.config
    layer1, head1 = h1
    w_o = output_projection(model.lm, layer1)
    mass = torch.zeros(config.num_hidden_layers, config.num_attention_heads, device=model.device)
    cos = torch.zeros(config.num_attention_heads, device=model.device)

    def record(layer: int, probs: Tensor, outputs: Tensor, values: Tensor) -> None:
        # batch: the batch being run by the loop below
        T = batch.tokens.shape[1]
        queries = torch.arange(probs.shape[2] - T, probs.shape[2], device=model.device)
        valid = batch.mask.float()  # (B, T)
        speech = model.heads.speech_mask(probs.shape[-1])  # (B, K)
        on_speech = (probs[:, :, queries] * speech[:, None, None]).sum(-1)  # (B, H, T)
        mass[layer] += (on_speech * valid[:, None]).sum((0, 2))
        if layer == layer1:
            contrib = torch.einsum("bhqk,dhk->bqhd", outputs[:, :, queries].float(), w_o)
            c = F.cosine_similarity(contrib[:, :, head1 : head1 + 1], contrib, dim=-1)  # (B, T, H)
            cos.add_((c * valid[..., None]).sum((0, 1)))

    count = 0
    with model.heads.intervene(record=record):
        for batch in batches:
            model(batch)
            count += int(batch.lengths.sum())
    return mass / count, cos / count


def main() -> None:
    formatter = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=formatter)
    parser.add_argument("--decoder", required=True, choices=list(DECODERS))
    parser.add_argument("--seed", required=True, type=int, choices=[1, 2, 3])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--out-dir", default="results/heads")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    model = SlamAsr(args.decoder, args.seed, args.models_dir, args.ckpt_dir).cuda().eval()
    n_layers, n_heads = model.lm.config.num_hidden_layers, model.lm.config.num_attention_heads

    pm = prefix_matching(model)
    batches = model.batches(load_utterances(args.data_dir, "dev-clean", "dev-clean-200"))
    importance = asr_importance(model, batches)
    h1 = top_heads(importance, 1)[0]
    mass, cos = speech_mass_and_pair_cos(model, batches, h1)
    others = [h for h in range(n_heads) if h != h1[1]]
    h2 = (h1[0], min(others, key=lambda h: cos[h]))
    induction = top_heads(pm, round(0.03 * n_layers * n_heads))

    results = {
        "induction_heads": [list(h) for h in induction],
        "pair": [list(h1), list(h2)],
        "pair_cos": cos.tolist(),
        "prefix_matching": pm.tolist(),
        "importance": importance.tolist(),
        "speech_mass": mass.tolist(),
    }
    save_json(Path(args.out_dir, f"{args.decoder}_seed{args.seed}.json"), results)
    print(f"pair {h1}, {h2}: cos {cos[h2[1]]:.3f}, speech mass {mass[h1]:.2f}, {mass[h2]:.2f}")
    print(f"C_10: {induction[:10]}")


if __name__ == "__main__":
    main()
