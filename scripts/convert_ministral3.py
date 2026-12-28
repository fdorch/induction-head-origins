"""Convert the text decoder of Ministral-3-3B-Instruct-2512-BF16 to LlamaForCausalLM.

Llama-4 attention scaling is not applied: it is 1 below 16,384 positions.
"""

import argparse
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor
from transformers import AutoTokenizer


def llama_config(text_config: dict) -> dict:
    """Llama config of the Ministral text config; the key order is kept for the checksum."""
    t, rope = text_config, text_config["rope_parameters"]
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": t["hidden_size"],
        "intermediate_size": t["intermediate_size"],
        "num_hidden_layers": t["num_hidden_layers"],
        "num_attention_heads": t["num_attention_heads"],
        "num_key_value_heads": t["num_key_value_heads"],
        "head_dim": t["head_dim"],
        "hidden_act": t["hidden_act"],
        "rms_norm_eps": t["rms_norm_eps"],
        "vocab_size": t["vocab_size"],
        "max_position_embeddings": t["max_position_embeddings"],
        "rope_theta": rope["rope_theta"],
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": rope["factor"],
            "original_max_position_embeddings": rope["original_max_position_embeddings"],
            "beta_fast": rope["beta_fast"],
            "beta_slow": rope["beta_slow"],
            "mscale": rope["mscale"],
            "mscale_all_dim": rope["mscale_all_dim"],
        },
        "tie_word_embeddings": True,
        "attention_bias": False,
        "mlp_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "torch_dtype": "bfloat16",
        "ministral3_llama_4_scaling_beta_not_applied": rope.get("llama_4_scaling_beta"),
    }


def text_weights(src: Path) -> dict[str, Tensor]:
    """language_model.model.* renamed to model.*; the vision tower is dropped."""
    shards = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"].values()
    weights = {}
    for shard in sorted(set(shards)):
        with safe_open(src / shard, "pt") as f:
            for name in f.keys():
                if name.startswith("language_model.model."):
                    weights[name.removeprefix("language_model.")] = f.get_tensor(name)
    return weights


def copy_tokenizer(src: Path, dst: Path) -> None:
    """Copy the tokenizer and re-save it with the fixed pre-tokenizer regex."""
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy(src / name, dst)
    AutoTokenizer.from_pretrained(dst, fix_mistral_regex=True).save_pretrained(dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, help="Ministral-3-3B-Instruct-2512-BF16 folder")
    parser.add_argument("dst", type=Path, help="output folder")
    args = parser.parse_args()

    args.dst.mkdir(parents=True, exist_ok=True)
    text_config = json.loads((args.src / "config.json").read_text())["text_config"]
    with open(args.dst / "config.json", "w") as f:
        json.dump(llama_config(text_config), f, indent=1)
    save_file(text_weights(args.src), args.dst / "model.safetensors", metadata={"format": "pt"})
    shutil.copy(args.src / "generation_config.json", args.dst)
    copy_tokenizer(args.src, args.dst)


if __name__ == "__main__":
    main()
