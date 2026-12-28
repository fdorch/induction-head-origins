"""Babble and white noise added at a given SNR, fixed by (set tag, utterance index, kind, SNR).

Babble is the sum of 4 talkers at unit RMS, each a random stretch of consecutive utterances
from a bank of LibriSpeech dev-other utterances. SNR is over the whole utterance.
"""

import json
from pathlib import Path

import numpy as np

KINDS = {"babble": 1, "white": 2}


class NoiseBank:
    """Utterances concatenated in <dir>/bank.npy (float16, 16 kHz); <dir>/index.json: their offsets."""

    def __init__(self, path: str | Path) -> None:
        self.offsets: list[list[int]] = json.loads(Path(path, "index.json").read_text())["offsets"]
        self.audio = np.load(Path(path, "bank.npy"), mmap_mode="r")

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, i: int) -> np.ndarray:
        start, length = self.offsets[i]
        return np.asarray(self.audio[start : start + length], dtype=np.float32)


def noise_rng(tag: int, index: int, kind: str, snr: float) -> np.random.Generator:
    return np.random.default_rng([tag, index, KINDS[kind], int(snr) + 100])


def babble(n: int, rng: np.random.Generator, bank: NoiseBank, talkers: int = 4) -> np.ndarray:
    noise = np.zeros(n, np.float32)
    for _ in range(talkers):
        parts, total = [], 0
        while total < n:
            parts.append(bank[int(rng.integers(len(bank)))])
            total += len(parts[-1])
        talker = np.concatenate(parts)
        start = int(rng.integers(len(talker) - n + 1))
        talker = talker[start : start + n]
        noise += talker / (np.sqrt((talker**2).mean()) + 1e-8)
    return noise


def add_noise(
    audio: np.ndarray, kind: str, snr: float, rng: np.random.Generator, bank: NoiseBank
) -> np.ndarray:
    if kind == "white":
        noise = rng.standard_normal(len(audio)).astype(np.float32)
    else:
        noise = babble(len(audio), rng, bank)
    scale = np.sqrt((audio**2).mean()) / (np.sqrt((noise**2).mean()) * 10 ** (snr / 20))
    return (audio + scale * noise).astype(np.float32)
