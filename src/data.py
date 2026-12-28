"""LibriSpeech utterances listed in assets/lists."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile
import whisper

LISTS_DIR = Path(__file__).resolve().parents[1] / "assets" / "lists"


@dataclass
class Utterance:
    id: str
    audio: np.ndarray  # 16 kHz mono
    text: str  # lower-case transcript


def read_transcripts(split_dir: Path) -> dict[str, str]:
    """Lower-case transcripts of a LibriSpeech split, by utterance id."""
    texts = {}
    for path in split_dir.glob("*/*/*.trans.txt"):
        for line in path.read_text().splitlines():
            uid, text = line.split(" ", 1)
            texts[uid] = text.lower()
    return texts


def load_utterances(data_dir: str | Path, split: str, list_name: str) -> list[Utterance]:
    """Utterances of a LibriSpeech split listed in assets/lists/<list_name>.txt, in list order."""
    split_dir = Path(data_dir, "LibriSpeech", split)
    texts = read_transcripts(split_dir)
    utterances = []
    for uid in (LISTS_DIR / f"{list_name}.txt").read_text().split():
        speaker, chapter, _ = uid.split("-")
        audio = whisper.load_audio(str(split_dir / speaker / chapter / f"{uid}.flac"))
        utterances.append(Utterance(uid, audio, texts[uid]))
    return utterances


def load_word_times(data_dir: str | Path) -> dict[str, list[tuple[float, float]]]:
    """Start and end (s) of each word of the test-clean utterances, by utterance id,
    from the Montreal Forced Aligner alignments downloaded in Step 2."""
    path = Path(data_dir, "LibriSpeech", "mfa_alignments", "test_clean.parquet")
    rows = pq.read_table(path, columns=["id", "words"]).to_pylist()
    return {row["id"]: [(w["start"], w["end"]) for w in row["words"] if w["word"]] for row in rows}


def split_ids(data_dir: str | Path, split: str, max_seconds: float = 30) -> list[str]:
    """Sorted ids of the utterances of a LibriSpeech split up to max_seconds long."""
    paths = sorted(Path(data_dir, "LibriSpeech", split).glob("*/*/*.flac"), key=lambda p: p.stem)
    return [p.stem for p in paths if soundfile.info(p).duration <= max_seconds]
