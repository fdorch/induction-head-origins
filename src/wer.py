"""Word error rate over a corpus; lower case, punctuation removed."""

from collections.abc import Iterable
from dataclasses import dataclass

import jiwer

from src.data import Utterance
from src.heads import Head
from src.model import Batch, SlamAsr

NORMALIZE = jiwer.Compose(
    [
        jiwer.SubstituteRegexes({r"\s+": " "}),
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfWords(),
    ]
)


@dataclass
class WordErrors:
    errors: int = 0
    insertions: int = 0
    words: int = 0  # in the references

    def add(self, reference: str, hypothesis: str) -> None:
        out = jiwer.process_words(
            reference, hypothesis, reference_transform=NORMALIZE, hypothesis_transform=NORMALIZE
        )
        self.errors += out.substitutions + out.deletions + out.insertions
        self.insertions += out.insertions
        self.words += out.hits + out.substitutions + out.deletions

    def __add__(self, other: "WordErrors") -> "WordErrors":
        return WordErrors(
            self.errors + other.errors, self.insertions + other.insertions, self.words + other.words
        )

    @property
    def wer(self) -> float:
        return 100 * self.errors / self.words

    @property
    def insertion_rate(self) -> float:
        return 100 * self.insertions / self.words


def word_errors(
    model: SlamAsr,
    batches: list[Batch],
    utterances: list[Utterance],
    block: Iterable[Head] = (),
    scale: dict[Head, float] | None = None,
) -> WordErrors:
    """Errors of greedy decoding with the attention of the heads in block to the speech blocked
    and the outputs of the heads in scale multiplied by their factor."""
    counts = WordErrors()
    references = iter(u.text for u in utterances)
    with model.heads.intervene(block=block, scale=scale):
        for batch in batches:
            for hypothesis in model.transcribe(batch):
                counts.add(next(references), hypothesis)
    return counts
