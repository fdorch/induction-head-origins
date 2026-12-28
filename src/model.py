"""SLAM-ASR: frozen Whisper large-v3-turbo encoder -> trained projector -> frozen decoder."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import whisper
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import Utterance
from src.heads import Heads


@dataclass(frozen=True)
class Decoder:
    path: str  # folder in models/
    ckpt: str  # folder in checkpoints/
    prompt: str  # before the speech
    suffix: str  # between the speech and the transcript
    stop: str  # ends the transcript


DECODERS = {
    "llama": Decoder(
        path="Llama-3.2-3B-Instruct",
        ckpt="Llama",
        prompt="<|start_header_id|>system<|end_header_id|>\n\nYou are a helpful assistant.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nTranscribe the speech:",
        suffix="<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        stop="<|eot_id|>",
    ),
    "gemma": Decoder(
        path="gemma-2-2b-it",
        ckpt="Gemma",
        prompt="<start_of_turn>user\nTranscribe the speech:",
        suffix="<end_of_turn>\n<start_of_turn>model\n",
        stop="<end_of_turn>",
    ),
    "ministral": Decoder(
        path="Ministral-3-3B-text",
        ckpt="Ministral",
        prompt="[SYSTEM_PROMPT]You are a helpful assistant.[/SYSTEM_PROMPT][INST]Transcribe the speech:",
        suffix="[/INST]",
        stop="</s>",
    ),
}


@dataclass
class Batch:
    speech: Tensor  # (B, S, dim) projected speech; the end-of-speech embedding follows it
    n_speech: Tensor  # (B,) speech positions before the end-of-speech embedding
    tokens: Tensor  # (B, T) transcript tokens and the stop token, padded
    lengths: Tensor  # (B,)

    @property
    def mask(self) -> Tensor:
        """(B, T) True at the tokens that are not padding."""
        return torch.arange(self.tokens.shape[1], device=self.tokens.device) < self.lengths[:, None]

    def repeat(self, copies: int) -> "Batch":
        """The batch repeated along the batch dimension; copy i is rows i*B .. (i+1)*B - 1."""
        fields = (self.speech, self.n_speech, self.tokens, self.lengths)
        return Batch(*(torch.cat([x] * copies) for x in fields))


class Projector(nn.Module):
    """Concatenates every 5 encoder states and applies a two-layer MLP."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(1280 * 5, 2048)
        self.linear2 = nn.Linear(2048, dim)
        self.eos_embed = nn.Parameter(torch.zeros(dim))

    def forward(self, states: Tensor, n_states: Tensor) -> tuple[Tensor, Tensor]:
        """Projected speech (B, T/5 + 1, dim) with the end-of-speech embedding after the
        last non-padding position, and the number of those positions (B,)."""
        B, T, D = states.shape
        out = self.linear2(torch.relu(self.linear1(states.reshape(B, T // 5, D * 5))))
        eos = self.eos_embed.to(out.dtype).expand(B, 1, -1)
        out = torch.cat([out, eos], 1)
        n = (n_states.float() / 5).long().clamp(1, T // 5)
        out[torch.arange(B, device=n.device), n] = eos[:, 0]
        return out, n


class SlamAsr(nn.Module):
    def __init__(self, decoder: str, seed: int, models_dir: str | Path, ckpt_dir: str | Path) -> None:
        super().__init__()
        spec = DECODERS[decoder]
        lm_dir = Path(models_dir, spec.path)
        whisper_path = Path(models_dir, "whisper", "large-v3-turbo.pt")
        self.encoder = whisper.load_model(str(whisper_path), device="cpu").encoder
        self.lm = AutoModelForCausalLM.from_pretrained(lm_dir, dtype=torch.bfloat16)
        self.tok = AutoTokenizer.from_pretrained(lm_dir)
        self.projector = Projector(self.lm.config.hidden_size)
        ckpt = torch.load(Path(ckpt_dir, spec.ckpt, f"seed{seed}", "projector.pt"), weights_only=True)
        self.projector.load_state_dict(ckpt["projector"])
        self.requires_grad_(False)
        self.heads = Heads(self.lm)

        prompt = self.tok(spec.prompt, return_tensors="pt").input_ids[0]
        suffix = self.tok(spec.suffix, add_special_tokens=False, return_tensors="pt").input_ids[0]
        self.register_buffer("prompt", prompt, persistent=False)
        self.register_buffer("suffix", suffix, persistent=False)
        self.stop = self.tok.convert_tokens_to_ids(spec.stop)
        self.stop_ids = sorted({self.stop, self.tok.eos_token_id})  # end greedy decoding
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    @property
    def device(self) -> torch.device:
        return self.lm.device

    @property
    def speech_start(self) -> int:
        return len(self.prompt)

    def encode(self, audio: list[np.ndarray]) -> tuple[Tensor, Tensor]:
        """Projected speech (B, 301, dim) and the number of speech positions (B,)."""
        mels = [whisper.log_mel_spectrogram(a, n_mels=128) for a in audio]
        mel = torch.zeros(len(mels), 128, whisper.audio.N_FRAMES)
        for i, m in enumerate(mels):
            mel[i, :, : m.shape[1]] = m
        n_frames = torch.tensor([m.shape[1] for m in mels], device=self.device)
        with torch.autocast("cuda", enabled=False):
            states = self.encoder(mel.to(self.device))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.projector(states, (n_frames - 1) // 2 + 1)

    def tokenize(self, texts: list[str]) -> tuple[Tensor, Tensor]:
        """Transcript tokens and the stop token (B, T), padded, and their lengths (B,)."""
        ids = [torch.tensor(self.tok(t, add_special_tokens=False).input_ids + [self.stop]) for t in texts]
        lengths = torch.tensor([len(x) for x in ids], device=self.device)
        tokens = pad_sequence(ids, batch_first=True, padding_value=self.pad)
        return tokens.to(self.device), lengths

    def batches(self, utterances: list[Utterance], size: int = 8) -> list[Batch]:
        batches = []
        for i in range(0, len(utterances), size):
            chunk = utterances[i : i + size]
            speech, n_speech = self.encode([u.audio for u in chunk])
            tokens, lengths = self.tokenize([u.text for u in chunk])
            batches.append(Batch(speech, n_speech, tokens, lengths))
        return batches

    def inputs(self, batch: Batch, teacher_forced: bool) -> tuple[Tensor, Tensor]:
        """Input embeddings and attention mask: prompt, speech, suffix and, if teacher_forced,
        the transcript tokens but the last. Also sets the speech positions of self.heads."""
        B = batch.speech.shape[0]
        embed = self.lm.get_input_embeddings()
        parts = [embed(self.prompt).expand(B, -1, -1), batch.speech, embed(self.suffix).expand(B, -1, -1)]
        if teacher_forced:
            parts.append(embed(batch.tokens[:, :-1]))
        x = torch.cat(parts, 1)
        mask = torch.ones(x.shape[:2], dtype=torch.long, device=self.device)
        S = batch.speech.shape[1]
        start = self.speech_start
        mask[:, start : start + S] = torch.arange(S, device=self.device) <= batch.n_speech[:, None]
        self.heads.speech = (start, batch.n_speech)
        return x, mask

    def forward(self, batch: Batch) -> Tensor:
        """Teacher-forced logits (B, T, vocab) of the transcript tokens."""
        T = batch.tokens.shape[1]
        x, mask = self.inputs(batch, teacher_forced=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.lm(inputs_embeds=x, attention_mask=mask, logits_to_keep=T).logits
        return logits.float()

    def transcribe(self, batch: Batch, max_new_tokens: int = 200, budget: float = 0.75) -> list[str]:
        """Greedy transcripts, each cut at budget tokens per speech position (end of speech included)."""
        x, mask = self.inputs(batch, teacher_forced=False)
        n_tokens = ((batch.n_speech + 1).float() * budget).long().clamp(min=4).tolist()
        ids = self.lm.generate(
            inputs_embeds=x,
            attention_mask=mask,
            max_new_tokens=min(max_new_tokens, max(n_tokens)),
            do_sample=False,
            eos_token_id=self.stop_ids,
            pad_token_id=self.pad,
        )
        texts = []
        for row, n in zip(ids, n_tokens, strict=True):
            text = self.tok.decode(row[:n], skip_special_tokens=True).strip()
            for role in ("assistant", "user", "model"):  # a role header the decoder may repeat
                if text.startswith(role):
                    text = text[len(role) :].lstrip()
                    break
            texts.append(text)
        return texts

    def cross_entropy(self, batches: list[Batch], copies: int = 1) -> Tensor:
        """(copies,) mean teacher-forced cross-entropy per transcript token, for each copy
        of the batches (see Heads.intervene)."""
        total = torch.zeros(copies, dtype=torch.float64, device=self.device)
        count = 0
        for batch in batches:
            batch_copies = batch.repeat(copies)
            labels = batch_copies.tokens.masked_fill(~batch_copies.mask, -100)
            ce = F.cross_entropy(self(batch_copies).transpose(1, 2), labels, reduction="none")
            total += ce.double().sum(1).view(copies, -1).sum(1)
            count += int(batch.lengths.sum())
        return total / count
