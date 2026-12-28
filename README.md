<div align="center">
<h1>Induction Head Origins of SLAM-ASR Speech Recognition Models</h1>

[**Artem Fedorchenko**](https://scholar.google.com/citations?user=9dsO2ssAAAAJ&hl=en)<sup>*</sup> · [**Tanel Alumäe**](https://scholar.google.com/citations?user=Kdo-J_8AAAAJ&hl=en)

Tallinn University of Technology, Estonia
<br>
*corresponding author

<a href="https://arxiv.org/abs/2611.24721v1"><img src="https://img.shields.io/badge/arXiv-0000FF?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
<a href="https://www.alphaxiv.org/abs/2611.24721"><img src="https://img.shields.io/badge/alphaXiv-0000FF?style=for-the-badge&logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjEzNCAyMzkgMTI1NiAxMjU2Ij48ZyBmaWxsPSJub25lIiBzdHJva2U9IndoaXRlIiBzdHJva2Utd2lkdGg9IjEzNSI+PHBhdGggZD0iTTE4MiA4ODNMNTMzLjIgNTM0LjJBMTM1LjUgMTM1LjUgMCAwIDEgNzI0LjggNTM0LjJMODkyLjUgNzAxLjkiLz48cGF0aCBkPSJNNjk1IDczMEw0MjEuNyAxMDAxLjdBMTM5IDEzOSAwIDAgMCA2MTguMyAxMTk4LjNMMTM0MiA0NzQuNiIvPjxwYXRoIGQ9Ik0xMTE4LjUgOTI2TDEzNDIuNSAxMTQ5LjUiLz48L2c+PC9zdmc+" alt="alphaXiv"></a>
<a href="https://huggingface.co/artemmm/induction-head-origins"><img src="https://img.shields.io/badge/Hugging_Face-0000FF?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face"></a>

<img src="assets/figure2.png" width="100%" alt="Induction heads and attention noise cancelling pairs in SLAM-ASR inference">
</div>

> What makes a small trained map from encoder states to the embedding space of a frozen language model sufficient for competitive speech recognition? The premise of the SLAM-ASR architecture is that a frozen language model possesses linguistic knowledge rich enough to perform the recognition task. This assumption, while reasonable, provides little insight into the mechanisms underlying these models. We therefore seek the concrete internal structures on which they rely. This work shows that SLAM-ASR models rely on induction heads of the frozen language model: the same heads that copy repeated token sequences in text are also important for mapping speech embeddings to transcript tokens. Moreover, we find pairs of heads that behave as a constrained form of differential attention, cancelling attention noise and sharpening attention onto the previously generated word. Finally, we show how induction heads could be used to improve transcription quality under noisy audio.

## Environment

```bash
./run.sh --steps 1                        # pixi, CUDA 12.8
./run.sh --steps 1 --env pip --gpu rocm   # pip, ROCm 6.4
```

We used [LUMI](https://lumi-supercomputer.eu/) (Stack: AMD MI250X, ROCm 6.4) to run our experiments; it uses the so-called containers to package relevant software for compute-heavy jobs. We provide the full package list of the container we used in [`container-env/lumi-pip-freeze.txt`](container-env/lumi-pip-freeze.txt).

## Experiment Data

```bash
./run.sh --steps 2                        # into data/; --data-dir DIR to change
```

Downloads LibriSpeech dev-clean, dev-other, test-clean and test-other from [OpenSLR](https://www.openslr.org/12), the Montreal Forced Aligner alignments of test-clean from [`gilkeyio/librispeech-alignments`](https://huggingface.co/datasets/gilkeyio/librispeech-alignments) (the same file as we used in the paper), and the babble noise bank used for Table 3 from our [Hugging Face](https://huggingface.co/artemmm/induction-head-origins) repository (1000 dev-other utterances).

## Checkpoints

The trained projectors are available on [Hugging Face](https://huggingface.co/artemmm/induction-head-origins), together with the frozen models they are used with. The command below downloads projector checkpoints, decoders and the encoder we used in the paper. Since Llama-3.2 and Gemma-2 are gated, one needs to accept their licenses on [`meta-llama/Llama-3.2-3B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) and [`google/gemma-2-2b-it`](https://huggingface.co/google/gemma-2-2b-it); and log in with `hf auth login` before running step 3.

```bash
./run.sh --steps 3
```

## Induction Heads

We find induction heads of each decoder we consider by computing the score given in Eq. 2 in the paper. Given a sequence of 50 random tokens each repeating twice, the score is the attention a head computes at the second occurrence of a token to the token that followed its first occurrence. The score is averaged over 40 sequences and computed on the text-only decoder. $\mathcal{C}_k$ is the set of the $k$ heads with the highest score.

## Attention Noise Cancelling Heads

$h_1$ is the head with the largest ASR importance: the increase in cross-entropy on the transcripts of 200 dev-clean utterances ([`assets/lists/dev-clean-200.txt`](assets/lists/dev-clean-200.txt)) when the head's attention to the speech embeddings is blocked. $h_2$ is the head of the same layer whose output is most anti-aligned with that of $h_1$.

Step 4 finds both types of heads for every decoder and seed:

```bash
./run.sh --steps 4
```

Steps 4–7 run all decoders and seeds by default; one can use `--decoders` and `--seeds` to restrict them to a subset, e.g. `./run.sh --steps 4 --decoders gemma --seeds "1 2"`.

We provide the head statistics used in the paper in [`results/heads/`](results/heads/), one file per decoder and seed (`<decoder>_seed<seed>.json`), so Steps 5–7 can be run without this step. Each file contains:

- `induction_heads`: the top 3 % of heads by score, highest first ($\mathcal{C}_k$ is the first $k$),
- `pair`: $h_1$ and $h_2$ as `[layer, head]`,
- `pair_cos`: the mean cosine of $h_1$'s output with that of each head in its layer,
- `prefix_matching`, `importance`, `speech_mass`: the score, the ASR importance and the mean attention on the speech of every head (layers × heads).

Step 4 overwrites these files; one can use `git diff results/heads` to inspect differences in numbers. Differences are expected, but their absolute value should be around $10^{-3}$. Based on our experiments, a run takes roughly 20–80 minutes on one AMD MI250X GPU.

## Reproducing Table 1

Table 1 shows ASR importance of $\mathcal{C}_k$ heads relative to randomly selected heads; we used $k=10$. We provide the random head indices we used in the paper in [`assets/table1_random_heads.json`](assets/table1_random_heads.json): 10 sets of 10 heads per decoder, one head from the layer of each head in $\mathcal{C}_{10}$, drawn outside of the induction and copying heads. For Llama and Gemma one of the sets contains $h_1$; when it is blocked WER increases to 45–58 % and 84–140 %, respectively, so the random column of Table 1 is the mean WER over the remaining 9 sets. We report the mean over all 10 sets as well.

Step 5 computes WER on 300 test-clean utterances ([`assets/lists/test-clean-300.txt`](assets/lists/test-clean-300.txt)) with $\mathcal{C}_{10}$ blocked and with each random set blocked, for every decoder and seed:

```bash
./run.sh --steps 5
```

## Reproducing Table 2

Table 2 shows the attention noise cancelling behaviour in $h_1, h_2$ for each decoder. We use a 300-utterance subset of test-clean to compute $-\cos$ and $\lambda$ from the outputs of $W_O^{h_1}v_j$ and $W_O^{h_2}v_j$ over the speech embeddings. Computing $\rho$ requires knowing speech embeddings of the previous word; we obtained them from the MFA alignments downloaded in step 2 (one speech embedding per 0.1 s). Step 6 below also computes WER with $h_1$, $h_2$ or both blocked; WER with $h_2$ blocked is not in Table 2 but we report it in the text.

```bash
./run.sh --steps 6
```

## Reproducing Table 3

Table 3 shows the practical importance of induction heads. We scale the outputs of $\mathcal{C}_k$ ($k$ = 3 % of heads) by $\alpha = 1.5$ and compare it with: scaling 10 sets of equally many random heads from the same layers and scaling remaining heads of the same layers. WER and insertion rate $I$ were computed on 400 test-clean and 400 test-other utterances ([`assets/lists/test-clean-400.txt`](assets/lists/test-clean-400.txt), [`assets/lists/test-other-400.txt`](assets/lists/test-other-400.txt)). We used clean and noise-augmented audio (babble and white noise at 5 and 0 dB SNR). Babble is a mix of 4 talkers from the noise bank downloaded in step 2 (1000 dev-other utterances). Noise added to each utterance is determined by a fixed seed, so every run uses the same noisy audio. Step 7 reproduces the procedure we used to compute numbers in Table 3. Additionally, it scales the heads with the largest ASR importance ($h_1$ and $h_2$ excluded); this row is not in Table 3 but we report it in the text.

```bash
./run.sh --steps 7
```
