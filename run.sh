#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")"

steps="1-7"
env=pixi    # pixi or pip
gpu=cuda    # cuda (CUDA 12.8) or rocm (ROCm 6.4)
data_dir=data
models_dir=models       # frozen encoder and decoders
ckpt_dir=checkpoints    # trained projectors
decoders="llama gemma ministral"
seeds="1 2 3"

help_message="Usage: $0 [--option value ...]
  --steps       steps to run: 1 env, 2 data, 3 models, 4 heads, 5-7 Tables 1-3 (default $steps)
  --env         pixi or pip (default $env)
  --gpu         cuda (CUDA 12.8) or rocm (ROCm 6.4) (default $gpu)
  --data-dir    LibriSpeech, alignments and noise bank (default $data_dir)
  --models-dir  frozen encoder and decoders (default $models_dir)
  --ckpt-dir    trained projectors (default $ckpt_dir)
  --decoders    steps 4-7 (default \"$decoders\")
  --seeds       steps 4-7 (default \"$seeds\")"

. scripts/parse_options.sh

hf_rev=597d17751c65cb09a29940f7913c39e72893f4bc    # artemmm/induction-head-origins: projectors, noise bank

case "$env:$gpu" in
    pixi:cuda) py="pixi run -e default python"; hf="pixi run -e default hf" ;;
    pixi:rocm) py="pixi run -e rocm python";    hf="pixi run -e rocm hf" ;;
    pip:cuda|pip:rocm) py=".venv/bin/python";   hf=".venv/bin/hf" ;;
    *) echo "$0: --env must be pixi or pip, --gpu cuda or rocm" >&2; exit 1 ;;
esac


steps=$(echo "$steps" | perl -e '
  $steps=<STDIN>; $has_format = 0;
  if($steps =~ m:(\d+)\-$:g){$start = $1; $end = $start + 10; $has_format ++;}
  elsif($steps =~ m:(\d+)\-(\d+):g){$start=$1;$end=$2; if($start==$end){}
    elsif($start<$end){$end=$2+1;}else{die;} $has_format++;}
  if($has_format>0){$steps=$start; for($i=$start+1;$i<$end;$i++){$steps.=":$i";}}
  print $steps;' 2>/dev/null) || exit 1

if [ -n "$steps" ]; then
    for x in $(echo "$steps" | tr ',: ' ' '); do
        index=$(printf "%02d" "$x")
        declare "step${index}=1"
    done
fi

if [ -n "${step01:-}" ]; then
    echo "Step 01: Environment setup ($env, $gpu)"
    if [ "$env" = pixi ]; then
        command -v pixi >/dev/null || { echo "pixi not found, see https://pixi.sh" >&2; exit 1; }
        pixi install -e "$([ "$gpu" = cuda ] && echo default || echo rocm)"
    else
        command -v ffmpeg >/dev/null || { echo "ffmpeg not found, install it with your system package manager" >&2; exit 1; }
        python3.12 -m venv .venv
        .venv/bin/pip install torch==2.9.1 \
            --index-url "https://download.pytorch.org/whl/$([ "$gpu" = cuda ] && echo cu128 || echo rocm6.4)"
        .venv/bin/pip install -r requirements.txt
    fi
    $py -c "import torch; print('torch', torch.__version__, '| GPU available:', torch.cuda.is_available())"
fi


if [ -n "${step02:-}" ]; then
    echo "Step 02: Data -> $data_dir"
    mkdir -p "$data_dir/downloads"

    # LibriSpeech from OpenSLR, md5 sums from https://www.openslr.org/resources/12/md5sum.txt
    while read -r md5 split; do
        if [ -d "$data_dir/LibriSpeech/$split" ]; then
            echo "  $split: already present"
            continue
        fi
        tgz="$data_dir/downloads/$split.tar.gz"
        curl -fL --retry 5 --retry-delay 30 -o "$tgz" "https://www.openslr.org/resources/12/$split.tar.gz"
        echo "$md5  $tgz" | md5sum -c -
        tar -xzf "$tgz" -C "$data_dir"
        rm "$tgz"
    done <<'EOF'
42e2234ba48799c1f50f24a7926300a1 dev-clean
c8d0bcc9cca99d4f8b62fcc847357931 dev-other
32fa31d27d2e1cad72775fee3f4849a9 test-clean
fb5a50374b501bb3bac4815ee91d3135 test-other
EOF

    # Word alignments: the file used for the paper (checked by sha256)
    ali="$data_dir/LibriSpeech/mfa_alignments/test_clean.parquet"
    if [ ! -f "$ali" ]; then
        mkdir -p "$(dirname "$ali")"
        curl -fL --retry 5 --retry-delay 30 -o "$ali" \
            "https://huggingface.co/datasets/gilkeyio/librispeech-alignments/resolve/main/data/test_clean-00000-of-00001.parquet"
    fi
    echo "58924ba73025fb7950fbb9beb14e199a7849c870915957833b476e485eff374a  $ali" | sha256sum -c -

    # Babble noise bank of Table 3: 1000 dev-other utterances
    bank="$data_dir/noise_bank"
    mkdir -p "$bank"
    while read -r sha file; do
        [ -f "$bank/$file" ] || curl -fL --retry 5 --retry-delay 30 -o "$bank/$file" \
            "https://huggingface.co/artemmm/induction-head-origins/resolve/$hf_rev/noise_bank/$file"
        echo "$sha  $bank/$file" | sha256sum -c -
    done <<'EOF'
d9e61449aed1df71f39efacb1b2c4a33be9aab86ca2c89b52ef51a152ab123d7 bank.npy
04b45d9628e82e91dde10929741c97a4440da3dfde3e0240b54d4d29e829d390 index.json
EOF
fi


if [ -n "${step03:-}" ]; then
    echo "Step 03: Models -> $models_dir, projectors -> $ckpt_dir"

    # Encoder: openai-whisper "turbo"; the sha256 is part of the URL
    sha=aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a
    enc="$models_dir/whisper/large-v3-turbo.pt"
    if [ ! -f "$enc" ]; then
        mkdir -p "$(dirname "$enc")"
        curl -fL --retry 5 --retry-delay 30 -o "$enc" "https://openaipublic.azureedge.net/main/whisper/models/$sha/large-v3-turbo.pt"
    fi
    echo "$sha  $enc" | sha256sum -c -

    # Decoders
    while read -r repo rev; do
        $hf download "$repo" --revision "$rev" --local-dir "$models_dir/${repo#*/}" \
            --exclude 'original/*' consolidated.safetensors
    done <<'EOF'
meta-llama/Llama-3.2-3B-Instruct            0cb88a4f764b7a12671c53f0838cd831a0843b95
google/gemma-2-2b-it                        299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8
mistralai/Ministral-3-3B-Instruct-2512-BF16 b6d637bef2393152b3da2b2fde72eecdee30557e
EOF

    # Ministral: text decoder only, as LlamaForCausalLM
    mi="$models_dir/Ministral-3-3B-text"
    if [ ! -f "$mi/model.safetensors" ]; then
        $py scripts/convert_ministral3.py "$models_dir/Ministral-3-3B-Instruct-2512-BF16" "$mi"
    fi
    (cd "$mi" && sha256sum -c -) <<'EOF'
8b69572a2e15b2997510c1c1e0e95136a4d49880c7156bf7ab469e05fcc3a452  config.json
e0923390059f84a9180b00e5501778acc45ea9856cd7f2fd68208b360927c677  generation_config.json
da754fcaf50042132efa6299c70a524b350a0e2790f6b2195fe690203b325814  model.safetensors
8233d50ad79471ccb483a869703b940f5db1763db7ffd7c0134e0cec1a00a56e  special_tokens_map.json
d5f6046775b112f0e2d456ee9dba450684ab964fe5c4e231599bdc6773028135  tokenizer.json
667123a16b172048dedb97db62da3fd9e14b902f42a8d53ea369b9941e8b2018  tokenizer_config.json
EOF

    # Projectors: 3 decoders x 3 seeds
    $hf download artemmm/induction-head-origins --revision "$hf_rev" \
        --local-dir "$ckpt_dir" --include '*/projector.pt'
    (cd "$ckpt_dir" && sha256sum -c -) <<'EOF'
0aa0e6ecc5e8d6eb2d5b0fafb92de30a7403c34676e670df64b1467cd451b323  Llama/seed1/projector.pt
e4b0c8416b7bcf8206acc2558606086f96d47bb28b43abb997be640f7b6b2e0e  Llama/seed2/projector.pt
0fdcfd5a04a5b6a2f79ef1761c45763afc4b69c07bc632aede1fa11294848db4  Llama/seed3/projector.pt
9c78d9422fd8c9b1780c9231ed3b97a64659e1d6d2962fd3aaf4cf03caed02ca  Gemma/seed1/projector.pt
b2cddf9572d18ec7e9ec80ce573618a83ec4279b5220a10911118d4d5494b108  Gemma/seed2/projector.pt
bb5f6f9f7ccee4c0f8b37f39d70564aa14231cae2c082e0f91aee3e6f08983fa  Gemma/seed3/projector.pt
bf5eac258150ee4a5b8bb084650bdaafd6317394a095e46e4481c85ad3a66c98  Ministral/seed1/projector.pt
b277260f7767079f9fd20f2c9f60e48e9243068745659571831b9005a499fd56  Ministral/seed2/projector.pt
41900ba117ba1de44168b25f0a4afce69323fee1df0d1576ee1c93ab854e1f1a  Ministral/seed3/projector.pt
EOF
fi

if [ -n "${step04:-}" ]; then
    echo "Step 04: Heads -> results/heads"
    for decoder in $decoders; do
        for seed in $seeds; do
            $py -m scripts.find_heads --decoder "$decoder" --seed "$seed" \
                --data-dir "$data_dir" --models-dir "$models_dir" --ckpt-dir "$ckpt_dir"
        done
    done
fi

if [ -n "${step05:-}" ]; then
    echo "Step 05: Table 1 -> results/table1"
    for decoder in $decoders; do
        for seed in $seeds; do
            $py -m scripts.table1 --decoder "$decoder" --seed "$seed" \
                --data-dir "$data_dir" --models-dir "$models_dir" --ckpt-dir "$ckpt_dir"
        done
    done
    $py -m scripts.make_tables 1 --decoders $decoders --seeds $seeds
fi

if [ -n "${step06:-}" ]; then
    echo "Step 06: Table 2 -> results/table2"
    for decoder in $decoders; do
        for seed in $seeds; do
            $py -m scripts.table2 --decoder "$decoder" --seed "$seed" \
                --data-dir "$data_dir" --models-dir "$models_dir" --ckpt-dir "$ckpt_dir"
        done
    done
    $py -m scripts.make_tables 2 --decoders $decoders --seeds $seeds
fi

if [ -n "${step07:-}" ]; then
    echo "Step 07: Table 3 -> results/table3"
    for decoder in $decoders; do
        for seed in $seeds; do
            $py -m scripts.table3 --decoder "$decoder" --seed "$seed" \
                --data-dir "$data_dir" --models-dir "$models_dir" --ckpt-dir "$ckpt_dir"
        done
    done
    $py -m scripts.make_tables 3 --decoders $decoders --seeds $seeds
fi
