#!/usr/bin/env bash
set -euo pipefail

source /workspace/env.sh
cd /workspace/afr

ROOT="logs/waterbirds/decomp_gamma"
mkdir -p "$ROOT"

CODE_COMMIT=$(python - <<'PY'
import json
from pathlib import Path
from afr_decomp.weights import file_sha256

p = Path(
    "logs/waterbirds/decomp_primary/"
    "seed0_afr/weight_diagnostics.json"
)

d = json.loads(p.read_text())

assert d["train_decomp_sha256"] == file_sha256(
    "train_decomp.py"
)
assert d["weights_code_sha256"] == file_sha256(
    "afr_decomp/weights.py"
)

print(d["code_commit"])
PY
)

run_condition() {
    local seed="$1"
    local gamma="$2"
    local lam="$3"
    local condition="$4"
    local name="seed${seed}_${condition}"
    local extra=()

    if [[ "$condition" == "wgs" ]]; then
        name="${name}_k$5"
        extra=(--perm_index="$5")
    fi

    name="${name}_g${gamma}"

    local out="$ROOT/$name"

    if [[ -f "$out/.done" ]]; then
        test -s "$out/metrics.pkl"
        test -s "$out/weight_vectors.pt"
        test -s "$out/weight_diagnostics.json"
        test -s "$out/runtime.json"
        echo "SKIP COMPLETED: $name"
        return 0
    fi

    if [[ -e "$out" || -e "$out.log" ]]; then
        echo "ERROR: Incomplete output exists: $out"
        return 1
    fi

    echo "===== START: $name ====="

    env OMP_NUM_THREADS=4 python -u train_decomp.py \
        --condition="$condition" \
        --code_commit="$CODE_COMMIT" \
        --output_dir="$out" \
        --project=waterbirds \
        --seed="$seed" \
        --base_model_dir="logs/waterbirds/cosine_80_${seed}" \
        --checkpoint=final_checkpoint.pt \
        --model=imagenet_resnet50_pretrained \
        --data_dir=/workspace/afr/datasets/waterbirds_official \
        --dataset=SpuriousDataset \
        --data_transform=NoAugWaterbirdsCelebATransform \
        --num_augs=1 \
        --num_epochs=500 \
        --batch_size=128 \
        --emb_batch_size=-1 \
        --optimizer=sgd_optimizer \
        --scheduler=constant_lr_scheduler \
        --init_lr=0.01 \
        --momentum=0.0 \
        --weight_decay=0.0 \
        --grad_norm=1.0 \
        --loss=afr \
        --tune_on=train \
        --train_prop=-20 \
        --rebalance_weights=True \
        --finetune_on_val=True \
        --reuse_embeddings=True \
        --save_embeddings=False \
        --gamma="$gamma" \
        --reg_coeff="$lam" \
        --perm_dir=logs/waterbirds/decomp_permutations \
        "${extra[@]}" \
        > "$out.log" 2>&1 || {
            tail -n 40 "$out.log"
            return 1
        }

    test -s "$out/metrics.pkl"
    test -s "$out/weight_diagnostics.json"
    test -s "$out/weight_vectors.pt"
    test -s "$out/runtime.json"

    touch "$out/.done"

    tail -n 9 "$out.log"

    echo "===== COMPLETED: $name ====="
}

completed=0

for seed in 0 1 2 3 4; do

    case "$seed" in
        0) primary_gamma=6.0; lam=0.0 ;;
        1) primary_gamma=9.0; lam=0.1 ;;
        2) primary_gamma=5.0; lam=0.0 ;;
        3) primary_gamma=6.5; lam=0.1 ;;
        4) primary_gamma=7.0; lam=0.0 ;;
    esac

    for gamma in 0.0 2.0 4.0 6.0 8.0 10.0 14.0 20.0; do

        if [[ "$gamma" == "$primary_gamma" ]]; then
            echo "REUSE PRIMARY: seed=$seed gamma=$gamma"
            continue
        fi

        for condition in afr wg wh; do
            run_condition "$seed" "$gamma" "$lam" "$condition"
            completed=$((completed + 1))
            echo "PROGRESS: $completed/312"
        done

        for k in $(seq 0 4); do
            run_condition "$seed" "$gamma" "$lam" wgs "$k"
            completed=$((completed + 1))
            echo "PROGRESS: $completed/312"
        done

    done

    echo "===== SEED $seed COMPLETED ====="

done

actual=$(find "$ROOT" -name ".done" -type f | wc -l)

test "$actual" -eq 312

echo "================================"
echo "GAMMA SENSITIVITY: 312/312 COMPLETED"
echo "================================"
