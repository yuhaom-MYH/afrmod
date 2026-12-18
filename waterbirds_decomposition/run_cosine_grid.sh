#!/usr/bin/env bash
set -euo pipefail

cd /workspace/afr

root="logs/waterbirds/grid_search"
mkdir -p "$root"

exec 9>"$root/.cosine_grid.lock"
flock -n 9 || {
    echo "ERROR: Another grid search is running"
    exit 1
}

set_status() {
    printf '%s\n' "$1" > "$root/.cosine_status.tmp"
    mv "$root/.cosine_status.tmp" "$root/.cosine_status"
}

trap 'rc=$?; if [ "$rc" -ne 0 ]; then set_status FAILED; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

set_status RUNNING

count=0

for seed in 0 1 2 3 4; do

    base="logs/waterbirds/cosine_80_${seed}"

    test -s "$base/final_checkpoint.pt"
    test -s "$base/embeddings.pkl"

    for g2 in $(seq 8 40); do
        gamma=$(printf '%d.%d' "$((g2/2))" "$((g2%2*5))")

        for lam in 0.0 0.1 0.2 0.3 0.4; do

            count=$((count+1))
            out="${root}/cosine_seed${seed}_g${gamma}_l${lam}"

            if [ -f "$out/.done" ] && [ -s "$out/metrics.pkl" ]; then
                echo "[$count/825] SKIP $out"
                continue
            fi

            echo "[$count/825] $(date '+%H:%M:%S') seed=$seed gamma=$gamma lambda=$lam"

            if /usr/bin/time -v env OMP_NUM_THREADS=4 \
                python -u train_embeddings.py \
                --output_dir="$out" \
                --project=waterbirds \
                --seed="$seed" \
                --base_model_dir="$base" \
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
                > "$out.log" 2>&1
            then
                test -s "$out/metrics.pkl"
                touch "$out/.done"
            else
                echo "ERROR: $out"
                tail -n 30 "$out.log"
                exit 1
            fi

        done
    done
done

echo "===== VERIFYING ALL RESULTS ====="

python - <<'PY'
from pathlib import Path
import pickle
import pandas as pd

root = Path("logs/waterbirds/grid_search")
count = 0

for seed in range(5):
    for g2 in range(8, 41):
        for l in range(5):
            path = root / f"cosine_seed{seed}_g{g2/2:.1f}_l{l/10:.1f}"

            assert (path / ".done").is_file(), path

            with open(path / "metrics.pkl", "rb") as f:
                df = pd.DataFrame.from_dict(
                    pickle.load(f), orient="index"
                )

            assert 500 in df.index, path
            assert df["val_worst_accuracy"].notna().all(), path
            assert df["test_worst_accuracy"].notna().all(), path

            count += 1

assert count == 825
print(f"PASS: All {count} runs verified")
PY

sync
set_status DONE
sync

echo "===== ALL 825 COSINE RUNS COMPLETED ====="
