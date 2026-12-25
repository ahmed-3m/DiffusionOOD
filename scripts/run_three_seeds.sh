#!/bin/bash
# ============================================================================
# Run the 3-seed study (seeds 42, 123, 456) with λ=0.02.
#
# Usage:
#   bash scripts/run_three_seeds.sh
#   GPU=1 bash scripts/run_three_seeds.sh        # use a specific GPU
#   OUTPUT_DIR=outputs/my_run bash scripts/run_three_seeds.sh
#
# Expected time: ~6–8 hours per seed, ~18–24 hours total on a 32 GB GPU.
# Each seed checkpoints independently — you can rerun a failed seed alone.
#
# Protocol:
#   1. Train each seed with K=10 in-training validation (--num_trials 10) for
#      fast checkpoint selection (val/auroc every 10 epochs).
#   2. Evaluate the selected best checkpoints across all 3 seeds at K=50
#      (--num_trials 50, difference scoring, uniform timesteps) via
#      scripts/evaluate_external_ood.py to compute the 3-seed test mean ± std.
#
# Published values, for comparison:
#   0.9903 ± 0.0007 is the mean of the best validation AUROC (val/auroc) that the
#   three original λ=0.02 runs reached during training, with K=15 and mid_focus
#   timesteps. It is not the output of step 2, so step 2 can give another value.
#   0.9898 is a separate evaluation of the seed-42 λ=0.01 model
#   (K=50, mid_focus timesteps).
# ============================================================================

set -e

GPU="${GPU:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/three_seeds}"
VAL_TRIALS="${VAL_TRIALS:-10}"
EVAL_TRIALS="${EVAL_TRIALS:-50}"
export CUDA_VISIBLE_DEVICES="$GPU"

echo "=============================================="
echo "DiffusionOOD — 3-Seed Study (λ=0.02)"
echo "Started: $(date)"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Output: $OUTPUT_DIR"
echo "Val trials (checkpoint selection): K=$VAL_TRIALS"
echo "Test eval trials (3-seed summary): K=$EVAL_TRIALS"
echo "=============================================="

for SEED in 42 123 456; do
    echo ""
    echo "=============================================="
    echo "[$(date)] Starting seed $SEED (λ=0.02)"
    echo "=============================================="

    python scripts/train.py \
        --seed "$SEED" \
        --separation_loss_weight 0.02 \
        --num_trials "$VAL_TRIALS" \
        --batch_size 64 \
        --max_epochs 200 \
        --eval_interval 10 \
        --scoring_method difference \
        --timestep_mode uniform \
        --experiment_tag "thesis_seed${SEED}" \
        --wandb_mode disabled \
        --output_dir "${OUTPUT_DIR}/seed${SEED}"

    echo "[$(date)] Seed $SEED DONE"
    echo ""
done

echo "=============================================="
echo "[$(date)] Running 3-seed test evaluation (K=$EVAL_TRIALS)"
echo "=============================================="

mkdir -p "${OUTPUT_DIR}/raw_scores"
python scripts/evaluate_external_ood.py \
    --results_dir "$OUTPUT_DIR" \
    --num_trials "$EVAL_TRIALS" \
    --scoring_method difference \
    --timestep_mode uniform

echo "=============================================="
echo "All 3 seeds trained and evaluated: $(date)"
echo "=============================================="
echo ""
echo "Results saved to: ${OUTPUT_DIR}/external_ood_results.json"
echo "See aggregated.within_cifar (auroc_mean / auroc_std) for the 3-seed K=$EVAL_TRIALS summary."
