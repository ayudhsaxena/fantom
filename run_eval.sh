export CUDA_VISIBLE_DEVICES=0
python eval_fantom.py \
    --model "/data/user_data/ayudhs/textarena/verifiers/outputs/textarena_checkpoint-200_TruthAndDeception-v0_2025-04-06_01-44-43/checkpoint-100" \
    --batch-size 512 \
