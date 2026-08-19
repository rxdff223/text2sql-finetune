#!/bin/bash
set -e

MODEL_PATH="${1:-outputs/text2sql-qlora-v4/final}"
BASE_MODEL="${2:-Qwen/Qwen2.5-Coder-7B-Instruct}"
EVAL_FILE="${3:-data/eval.jsonl}"
DB_DIR="${4:-data/spider/database}"
OUTPUT_FILE="${5:-outputs/self_consistency_eval.json}"

python src/execution_eval_self_consistency.py \
    --model_path "$MODEL_PATH" \
    --base_model "$BASE_MODEL" \
    --eval_file "$EVAL_FILE" \
    --db_dir "$DB_DIR" \
    --output_file "$OUTPUT_FILE" \
    --n_candidates 5
