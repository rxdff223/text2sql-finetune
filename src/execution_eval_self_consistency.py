"""Evaluate SQL generation with self-consistency and real DB execution accuracy."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

from model_utils import generate_sql, load_model


def extract_question_from_messages(messages):
    for msg in messages:
        if msg["role"] == "user":
            match = re.search(r"### Question:\n(.+)$", msg["content"], re.DOTALL)
            if match:
                return match.group(1).strip()
    return ""


def normalize_sql(sql: str) -> str:
    sql = (sql or "").strip().rstrip(";").strip()
    sql = re.sub(r"\s+", " ", sql)
    return sql.lower()


def classify_difficulty(sql: str) -> str:
    sql_upper = (sql or "").upper()
    nested = sql_upper.count("SELECT") - 1
    has_join = "JOIN" in sql_upper
    has_group = "GROUP BY" in sql_upper
    has_having = "HAVING" in sql_upper
    has_set_op = any(op in sql_upper for op in ["UNION", "INTERSECT", "EXCEPT"])
    score = nested * 2 + has_join * 1 + has_group * 1 + has_having * 2 + has_set_op * 2
    if score == 0:
        return "easy"
    if score <= 2:
        return "medium"
    if score <= 4:
        return "hard"
    return "extra_hard"


def execute_query(conn: sqlite3.Connection, sql: str) -> dict:
    if not sql or not sql.strip():
        return {"success": False, "error": "empty_sql"}
    try:
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description] if cur.description else []
        return {"success": True, "rows": rows, "cols": cols}
    except Exception as exc:  # pragma: no cover
        return {"success": False, "error": str(exc)[:200]}


def compare_results(pred_result: dict, gold_result: dict) -> dict:
    if not pred_result["success"]:
        return {"match": False, "reason": "pred_failed", "detail": pred_result.get("error", "")}
    if not gold_result["success"]:
        return {"match": False, "reason": "gold_failed", "detail": gold_result.get("error", "")}
    pred_rows = set(map(tuple, pred_result["rows"]))
    gold_rows = set(map(tuple, gold_result["rows"]))
    if pred_rows == gold_rows:
        return {"match": True, "reason": "exact_match"}
    if gold_rows:
        overlap = len(pred_rows & gold_rows)
        recall = overlap / len(gold_rows)
        return {
            "match": False,
            "reason": "result_mismatch",
            "recall": recall,
            "gold_count": len(gold_rows),
            "pred_count": len(pred_rows),
        }
    return {"match": False, "reason": "result_mismatch"}


def self_consistent_prediction(model, tokenizer, messages: list[dict], num_candidates: int = 5):
    candidates = []
    for _ in range(max(1, int(num_candidates))):
        sql = generate_sql(
            model,
            tokenizer,
            messages,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
        cleaned = re.sub(r"```.*?```", "", sql, flags=re.S).strip()
        candidates.append(cleaned)
    counts = Counter(normalize_sql(sql) for sql in candidates if sql.strip())
    if not counts:
        return ""
    best_sql, _ = counts.most_common(1)[0]
    return best_sql


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--eval_file", type=str, default="data/eval.jsonl")
    parser.add_argument("--spider_dev_file", type=str, default="data/spider/dev.json")
    parser.add_argument("--db_dir", type=str, default="data/spider/database")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--output_file", type=str, default="outputs/self_consistency_eval.json")
    parser.add_argument("--n_candidates", type=int, default=5)
    args = parser.parse_args()

    model, tokenizer = load_model(args.model_path, args.base_model)

    with open(args.spider_dev_file, "r", encoding="utf-8") as f:
        dev_data = json.load(f)

    db_id_to_sqlite = {}
    for item in dev_data:
        db_id = item["db_id"]
        db_id_to_sqlite[db_id] = str(Path(args.db_dir) / db_id / f"{db_id}.sqlite")

    with open(args.eval_file, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]

    if args.max_samples:
        samples = samples[: args.max_samples]

    eval_samples = []
    for sample in samples:
        messages = sample["messages"]
        gold_sql = messages[-1]["content"].strip()
        db_id = next((item["db_id"] for item in dev_data if item.get("query") == gold_sql), None)
        if not db_id:
            continue
        sqlite_path = db_id_to_sqlite.get(db_id)
        if sqlite_path and Path(sqlite_path).exists():
            eval_samples.append({
                "messages": messages,
                "gold_sql": gold_sql,
                "db_id": db_id,
                "sqlite_path": sqlite_path,
            })

    results = {
        "total": 0,
        "exact_match": 0,
        "execution_accuracy": 0,
        "by_difficulty": {},
        "reason_breakdown": {},
    }
    predictions = []

    for sample in eval_samples:
        messages = sample["messages"]
        gold_sql = sample["gold_sql"]
        difficulty = classify_difficulty(gold_sql)
        pred_sql = self_consistent_prediction(model, tokenizer, messages, args.n_candidates)

        em = normalize_sql(pred_sql) == normalize_sql(gold_sql)
        if em:
            results["exact_match"] += 1

        try:
            conn = sqlite3.connect(sample["sqlite_path"])
            conn.text_factory = str
            pred_result = execute_query(conn, pred_sql)
            gold_result = execute_query(conn, gold_sql)
            comparison = compare_results(pred_result, gold_result)
            ex_match = comparison["match"]
            ex_reason = comparison["reason"]
            conn.close()
        except Exception:
            ex_match = False
            ex_reason = "db_error"

        if ex_match:
            results["execution_accuracy"] += 1

        results["total"] += 1
        results["reason_breakdown"][ex_reason] = results["reason_breakdown"].get(ex_reason, 0) + 1

        results["by_difficulty"].setdefault(difficulty, {"em": 0, "ex": 0, "total": 0})
        results["by_difficulty"][difficulty]["em"] += int(em)
        results["by_difficulty"][difficulty]["ex"] += int(ex_match)
        results["by_difficulty"][difficulty]["total"] += 1

        predictions.append({
            "db_id": sample["db_id"],
            "gold_sql": gold_sql,
            "pred_sql": pred_sql,
            "exact_match": em,
            "execution_accuracy": ex_match,
            "difficulty": difficulty,
        })

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"metrics": results, "predictions": predictions}, f, ensure_ascii=False, indent=2)

    print(f"Total: {results['total']}")
    print(f"Exact Match: {results['exact_match'] / results['total'] * 100:.2f}%")
    print(f"Execution Accuracy: {results['execution_accuracy'] / results['total'] * 100:.2f}%")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
