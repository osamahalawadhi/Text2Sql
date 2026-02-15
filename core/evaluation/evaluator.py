# core/evaluation/evaluator.py
from __future__ import annotations

import itertools
import json
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from core.text2sql_service import Text2SQLService, ServiceConfig
from core.database import DatabaseManager
from core.utils import normalize_sqlite_error


@dataclass(frozen=True)
class EvalConfig:
    dev_json_path: str
    spider_root_dir: str

    log_dir: str = "results/eval"

    repair_rounds: int = 2
    compare_results: bool = True
    compare_exact_sql: bool = True

    max_examples: Optional[int] = None
    shuffle: bool = False
    seed: int = 42

    allowed_db_ids: Optional[List[str]] = None
    skip_gold_exec_errors: bool = True

    rm_max_perm_cols: int = 6


# -----------------------------
# Helpers
# -----------------------------
def _resolve_db_path(spider_root_dir: str, db_id: str) -> str:
    return os.path.abspath(os.path.join(spider_root_dir, db_id, f"{db_id}.sqlite"))


def _safe_read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_sql(sql: str) -> str:
    if not sql:
        return ""
    s = sql.strip()
    s = s.replace("```sql", "").replace("```", "").strip()
    return " ".join(s.split())


def _canon_cell(x: Any) -> str:
    if x is None:
        return "<NULL>"

    s = str(x).strip()
    if s.lower() in ("nan", "none", "null"):
        return "<NULL>"

    try:
        if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
            return str(int(s))
        f = float(s)
        if f.is_integer():
            return str(int(f))
        return str(f)
    except Exception:
        return s


def _df_to_rows(df: pd.DataFrame) -> Tuple[int, Tuple[Tuple[str, ...], ...]]:
    if df is None or df.empty:
        return 0, tuple()

    rows: List[Tuple[str, ...]] = []
    for row in df.to_numpy().tolist():
        rows.append(tuple(_canon_cell(v) for v in row))

    return int(df.shape[1]), tuple(sorted(rows))


def _permute_rows(
    rows: Tuple[Tuple[str, ...], ...], perm: Tuple[int, ...]
) -> Tuple[Tuple[str, ...], ...]:
    return tuple(sorted(tuple(r[i] for i in perm) for r in rows))


def result_match(df_pred: pd.DataFrame, df_gold: pd.DataFrame, max_perm_cols: int = 6) -> bool:
    # errors => mismatch
    if df_pred is not None and (not df_pred.empty) and ("error" in df_pred.columns):
        return False
    if df_gold is not None and (not df_gold.empty) and ("error" in df_gold.columns):
        return False

    pred_k, pred_rows = _df_to_rows(df_pred)
    gold_k, gold_rows = _df_to_rows(df_gold)

    if pred_k != gold_k:
        return False

    if pred_rows == gold_rows:
        return True

    if pred_k == 0:
        return False

    if pred_k > max_perm_cols:
        return False

    idx = tuple(range(pred_k))
    for perm in itertools.permutations(idx):
        if _permute_rows(pred_rows, perm) == gold_rows:
            return True

    return False


# -----------------------------
# Evaluator
# -----------------------------
class PromptEvaluator:
    def __init__(self, config: EvalConfig):
        self.cfg = config

        self.cfg_dev_json_path = os.path.abspath(self.cfg.dev_json_path)
        self.cfg_spider_root_dir = os.path.abspath(self.cfg.spider_root_dir)
        self.cfg_log_dir = os.path.abspath(self.cfg.log_dir)

        os.makedirs(self.cfg_log_dir, exist_ok=True)

        self.run_id = uuid.uuid4().hex[:10]
        self.jsonl_path = os.path.join(self.cfg_log_dir, f"eval_{self.run_id}.jsonl")
        self.summary_csv_path = os.path.join(self.cfg_log_dir, f"summary_{self.run_id}.csv")

        self.examples = self._load_examples()

    def _load_examples(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.cfg_dev_json_path):
            raise FileNotFoundError(f"dev.json not found: {self.cfg_dev_json_path}")

        data = _safe_read_json(self.cfg_dev_json_path)
        examples: List[Dict[str, Any]] = []

        allow = set(self.cfg.allowed_db_ids) if self.cfg.allowed_db_ids else None

        for ex in data:
            db_id = ex.get("db_id")
            question = ex.get("question")
            gold_sql = ex.get("query")

            if not db_id or not question or not gold_sql:
                continue
            if allow is not None and db_id not in allow:
                continue

            examples.append({"db_id": db_id, "question": question, "gold_sql": gold_sql})

        if self.cfg.shuffle:
            import random
            rnd = random.Random(self.cfg.seed)
            rnd.shuffle(examples)

        if self.cfg.max_examples is not None:
            examples = examples[: self.cfg.max_examples]

        return examples

    def _append_jsonl(self, row: Dict[str, Any]) -> None:
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def evaluate(self, strategies: Iterable[str]) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        strategies = list(strategies)

        dbs = sorted(set(e["db_id"] for e in self.examples))
        print(f"[Eval] run_id={self.run_id}")
        print(f"[Eval] examples={len(self.examples)}  db_ids={dbs}")
        print(f"[Eval] strategies={strategies}")

        for i, ex in enumerate(self.examples, start=1):
            db_id = ex["db_id"]
            question = ex["question"]
            gold_sql = ex["gold_sql"]

            db_path = _resolve_db_path(self.cfg_spider_root_dir, db_id)
            if not os.path.exists(db_path):
                self._append_jsonl({"run_id": self.run_id, "db_id": db_id, "missing_db": True, "db_path": db_path})
                continue

            # gold execution
            gold_db = DatabaseManager(db_path)
            t0_gold = time.perf_counter()
            gold_df = gold_db.execute_query(gold_sql)
            gold_exec_ms = int((time.perf_counter() - t0_gold) * 1000)

            gold_has_error = (not gold_df.empty) and ("error" in gold_df.columns)
            gold_err_type = normalize_sqlite_error(gold_df["error"].iloc[0]) if gold_has_error else None
            gold_db.close()

            if self.cfg.skip_gold_exec_errors and gold_has_error:
                self._append_jsonl(
                    {
                        "run_id": self.run_id,
                        "example_index": i,
                        "db_id": db_id,
                        "skipped": True,
                        "reason": "gold_exec_error",
                        "gold_error_type": gold_err_type,
                        "question": question,
                        "gold_sql": gold_sql,
                    }
                )
                continue

            for strategy in strategies:
                svc = Text2SQLService(
                    db_path=db_path,
                    prompt_strategy=strategy,
                    config=ServiceConfig(
                        repair_rounds=self.cfg.repair_rounds,
                        log_path=os.path.join(self.cfg_log_dir, f"service_{self.run_id}.jsonl"),
                    ),
                )

                t0 = time.perf_counter()
                pred_sql_final, pred_df_final, detail = svc.ask_with_repair_detailed(
                    question,
                    run_metadata={
                        "run_id": self.run_id,
                        "example_index": i,
                        "db_id": db_id,
                        "prompt_strategy": strategy,
                    },
                )
                total_ms = int((time.perf_counter() - t0) * 1000)
                svc.close()

                repair_used = int(detail.get("repair_rounds_used", 0))
                pred_sql_round0 = detail.get("sql_round0")

                pred_final_has_error = (not pred_df_final.empty) and ("error" in pred_df_final.columns)
                pred_err_type_final = normalize_sqlite_error(pred_df_final["error"].iloc[0]) if pred_final_has_error else None

                ex_final_success = not pred_final_has_error
                rm_final_success = result_match(
                    pred_df_final, gold_df, max_perm_cols=self.cfg.rm_max_perm_cols
                ) if self.cfg.compare_results else None

                pred_sql_norm = _normalize_sql(pred_sql_final)
                gold_sql_norm = _normalize_sql(gold_sql)
                em_final = (pred_sql_norm == gold_sql_norm) if self.cfg.compare_exact_sql else None

                row = {
                    "run_id": self.run_id,
                    "example_index": i,
                    "db_id": db_id,
                    "strategy": strategy,

                    "question": question,
                    "gold_sql": gold_sql,
                    "pred_sql_round0": pred_sql_round0,
                    "pred_sql_final": pred_sql_final,

                    "gold_exec_success": (not gold_has_error),
                    "gold_error_type": gold_err_type,
                    "gold_exec_ms": gold_exec_ms,

                    "pred_exec_success_final": ex_final_success,
                    "pred_error_type_final": pred_err_type_final,
                    "result_match_final": rm_final_success,
                    "exact_match_final": em_final,

                    "repair_rounds_used": repair_used,
                    "total_ms": total_ms,
                }

                rows.append(row)
                self._append_jsonl(row)

        df = pd.DataFrame(rows)
        summary = self._compute_summary(df)
        summary.to_csv(self.summary_csv_path, index=False)

        print(f"[Eval] wrote JSONL: {self.jsonl_path}")
        print(f"[Eval] wrote summary: {self.summary_csv_path}")

        return df

    def _compute_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame([{"note": "No rows produced. Check DB paths / allowed_db_ids / skip_gold_exec_errors."}])

        def rate(series: pd.Series) -> float:
            if series is None or series.empty:
                return 0.0
            s = series.dropna()
            return float(s.mean()) if len(s) else 0.0

        grouped = df.groupby("strategy", dropna=False)
        out: List[Dict[str, Any]] = []

        for strat, g in grouped:
            out.append(
                {
                    "strategy": strat,
                    "n": int(len(g)),

                    "execution_accuracy_final": rate(g["pred_exec_success_final"]),
                    "result_match_rate_final": rate(g["result_match_final"]),
                    "exact_match_rate_final": rate(g["exact_match_final"]) if "exact_match_final" in g else None,

                    "avg_repair_rounds_used": float(g["repair_rounds_used"].mean()),
                    "avg_total_ms": float(g["total_ms"].mean()),

                    "error_no_such_table_final": int((g["pred_error_type_final"] == "no such table").sum()),
                    "error_no_such_column_final": int((g["pred_error_type_final"] == "no such column").sum()),
                }
            )

        return pd.DataFrame(out).sort_values(by="result_match_rate_final", ascending=False)
