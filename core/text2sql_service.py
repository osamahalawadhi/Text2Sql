# core/text2sql_service.py
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from core.schema_context import SchemaContextBuilder, SchemaContextConfig
from core.database import DatabaseManager
from core.sql_generator import SQLGenerator
from core.utils import enrich_execution_error


@dataclass(frozen=True)
class ServiceConfig:
    repair_rounds: int = 2
    log_path: str = "results/app/app_logs.jsonl"
    schema_config: SchemaContextConfig = SchemaContextConfig(
        include_foreign_keys=True,
        include_heuristic_joins=True,
        max_heuristic_hints=30,
        min_fk_hints_to_disable_heuristics=1,
    )


class Text2SQLService:
    """
    Application-layer service:
    - Builds schema context (db-agnostic)
    - Generates SQL using a prompt strategy
    - Executes SQL read-only
    - Repair loop for execution errors
    - For chain_of_thought: Draft -> Verify -> Execute (code-level implementation)
    - Writes JSONL logs (for later evaluation)
    """

    def __init__(self, db_path: str, prompt_strategy: str, config: ServiceConfig | None = None):
        self.db_path = os.path.abspath(db_path)
        self.config = config or ServiceConfig()

        # Build schema context
        self.schema_builder = SchemaContextBuilder(self.config.schema_config)
        self.schema_context = self.schema_builder.build(self.db_path)

        # DB + generator
        self.db = DatabaseManager(self.db_path)
        self.generator = SQLGenerator(prompt_strategy=prompt_strategy)

        # Logs
        self.log_path = os.path.abspath(self.config.log_path)
        log_dir = os.path.dirname(self.log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

    def set_strategy(self, strategy: str) -> None:
        self.generator.set_prompt_strategy(strategy)

    def rebuild_schema_context(self) -> None:
        self.schema_context = self.schema_builder.build(self.db_path)

    def close(self) -> None:
        try:
            self.db.close()
        except Exception:
            pass

    def _append_log(self, row: Dict[str, Any]) -> None:
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def ask_with_repair(
        self,
        question: str,
        run_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, pd.DataFrame]:
        sql, df, _detail = self.ask_with_repair_detailed(question, run_metadata=run_metadata)
        return sql, df

    def ask_with_repair_detailed(
        self,
        question: str,
        run_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, pd.DataFrame, Dict[str, Any]]:
        """
        Returns:
          final_sql, final_df, detail
        detail includes draft vs final SQL and verifier usage for CoT.
        """
        metadata = run_metadata or {}
        t0_total = time.perf_counter()

        strategy_key = getattr(self.generator, "prompt_strategy_key", None)

        # -------------------------
        # Round 0: Draft generation
        # -------------------------
        t0 = time.perf_counter()
        sql_draft_round0 = self.generator.generate_sql(question, self.schema_context)

        # CoT verifier pass (only for chain_of_thought)
        used_cot_verifier = False
        sql_round0 = sql_draft_round0
        if strategy_key == "chain_of_thought" and hasattr(self.generator, "verify_sql"):
            sql_round0 = self.generator.verify_sql(
                draft_sql=sql_draft_round0,
                user_query=question,
                schema_context=self.schema_context,
                execution_error=None,
            )
            used_cot_verifier = True

        df_round0 = self.db.execute_query(sql_round0)
        time_ms_round0 = int((time.perf_counter() - t0) * 1000)

        round0_has_error = (not df_round0.empty) and ("error" in df_round0.columns)
        round0_error_msg = str(df_round0["error"].iloc[0]) if round0_has_error else None

        self._append_log(
            {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "mode": "repair_loop",
                "repair_round": 0,
                "question": question,
                "sql": sql_round0,
                "sql_draft": sql_draft_round0,
                "used_cot_verifier": used_cot_verifier,
                "error": round0_error_msg,
                "prompt_strategy": strategy_key,
                **metadata,
            }
        )

        # If ok already, finish
        if not round0_has_error:
            total_ms = int((time.perf_counter() - t0_total) * 1000)
            detail = {
                "repair_rounds_used": 0,
                "sql_round0": sql_round0,
                "sql_draft_round0": sql_draft_round0,
                "used_cot_verifier": used_cot_verifier,
                "round0_df_error": False,
                "round0_error_message": None,
                "final_df_error": False,
                "final_error_message": None,
                "time_ms_round0": time_ms_round0,
                "time_ms_total": total_ms,
            }
            return sql_round0, df_round0, detail

        # -------------------------
        # Repair loop (execution errors only)
        # -------------------------
        repairs = 0
        sql_final = sql_round0
        df_final = df_round0

        while repairs < self.config.repair_rounds and (not df_final.empty) and ("error" in df_final.columns):
            raw_err = str(df_final["error"].iloc[0])
            enriched_err = enrich_execution_error(raw_err, self.schema_context)

            repaired_draft = self.generator.generate_sql(
                question,
                self.schema_context,
                execution_error=enriched_err,
                max_retries=0,
            )

            repaired_sql = repaired_draft
            if strategy_key == "chain_of_thought" and hasattr(self.generator, "verify_sql"):
                repaired_sql = self.generator.verify_sql(
                    draft_sql=repaired_draft,
                    user_query=question,
                    schema_context=self.schema_context,
                    execution_error=enriched_err,
                )

            df_final = self.db.execute_query(repaired_sql)
            sql_final = repaired_sql
            repairs += 1

            round_err_msg = (
                str(df_final["error"].iloc[0])
                if (not df_final.empty) and ("error" in df_final.columns)
                else None
            )

            self._append_log(
                {
                    "ts": datetime.now().isoformat(timespec="seconds"),
                    "mode": "repair_loop",
                    "repair_round": repairs,
                    "question": question,
                    "sql": sql_final,
                    "sql_draft": repaired_draft,
                    "used_cot_verifier": (strategy_key == "chain_of_thought"),
                    "error": round_err_msg,
                    "prompt_strategy": strategy_key,
                    **metadata,
                }
            )

        total_ms = int((time.perf_counter() - t0_total) * 1000)
        final_has_error = (not df_final.empty) and ("error" in df_final.columns)
        final_error_msg = str(df_final["error"].iloc[0]) if final_has_error else None

        detail = {
            "repair_rounds_used": repairs,
            "sql_round0": sql_round0,
            "sql_draft_round0": sql_draft_round0,
            "used_cot_verifier": used_cot_verifier,
            "round0_df_error": True,
            "round0_error_message": round0_error_msg,
            "final_df_error": final_has_error,
            "final_error_message": final_error_msg,
            "time_ms_round0": time_ms_round0,
            "time_ms_total": total_ms,
        }

        return sql_final, df_final, detail
