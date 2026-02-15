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

    # CoT Draft→Verify toggle (keeps experiment controlled)
    enable_cot_verify: bool = True

    schema_config: SchemaContextConfig = SchemaContextConfig(
        include_foreign_keys=True,
        include_heuristic_joins=True,
        max_heuristic_hints=30,
        min_fk_hints_to_disable_heuristics=1,
    )


class Text2SQLService:
    """
    DB-agnostic service:
    - schema context building
    - SQL generation
    - optional CoT Draft→Verify (2 LLM calls)
    - execution + repair loop
    - JSONL logging
    """

    def __init__(self, db_path: str, prompt_strategy: str, config: ServiceConfig | None = None):
        self.db_path = os.path.abspath(db_path)
        self.config = config or ServiceConfig()

        self.schema_builder = SchemaContextBuilder(self.config.schema_config)
        self.schema_context = self.schema_builder.build(self.db_path)

        self.db = DatabaseManager(self.db_path)
        self.generator = SQLGenerator(prompt_strategy=prompt_strategy)

        self.log_path = os.path.abspath(self.config.log_path)
        log_dir = os.path.dirname(self.log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

    def close(self) -> None:
        try:
            self.db.close()
        except Exception:
            pass

    def set_strategy(self, strategy: str) -> None:
        self.generator.set_prompt_strategy(strategy)

    def rebuild_schema_context(self) -> None:
        self.schema_context = self.schema_builder.build(self.db_path)

    def _append_log(self, row: Dict[str, Any]) -> None:
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def ask_with_repair(
        self, question: str, run_metadata: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, pd.DataFrame]:
        final_sql, final_df, _detail = self.ask_with_repair_detailed(question, run_metadata=run_metadata)
        return final_sql, final_df

    def ask_with_repair_detailed(
        self, question: str, run_metadata: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, pd.DataFrame, Dict[str, Any]]:
        metadata = run_metadata or {}
        t0_total = time.perf_counter()

        # -------------------------
        # Round 0: Draft (+ optional Verify for CoT) -> Execute
        # -------------------------
        t0 = time.perf_counter()

        sql_draft = self.generator.generate_sql_draft(question, self.schema_context)
        sql_round0 = sql_draft
        verify_used = False

        if self.config.enable_cot_verify and self.generator.strategy_key == "chain_of_thought":
            sql_round0 = self.generator.verify_sql(
                user_query=question,
                schema_context=self.schema_context,
                draft_sql=sql_draft,
            )
            verify_used = True

        df_round0 = self.db.execute_query(sql_round0)
        time_ms_round0 = int((time.perf_counter() - t0) * 1000)

        round0_has_error = (not df_round0.empty) and ("error" in df_round0.columns)
        round0_error_msg = str(df_round0["error"].iloc[0]) if round0_has_error else None

        self._append_log(
            {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "mode": "draft_verify_repair",
                "repair_round": 0,
                "verify_used": verify_used,
                "question": question,
                "sql_draft": sql_draft,
                "sql": sql_round0,
                "error": round0_error_msg,
                **metadata,
            }
        )

        if not round0_has_error:
            total_ms = int((time.perf_counter() - t0_total) * 1000)
            detail = {
                "verify_used": verify_used,
                "repair_rounds_used": 0,
                "sql_draft": sql_draft,
                "sql_round0": sql_round0,
                "round0_df_error": False,
                "round0_error_message": None,
                "final_df_error": False,
                "final_error_message": None,
                "time_ms_round0": time_ms_round0,
                "time_ms_total": total_ms,
                "df_round0": df_round0,
            }
            return sql_round0, df_round0, detail

        # -------------------------
        # Repair loop
        # -------------------------
        repairs = 0
        sql_final = sql_round0
        df_final = df_round0

        while repairs < self.config.repair_rounds and (not df_final.empty) and ("error" in df_final.columns):
            raw_err = str(df_final["error"].iloc[0])
            enriched_err = enrich_execution_error(raw_err, self.schema_context)

            # generate repaired SQL (single call)
            sql_final = self.generator.generate_sql(
                question,
                self.schema_context,
                execution_error=enriched_err,
                max_retries=0,
            )

            # optional: for CoT, verify repaired SQL too (keeps method consistent)
            if self.config.enable_cot_verify and self.generator.strategy_key == "chain_of_thought":
                sql_final = self.generator.verify_sql(
                    user_query=question,
                    schema_context=self.schema_context,
                    draft_sql=sql_final,
                    execution_error=enriched_err,
                )

            df_final = self.db.execute_query(sql_final)
            repairs += 1

            round_err_msg = (
                str(df_final["error"].iloc[0]) if (not df_final.empty) and ("error" in df_final.columns) else None
            )

            self._append_log(
                {
                    "ts": datetime.now().isoformat(timespec="seconds"),
                    "mode": "draft_verify_repair",
                    "repair_round": repairs,
                    "verify_used": (self.config.enable_cot_verify and self.generator.strategy_key == "chain_of_thought"),
                    "question": question,
                    "sql": sql_final,
                    "error": round_err_msg,
                    **metadata,
                }
            )

        total_ms = int((time.perf_counter() - t0_total) * 1000)
        final_has_error = (not df_final.empty) and ("error" in df_final.columns)
        final_error_msg = str(df_final["error"].iloc[0]) if final_has_error else None

        detail = {
            "verify_used": verify_used,
            "repair_rounds_used": repairs,
            "sql_draft": sql_draft,
            "sql_round0": sql_round0,
            "round0_df_error": True,
            "round0_error_message": round0_error_msg,
            "final_df_error": final_has_error,
            "final_error_message": final_error_msg,
            "time_ms_round0": time_ms_round0,
            "time_ms_total": total_ms,
            "df_round0": df_round0,
        }
        return sql_final, df_final, detail
