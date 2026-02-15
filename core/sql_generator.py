# core/sql_generator.py
import os
from typing import Dict, List, Tuple

from dotenv import load_dotenv
from openai import OpenAI

from core.prompts.registry import get_strategy, supported_strategy_keys, strategy_labels

load_dotenv()


COT_VERIFIER_SYSTEM_PROMPT = """You are a strict SQLite SQL verifier.

You will receive:
- The authoritative schema context (tables/columns/join hints).
- The user question.
- A draft SQL query.
- Optionally an execution error.

Return ONE corrected SQLite SQL query that best answers the question.

Rules:
- Use ONLY identifiers present in the schema context (exact spelling).
- Output exactly one SQL statement (SELECT or WITH...SELECT).
- No markdown, no comments, no explanations.
- No SELECT *.
- Every JOIN must have an ON condition.
- Avoid unnecessary joins/tables; prefer the minimal correct query.
- If joins can multiply entity rows while the question expects unique entities, use DISTINCT.
- If aggregation is used, GROUP BY must include all non-aggregated selected columns.
- If not answerable from schema, output exactly: SELECT 0 WHERE 1=0;
"""


class SQLGenerator:
    def __init__(self, api_key: str | None = None, prompt_strategy: str | None = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found")

        self.client = OpenAI(api_key=self.api_key)

        # Model defaults
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.temperature = float(os.getenv("OPENAI_TEMPERATURE", "0.0"))

        self.prompt_strategy_key = (prompt_strategy or os.getenv("APP_PROMPT_STRATEGY", "zero_shot")).strip()
        self.prompt_strategy_key = self.prompt_strategy_key.lower().replace("-", "_")
        self.strategy = get_strategy(self.prompt_strategy_key)

    @classmethod
    def supported_strategies(cls) -> Tuple[str, ...]:
        return supported_strategy_keys()

    @classmethod
    def strategy_label(cls, strategy: str) -> str:
        return strategy_labels().get(strategy, strategy_labels().get("zero_shot", "zero_shot"))

    def set_prompt_strategy(self, strategy: str) -> None:
        self.prompt_strategy_key = (strategy or "zero_shot").strip().lower().replace("-", "_")
        self.strategy = get_strategy(self.prompt_strategy_key)

    def generate_sql(
        self,
        user_query: str,
        schema_context: str,
        execution_error: str | None = None,
        max_retries: int = 2,
    ) -> str:
        """
        Main generation call for all strategies (single-pass).
        Retries only on API/transport failures, not on SQL execution failures.
        """
        last_error: str | None = None

        for attempt in range(max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=self.strategy.build_messages(
                        user_query=user_query,
                        schema_context=schema_context,
                        execution_error=execution_error,
                        previous_error=last_error if attempt > 0 else None,
                    ),
                    temperature=self.temperature,
                    max_tokens=600,
                )

                sql_query = (response.choices[0].message.content or "").strip()
                sql_query = sql_query.replace("```sql", "").replace("```", "").strip()

                if not sql_query:
                    raise RuntimeError("Empty SQL response from model")

                return sql_query

            except Exception as e:
                last_error = str(e)
                if attempt == max_retries:
                    raise RuntimeError(f"SQL generation failed after {max_retries} retries: {last_error}") from e

        raise RuntimeError("Unreachable: generation loop ended unexpectedly")

    def verify_sql(
        self,
        draft_sql: str,
        user_query: str,
        schema_context: str,
        execution_error: str | None = None,
    ) -> str:
        """
        Second-pass verifier (used by chain_of_thought strategy):
        takes draft SQL and returns corrected SQL (SQL-only).
        """
        draft_sql = (draft_sql or "").strip()
        if not draft_sql:
            return draft_sql

        user_payload = (
            "====================\nSCHEMA CONTEXT\n====================\n"
            f"{schema_context}\n\n"
            "====================\nUSER QUESTION\n====================\n"
            f"\"{user_query}\"\n\n"
            "====================\nDRAFT SQL\n====================\n"
            f"{draft_sql}\n\n"
        )

        if execution_error:
            user_payload += (
                "====================\nEXECUTION ERROR (SQLite)\n====================\n"
                f"{execution_error}\n\n"
            )

        user_payload += (
            "====================\nFINAL OUTPUT\n====================\n"
            "Return ONLY the corrected SQL query."
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": COT_VERIFIER_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            temperature=0.0,
            max_tokens=600,
        )

        sql_query = (response.choices[0].message.content or "").strip()
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
        return sql_query or draft_sql
