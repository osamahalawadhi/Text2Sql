# core/sql_generator.py
import os
from typing import List, Dict, Tuple, Optional

from dotenv import load_dotenv
from openai import OpenAI

from core.prompts.registry import get_strategy, supported_strategy_keys, strategy_labels

load_dotenv()


class SQLGenerator:
    """
    Wraps the LLM calls.
    - generate_sql(): main generation using the selected PromptStrategy (system+user prompt)
    - verify_sql(): optional second-pass verifier (used by CoT Draft→Verify pipeline)
    """

    def __init__(self, api_key: str | None = None, prompt_strategy: str | None = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found")

        self.client = OpenAI(api_key=self.api_key)

        # Keep model configurable via env if you want
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.temperature = float(os.getenv("OPENAI_TEMPERATURE", "0.0"))

        raw = (prompt_strategy or os.getenv("APP_PROMPT_STRATEGY", "zero_shot"))
        self._strategy_key = (raw or "zero_shot").strip().lower().replace("-", "_")
        self.strategy = get_strategy(self._strategy_key)


    @property
    def strategy_key(self) -> str:
        return self._strategy_key

    @classmethod
    def supported_strategies(cls) -> Tuple[str, ...]:
        return supported_strategy_keys()

    @classmethod
    def strategy_label(cls, strategy: str) -> str:
        labels = strategy_labels()
        return labels.get(strategy, labels.get("zero_shot", strategy))

    def set_prompt_strategy(self, strategy: str) -> None:
        self._strategy_key = (strategy or "zero_shot").strip().lower().replace("-", "_")
        self.strategy = get_strategy(self._strategy_key)

    def generate_sql(
        self,
        user_query: str,
        schema_context: str,
        execution_error: Optional[str] = None,
        max_retries: int = 2,
    ) -> str:
        """
        Single-pass SQL generation using the selected prompt strategy.
        """
        last_error: Optional[str] = None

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
                    raise RuntimeError(f"SQL generation failed after {max_retries} retries: {last_error}")

        # unreachable
        return "SELECT 0 WHERE 1=0;"

    def generate_sql_draft(
        self,
        user_query: str,
        schema_context: str,
    ) -> str:
        """
        Draft generation (Phase 1). By default the same as generate_sql().
        """
        return self.generate_sql(user_query=user_query, schema_context=schema_context)

    def verify_sql(
        self,
        user_query: str,
        schema_context: str,
        draft_sql: str,
        execution_error: Optional[str] = None,
    ) -> str:
        """
        Second-pass verification (Phase 2).
        Produces corrected SQL ONLY (single statement).
        """

        verifier_system = (
            "You are a strict SQLite SQL verifier and corrector.\n"
            "You will receive:\n"
            "- an authoritative schema context (tables/columns/keys/join hints)\n"
            "- a natural-language question\n"
            "- a draft SQL query\n"
            "Your task:\n"
            "Return a SINGLE corrected SQLite SQL statement that answers the question.\n\n"
            "Hard constraints:\n"
            "- Use ONLY identifiers from the schema context (exact spelling).\n"
            "- One statement only (SELECT or WITH...SELECT). SQL only.\n"
            "- No markdown, no comments, no explanations.\n"
            "- Do not use SELECT *.\n"
            "- Fix common issues: wrong table/column names, missing joins, wrong GROUP BY, wrong filters,\n"
            "  unintended duplicates from joins (use DISTINCT when listing entities).\n"
            "- If not answerable from schema, output exactly: SELECT 0 WHERE 1=0;\n"
        )

        user_parts = [
            "====================\nSCHEMA CONTEXT\n====================\n" + schema_context,
            "====================\nQUESTION\n====================\n" + f"\"{user_query}\"",
            "====================\nDRAFT SQL\n====================\n" + draft_sql.strip(),
        ]
        if execution_error:
            user_parts.append(
                "====================\nEXECUTION ERROR\n====================\n"
                + execution_error.strip()
            )
        user_parts.append(
            "====================\nFINAL OUTPUT\n====================\nReturn ONLY the corrected SQL (single statement)."
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": verifier_system},
                {"role": "user", "content": "\n\n".join(user_parts)},
            ],
            temperature=0.0,  # verifier should be deterministic
            max_tokens=600,
        )

        sql_query = (response.choices[0].message.content or "").strip()
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()

        return sql_query if sql_query else draft_sql
