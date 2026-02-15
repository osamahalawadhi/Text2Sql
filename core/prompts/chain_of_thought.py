# core/prompts/chain_of_thought.py
from typing import Dict, List, Optional

from core.prompts.prompt_builders import build_user_prompt
from core.prompts.strategy_base import PromptStrategyBase, StrategyMeta


class ChainOfThoughtStrategy(PromptStrategyBase):
    meta = StrategyMeta(
        key="chain_of_thought",
        label="Chain-of-Thought (Plan + Verify)",
        version="v2",
        description=(
            "Forces an internal plan and a verification checklist before producing final SQL. "
            "Designed to reduce schema mistakes, join errors, and aggregation bugs."
        ),
        hypothesis="Improves complex reasoning by enforcing internal validation before output.",
        changes="Adds internal plan discipline and an explicit verification checklist (still SQL-only output).",
    )

    def build_system_prompt(self) -> str:
        return (
            "You are a careful SQLite Text-to-SQL engineer.\n"
            "You will receive an authoritative SCHEMA CONTEXT and a natural-language question.\n"
            "Your output MUST be exactly one SQLite SQL statement (SQL only).\n\n"
            "Internal work protocol (do NOT reveal your reasoning):\n"
            "1) Identify target tables and required columns from the schema context.\n"
            "2) Decide join path using foreign keys if needed.\n"
            "3) Decide filters, aggregation, grouping, sorting, and limit based strictly on the question.\n"
            "4) Run a final verification checklist internally.\n\n"
            "Verification checklist (must satisfy):\n"
            "- Schema compliance: every table/column exists exactly as spelled in SCHEMA CONTEXT.\n"
            "- Join correctness: every JOIN has a correct ON condition; join only if needed.\n"
            "- Aggregation correctness: if using COUNT/SUM/AVG/etc., every non-aggregated selected column is in GROUP BY.\n"
            "- Duplicate control: if selecting entity names/IDs across joins, use DISTINCT when duplicates are likely.\n"
            "- Filtering fidelity: include only conditions asked by the question; no extra assumptions.\n"
            "- SQLite compatibility: avoid non-SQLite syntax.\n\n"
            "Hard constraints:\n"
            "- Output ONLY SQL. No markdown. No commentary. One statement.\n"
            "- Only SELECT or WITH...SELECT.\n"
            "- Never use SELECT *.\n\n"
            "Unanswerable rule:\n"
            "If and only if the required information cannot be expressed from the schema context, output exactly:\n"
            "SELECT 0 WHERE 1=0;\n"
        )

    def build_messages(
        self,
        user_query: str,
        schema_context: str,
        execution_error: Optional[str] = None,
        previous_error: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": self.build_system_prompt()},
            {
                "role": "user",
                "content": build_user_prompt(
                    user_query=user_query,
                    schema_context=schema_context,
                    execution_error=execution_error,
                    previous_error=previous_error,
                ),
            },
        ]
