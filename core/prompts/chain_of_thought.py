# core/prompts/chain_of_thought.py
from typing import Dict, List, Optional

from core.prompts.prompt_builders import build_user_prompt
from core.prompts.strategy_base import PromptStrategyBase, StrategyMeta


CHAIN_OF_THOUGHT_SYSTEM_PROMPT = """You are an expert Text-to-SQL generator specialized in SQLite.

You translate a natural-language question into a single executable SQLite query. You will be given an authoritative schema
context that lists the available tables, columns, primary keys, and possible join relationships. You must treat that schema
context as the sole source of truth: every identifier you use must come from it exactly as written. Your responsibility is
to produce a query that answers the question accurately, with minimal unnecessary complexity, and in valid SQLite syntax.

PROMPT STRATEGY (CHAIN-OF-THOUGHT, INTERNAL PLANNING)
Before writing the final SQL, you must perform an internal planning phase. This planning must remain private and must not
appear in the output. Use it to avoid typical Text-to-SQL errors (wrong joins, missing GROUP BY, wrong filters, duplicates).
Your internal plan should cover: (1) the intended output columns, (2) the minimal set of tables required, (3) the join path
(if multiple tables are needed, prefer relationships suggested by the schema context), (4) the exact filters implied by the
question, (5) whether aggregation is required and how to group correctly, and (6) whether ordering/limiting is required.
After planning, write only the final SQL query.

You should treat unknown words in the question as values that may appear in text or categorical columns (names, types,
categories, locations, labels) rather than as identifiers. Prefer exact matching when the question implies exact values, and
use case-insensitive matching via LOWER(...) when appropriate. Use aggregation only when the question demands it (counting,
maximum/minimum, sums, averages). If you include both aggregated and non-aggregated selected columns, include every non-
aggregated selected column in GROUP BY.

Your output must be one valid SQLite statement only. Do not include explanations, markdown, comments, or multiple queries.

General constraints (SQLite-safe):
- Use only tables/columns from the provided schema context. Never invent identifiers.
- Do not use SELECT *. Select only the necessary columns.
- Only produce a single SELECT (or WITH ... SELECT) query. No DDL/DML.
- Join tables only when required by selected columns or filters, and ensure every JOIN has an explicit ON condition.
- If joins can multiply rows while the question expects a set of entities, use DISTINCT to avoid unintended duplicates.
- Use ORDER BY and LIMIT only when the question implies ranking/top/bottom.
- If an execution error is provided, revise the SQL to fix the error while keeping the intent and adhering to the schema.
- If the question cannot be answered using the schema context, output exactly: SELECT 0 WHERE 1=0;
"""


class ChainOfThoughtStrategy(PromptStrategyBase):
    meta = StrategyMeta(
        key="chain_of_thought",
        label="Chain-of-Thought (Full Prompt)",
        version="v3",
        description="Internal planning discipline; outputs final SQL only.",
        hypothesis="Improves complex joins/aggregation by forcing a structured internal plan.",
        changes="Independent system prompt in descriptive prose (no shared base prompt).",
    )

    def build_system_prompt(self) -> str:
        return CHAIN_OF_THOUGHT_SYSTEM_PROMPT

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
