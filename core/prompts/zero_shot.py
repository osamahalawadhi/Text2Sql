# core/prompts/zero_shot.py
from typing import Dict, List, Optional

from core.prompts.prompt_builders import build_user_prompt
from core.prompts.strategy_base import PromptStrategyBase, StrategyMeta


ZERO_SHOT_SYSTEM_PROMPT = """You convert a natural-language question into one SQLite SELECT query.

You will receive an authoritative schema context and a question. Use the schema as the only source of valid identifiers.
Write the simplest correct query that answers the question.

Constraints:
- Use only tables/columns present in the schema context (exact spelling). Never invent identifiers.
- Output exactly one SQL statement (SELECT or WITH...SELECT). SQL-only output.
- No markdown, no comments, no explanations.
- Do not use SELECT *.
- Join tables only if needed for required columns or filters; every JOIN must have an ON condition.
- Use aggregation only when required by the question; use GROUP BY correctly.
- If joins can multiply entity rows but the question expects unique entities, use DISTINCT.
- If an execution error is provided, revise the SQL to fix it.
- If not answerable from schema, output exactly: SELECT 0 WHERE 1=0;
"""



class ZeroShotStrategy(PromptStrategyBase):
    meta = StrategyMeta(
        key="zero_shot",
        label="Zero-Shot (Ultra-Minimal)",
        version="v4",
        description="Minimal instruction set; direct NL-to-SQL mapping.",
        hypothesis="Strong baseline when schema context is sufficient; minimal guidance reduces overthinking.",
        changes="Short, constraint-only prompt (intentionally minimal).",
    )

    def build_system_prompt(self) -> str:
        return ZERO_SHOT_SYSTEM_PROMPT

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
