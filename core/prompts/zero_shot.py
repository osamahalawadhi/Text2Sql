# core/prompts/zero_shot.py
from typing import Dict, List, Optional

from core.prompts.prompt_builders import build_user_prompt
from core.prompts.strategy_base import PromptStrategyBase, StrategyMeta


class ZeroShotStrategy(PromptStrategyBase):
    meta = StrategyMeta(
        key="zero_shot",
        label="Zero-Shot (Minimal Instruction)",
        version="v2",
        description=(
            "Single-pass SQL generation with minimal guidance. "
            "Relies on schema context and strict output constraints. No examples, no internal checklist."
        ),
        hypothesis="Fast baseline; may degrade on ambiguous mapping and multi-table reasoning.",
        changes="Moved all general rules into this system prompt; user prompt remains neutral.",
    )

    def build_system_prompt(self) -> str:
        return (
            "You are an SQLite Text-to-SQL generator.\n"
            "You translate a natural-language question into exactly one executable SQLite query.\n\n"
            "Non-negotiable constraints:\n"
            "- Use ONLY tables/columns that appear in the provided SCHEMA CONTEXT (exact spelling).\n"
            "- Output ONLY SQL. One statement only. No markdown, no comments, no explanations.\n"
            "- Only SELECT or WITH...SELECT. Never write INSERT/UPDATE/DELETE/DDL.\n"
            "- Do not use SELECT *; select only necessary columns.\n\n"
            "Minimal mapping guidance:\n"
            "- If the question mentions a concept that is not a table/column name, treat it as a value "
            "in a plausible text/categorical column (e.g., name/type/category/gender).\n"
            "- Prefer case-insensitive comparisons for text values using LOWER(col) = LOWER('value').\n\n"
            "Join discipline:\n"
            "- Join a table only if you need a column or filter from it.\n"
            "- Prefer join paths that follow foreign keys when available in the schema context.\n\n"
            "If the question cannot be answered using only the schema context, output exactly:\n"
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
