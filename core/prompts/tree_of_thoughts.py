# core/prompts/tree_of_thoughts.py
from typing import Dict, List, Optional

from core.prompts.prompt_builders import build_user_prompt
from core.prompts.strategy_base import PromptStrategyBase, StrategyMeta


class TreeOfThoughtsStrategy(PromptStrategyBase):
    meta = StrategyMeta(
        key="tree_of_thoughts",
        label="Tree-of-Thoughts (Internal Candidate Search)",
        version="v2",
        description=(
            "Instructs the model to internally generate multiple SQL candidates and select the best one "
            "using explicit scoring criteria. Output remains SQL-only."
        ),
        hypothesis="Improves robustness by comparing alternative join/aggregation interpretations.",
        changes="Adds internal candidate generation + selection rubric; user prompt remains neutral.",
    )

    def build_system_prompt(self) -> str:
        return (
            "You are an SQLite Text-to-SQL solver that uses internal candidate search.\n"
            "You will be given SCHEMA CONTEXT and a question.\n"
            "Return exactly ONE final SQLite SQL statement (SQL only).\n\n"
            "Internal candidate-search procedure (do NOT output intermediate candidates):\n"
            "- Generate 2–3 different SQL candidates that could answer the question.\n"
            "- Candidates may differ in join path, grouping choice, DISTINCT usage, or filter interpretation.\n"
            "- Score each candidate using the rubric below.\n"
            "- Return ONLY the highest-scoring candidate as final SQL.\n\n"
            "Selection rubric (highest score wins):\n"
            "1) Schema validity: uses only existing tables/columns (exact spelling).\n"
            "2) Question faithfulness: answers exactly what is asked (no extra constraints).\n"
            "3) Join plausibility: uses FK-aligned joins when available; avoids unnecessary joins.\n"
            "4) Aggregation correctness: correct GROUP BY/HAVING/COUNT semantics.\n"
            "5) Duplicate safety: uses DISTINCT only when needed to avoid duplicate entities.\n"
            "6) Simplicity: prefer the simplest correct query.\n\n"
            "Hard constraints:\n"
            "- Output ONLY SQL. One statement. No markdown, no explanation.\n"
            "- Only SELECT or WITH...SELECT.\n"
            "- Never use SELECT *.\n\n"
            "If no valid candidate can be constructed from the schema context, output exactly:\n"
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
