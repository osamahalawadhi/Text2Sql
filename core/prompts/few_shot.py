# core/prompts/few_shot.py
from typing import Dict, List, Optional, Tuple

from core.prompts.prompt_builders import build_user_prompt
from core.prompts.strategy_base import PromptStrategyBase, StrategyMeta


FEW_SHOT_SYSTEM_PROMPT = """You are a SQLite Text-to-SQL model that improves by learning query patterns from demonstrations.

You will be given:
- Demonstration examples that illustrate SQL patterns (joins, grouping, ordering, limits, DISTINCT).
- An authoritative schema context for the current database (tables, columns, keys, join hints).
- A natural-language user question.

Important:
The demonstrations are cross-domain and may resemble real-world schemas. They are provided ONLY to teach SQL structure and
style. You must NOT copy any table or column names from the demonstrations unless they also appear in the provided schema
context for the current task. When answering the real question, you must use ONLY identifiers found in the schema context.

Output requirements:
- Output exactly one SQLite SQL statement (SELECT or WITH...SELECT).
- Output SQL only: no explanations, no markdown, no comments.
- Do not use SELECT *.
- If joins can multiply entity rows while the question expects a unique list of entities, use DISTINCT unless duplicates are
  explicitly requested.
- If the question cannot be answered using the schema context, output exactly: SELECT 0 WHERE 1=0;
"""


# Demonstrations are intentionally generic and cross-domain.
# Names are examples of SQL SHAPE, not identifiers to reuse.
FEW_SHOT_EXAMPLES: List[Tuple[str, str]] = [
    (
        "Find the maximum weight for each type of pet. List the maximum weight and pet type.",
        """SELECT max(weight) ,  petType 
FROM pets GROUP BY petType""",
    ),
    (
        "How many employees work in each department?",
        """SELECT T1.CountryName 
FROM COUNTRIES AS T1 
JOIN CONTINENTS AS T2 ON T1.Continent  =  T2.ContId 
JOIN CAR_MAKERS AS T3 ON T1.CountryId  =  T3.Country 
WHERE T2.Continent  =  'europe' 
GROUP BY T1.CountryName 
HAVING count(*)  >=  3;""",
    ),
    (
        "Which customer has the highest total order amount?",
        """SELECT T1.City 
FROM AIRPORTS AS T1 
JOIN FLIGHTS AS T2 ON T1.AirportCode  =  T2.DestAirport 
GROUP BY T1.City 
ORDER BY count(*) DESC 
LIMIT 1""",
    ),
    (
        "What are the names of all the countries that became independent after 1950?",
        """SELECT Name 
FROM country 
WHERE IndepYear  >  1950""",
    ),
]


class FewShotStrategy(PromptStrategyBase):
    meta = StrategyMeta(
        key="few_shot",
        label="Few-Shot (Pattern Transfer)",
        version="v5",
        description="Uses cross-domain demonstrations to transfer SQL patterns to the current schema.",
        hypothesis="Improves SQL shape (JOIN/GROUP BY/ORDER BY/LIMIT/DISTINCT) via pattern imitation.",
        changes="No toy-schema claim; strict identifier isolation: only use schema-context identifiers.",
    )

    def build_system_prompt(self) -> str:
        return FEW_SHOT_SYSTEM_PROMPT

    def build_messages(
        self,
        user_query: str,
        schema_context: str,
        execution_error: Optional[str] = None,
        previous_error: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = [{"role": "system", "content": self.build_system_prompt()}]

        # Demonstrations (pattern only)
        for q, sql in FEW_SHOT_EXAMPLES:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "DEMONSTRATION (pattern only; do not copy identifiers unless they exist in the real schema):\n"
                        f'Question: "{q}"\n'
                        "Return SQL only."
                    ),
                }
            )
            messages.append({"role": "assistant", "content": sql})

        # Real task prompt (schema + question + optional error)
        messages.append(
            {
                "role": "user",
                "content": build_user_prompt(
                    user_query=user_query,
                    schema_context=schema_context,
                    execution_error=execution_error,
                    previous_error=previous_error,
                ),
            }
        )
        return messages