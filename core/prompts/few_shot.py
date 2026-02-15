# core/prompts/few_shot.py
from typing import Dict, List, Optional, Tuple

from core.prompts.prompt_builders import build_user_prompt
from core.prompts.strategy_base import PromptStrategyBase, StrategyMeta

# ---------------------------------------------------------------------
# Few-shot examples
# These are intentionally "toy-domain" demonstrations.
# They are NOT meant to match the target database schemas.
# They exist only to teach general SQL patterns (joins, grouping, sorting, distinct).
# ---------------------------------------------------------------------
FEW_SHOT_EXAMPLES: List[Tuple[str, str]] = [
    (
        "List the names of customers who placed at least one order.",
        """SELECT DISTINCT T1.customer_name
FROM customers AS T1
JOIN orders AS T2 ON T1.customer_id = T2.customer_id;""",
    ),
    (
        "How many orders were placed in 2021?",
        """SELECT COUNT(*) AS order_count
FROM orders AS T1
WHERE T1.order_date >= '2021-01-01'
  AND T1.order_date < '2022-01-01';""",
    ),
    (
        "Which product has the highest average review rating?",
        """SELECT T1.product_name, AVG(T2.rating) AS avg_rating
FROM products AS T1
JOIN reviews AS T2 ON T1.product_id = T2.product_id
GROUP BY T1.product_id, T1.product_name
ORDER BY AVG(T2.rating) DESC
LIMIT 1;""",
    ),
    (
        "For each department, how many employees does it have? Return department name and the count.",
        """SELECT T1.department_name, COUNT(*) AS employee_count
FROM departments AS T1
JOIN employees AS T2 ON T1.department_id = T2.department_id
GROUP BY T1.department_id, T1.department_name
ORDER BY COUNT(*) DESC;""",
    ),
    (
        "Find the names of employees who earn more than the average salary in their department.",
        """SELECT T1.employee_name
FROM employees AS T1
JOIN departments AS T2 ON T1.department_id = T2.department_id
WHERE T1.salary > (
    SELECT AVG(T3.salary)
    FROM employees AS T3
    WHERE T3.department_id = T1.department_id
);""",
    ),
    (
        "Which supplier provides the most distinct products? Return supplier name and number of distinct products.",
        """SELECT T1.supplier_name, COUNT(DISTINCT T2.product_id) AS num_products
FROM suppliers AS T1
JOIN products AS T2 ON T1.supplier_id = T2.supplier_id
GROUP BY T1.supplier_id, T1.supplier_name
ORDER BY COUNT(DISTINCT T2.product_id) DESC
LIMIT 1;""",
    ),
]


class FewShotStrategy(PromptStrategyBase):
    meta = StrategyMeta(
        key="few_shot",
        label="Few-Shot Prompting",
        version="v2",
        description=(
            "Uses cross-domain toy examples to teach general SQL patterns (JOIN, GROUP BY, DISTINCT, ORDER BY, subqueries). "
            "Examples are not schema-matched and must not be copied verbatim."
        ),
        hypothesis=(
            "Improves structural SQL correctness by priming the model with canonical patterns, "
            "while still forcing strict schema adherence via the provided schema context."
        ),
        changes=(
            "Replaced Spider-like examples with toy-domain examples and added explicit anti-copy rules to avoid schema leakage."
        ),
    )

    def build_system_prompt(self) -> str:
        return (
            "You are a professional Text-to-SQL system for SQLite.\n"
            "You convert natural-language questions into a single executable SQLite query.\n\n"
            "Few-shot mode:\n"
            "You will see a few small, cross-domain examples. These examples teach ONLY general SQL patterns and style.\n"
            "They do NOT match the target database schema.\n\n"
            "Critical rules (must follow):\n"
            "1) The SCHEMA CONTEXT is authoritative. Use ONLY tables/columns from the schema context for the final query.\n"
            "2) Do NOT copy table/column names from the examples unless they also appear in the schema context.\n"
            "3) Output exactly ONE SQLite statement. SQL only. No markdown, no explanations.\n"
            "4) Do not use SELECT *. Select only the necessary columns.\n"
            "5) Join only when needed; prefer joins that follow provided foreign-key hints.\n"
        )

    def build_messages(
        self,
        user_query: str,
        schema_context: str,
        execution_error: Optional[str] = None,
        previous_error: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = [{"role": "system", "content": self.build_system_prompt()}]

        # Demonstrations
        for q, sql in FEW_SHOT_EXAMPLES:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Example (toy-domain, not the target schema).\n"
                        f"Question: \"{q}\"\n"
                        "Return SQL only."
                    ),
                }
            )
            messages.append({"role": "assistant", "content": sql})

        # Actual task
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
