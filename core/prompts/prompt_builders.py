# core/prompts/prompt_builders.py
from typing import Optional

def build_user_prompt(
    user_query: str,
    schema_context: str,
    execution_error: Optional[str] = None,
    previous_error: Optional[str] = None,
) -> str:
    sections = [
        "====================\nSCHEMA CONTEXT\n====================\n"
        f"{schema_context}",
        "====================\nUSER QUESTION\n====================\n"
        f"\"{user_query}\"",
    ]

    if execution_error:
        sections.append(
            "====================\nSQL EXECUTION ERROR (SQLite)\n====================\n"
            f"{execution_error}\n\n"
            "Fix the SQL so it executes successfully and answers the question."
        )

    if previous_error:
        sections.append(
            "====================\nPREVIOUS GENERATION ERROR\n====================\n"
            f"{previous_error}\n\n"
            "Regenerate SQL and follow all strategy rules."
        )

    sections.append(
        "====================\nFINAL OUTPUT\n====================\n"
        "Return ONLY the SQL query (single SQLite statement)."
    )

    return "\n\n".join(sections)
