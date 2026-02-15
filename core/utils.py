# core/utils.py
from __future__ import annotations

import re
from typing import Optional

from core.schema_context import SchemaContextBuilder, SchemaContextConfig


# ---------------------------------------------------------------------
# Schema context (backward compatible wrapper)
# ---------------------------------------------------------------------
def build_schema_context_from_sqlite(db_path: str) -> str:
    """
    DEPRECATED: Use SchemaContextBuilder directly.

    This function remains for backward compatibility and delegates to SchemaContextBuilder
    so schema context generation stays consistent across the project.
    """
    builder = SchemaContextBuilder(
        SchemaContextConfig(
            include_foreign_keys=True,
            include_heuristic_joins=True,
            max_heuristic_hints=30,
            min_fk_hints_to_disable_heuristics=1,
        )
    )
    return builder.build(db_path)


# ---------------------------------------------------------------------
# Execution error enrichment (used by repair loop)
# ---------------------------------------------------------------------
_SQLITE_NO_SUCH_TABLE_RE = re.compile(r"no such table:\s*([^\s]+)", re.IGNORECASE)
_SQLITE_NO_SUCH_COLUMN_RE = re.compile(r"no such column:\s*([^\s]+)", re.IGNORECASE)


def enrich_execution_error(raw_error: str, schema_context: str) -> str:
    """
    Turns a raw SQLite execution error into a more helpful prompt snippet,
    while keeping it database-agnostic and reproducible.
    """
    raw_error = (raw_error or "").strip()

    table_match = _SQLITE_NO_SUCH_TABLE_RE.search(raw_error)
    col_match = _SQLITE_NO_SUCH_COLUMN_RE.search(raw_error)

    extra = []
    if table_match:
        extra.append(
            f"- The query referenced a table named '{table_match.group(1)}' which does not exist in the schema."
        )
    if col_match:
        extra.append(
            f"- The query referenced a column named '{col_match.group(1)}' which does not exist in the schema."
        )

    # keep it short; schema_context can be long and is already provided separately
    guidance = (
        "Repair guidance:\n"
        "- Use ONLY tables/columns from the schema context.\n"
        "- Prefer joins that follow FOREIGN KEYS (JOIN HINTS) when available.\n"
        "- Return ONLY SQL.\n"
    )

    if extra:
        guidance += "\n".join(extra) + "\n"

    return (
        "The previous SQL failed to execute in SQLite.\n\n"
        f"SQLite error:\n{raw_error}\n\n"
        f"{guidance}"
    )


# ---------------------------------------------------------------------
# Optional helper: normalize an error message (useful for analysis)
# ---------------------------------------------------------------------
def normalize_sqlite_error(raw_error: Optional[str]) -> Optional[str]:
    """
    Normalizes frequent SQLite errors to reduce noise in logs/analysis.
    """
    if not raw_error:
        return raw_error

    e = raw_error.strip()

    # normalize "no such table: X"
    m = _SQLITE_NO_SUCH_TABLE_RE.search(e)
    if m:
        return "no such table"

    # normalize "no such column: X"
    m = _SQLITE_NO_SUCH_COLUMN_RE.search(e)
    if m:
        return "no such column"

    # normalize generic syntax errors
    if "syntax error" in e.lower():
        return "syntax error"

    return e
