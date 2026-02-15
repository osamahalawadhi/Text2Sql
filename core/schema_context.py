# core/schema_context.py
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import List, Tuple
import os


@dataclass(frozen=True)
class SchemaContextConfig:
    include_foreign_keys: bool = True
    include_heuristic_joins: bool = True
    max_heuristic_hints: int = 30
    min_fk_hints_to_disable_heuristics: int = 1


class SchemaContextBuilder:
    """
    Build a DB-agnostic schema context:
    - Tables + columns + PKs
    - FK-based join hints (PRAGMA foreign_key_list)
    - Optional: heuristic join hints (only general, no dataset-specific rules)
    """

    def __init__(self, config: SchemaContextConfig | None = None):
        self.config = config or SchemaContextConfig()

    def build(self, db_path: str) -> str:
        abs_path = os.path.abspath(db_path)
        normalized = abs_path.replace("\\", "/")
        ro_uri = f"file:{normalized}?mode=ro"
        con = sqlite3.connect(ro_uri, uri=True)
        try:
            cur = con.cursor()

            tables = cur.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
            tables = [t[0] for t in tables]

            out: List[str] = ["AVAILABLE TABLES (AUTHORITATIVE – USE ONLY THESE):\n"]
            fk_hints: List[str] = []
            pk_index: List[Tuple[str, str]] = []  # (table, pk_col)
            cols_index: List[Tuple[str, str, str]] = []  # (table, col, type)

            for table in tables:
                cols = cur.execute(f"PRAGMA table_info('{table}')").fetchall()

                out.append(f"TABLE: {table}")
                out.append("COLUMNS:")

                primary_keys: List[str] = []
                for _, name, col_type, _, _, pk in cols:
                    out.append(f"  - {name} ({col_type})")
                    cols_index.append((table, name, col_type))
                    if pk == 1:
                        primary_keys.append(name)
                        pk_index.append((table, name))

                if primary_keys:
                    out.append(f"PRIMARY KEY: {', '.join(primary_keys)}")

                if self.config.include_foreign_keys:
                    fks = cur.execute(f"PRAGMA foreign_key_list('{table}')").fetchall()
                    for fk in fks:
                        _, _, ref_table, from_col, to_col, *_ = fk
                        fk_hints.append(f"{table}.{from_col} -> {ref_table}.{to_col}")

                out.append("-" * 40)

            # FK Hints
            if self.config.include_foreign_keys and fk_hints:
                out.append("\nFOREIGN KEYS (JOIN HINTS):")
                for fk in fk_hints:
                    out.append(f"  - {fk}")

            # Heuristic hints (general fallback if there are no / too few foreign keys)
            fk_count = len(fk_hints)

            use_heuristics = (
                self.config.include_heuristic_joins
                and fk_count < self.config.min_fk_hints_to_disable_heuristics
            )

            if use_heuristics:
                heur = self._heuristic_join_hints(tables, pk_index, cols_index, fk_hints)
                if heur:
                    out.append("\nHEURISTIC JOINS (USE ONLY IF NO FOREIGN KEY FITS):")
                    for h in heur[: self.config.max_heuristic_hints]:
                        out.append(f"  - {h}")


            # General rules (DB-agnostic)
            out.append(
                "\nUSAGE CONSTRAINTS (SCHEMA-ONLY, AUTHORITATIVE):\n"
                "- Use ONLY the tables and columns listed above (exact spelling).\n"
                "- Do NOT invent tables or columns.\n"
                "- If using multiple tables, use aliases (T1, T2, ...).\n"
                "- Always qualify column references with an alias when multiple tables are used (e.g., T1.column).\n"
                "- Prefer JOINs that follow FOREIGN KEYS (JOIN HINTS).\n"
                "- Return ONLY SQL as the final output (no explanations).\n"
            )


            out.insert(0, f"SCHEMA_CONTEXT_BUILDER: fk_hints={len(fk_hints)}, heuristics={'on' if use_heuristics else 'off'}")

            return "\n".join(out)

        finally:
            con.close()

    def _heuristic_join_hints(
        self,
        tables: List[str],
        pk_index: List[Tuple[str, str]],
        cols_index: List[Tuple[str, str, str]],
        fk_hints: List[str],
    ) -> List[str]:
        """
        General heuristic (no dataset-specific rules):
        - If table A has a column X and table B has a primary key X, suggest A.X -> B.X as a join candidate
        """
        existing = set(fk_hints)
        pk_map = {(t.lower(), pk.lower()): (t, pk) for t, pk in pk_index}

        hints: List[str] = []
        for t, col, _typ in cols_index:
            col_l = col.lower()
            t_l = t.lower()

            # Skip obvious non-keys
            if col_l in ("name", "type", "description"):
                continue

            # Candidate: same name as any PK
            for (pk_t_l, pk_c_l), (pk_t, pk_c) in pk_map.items():
                if pk_t_l == t_l:
                    continue
                if col_l == pk_c_l:
                    h = f"{t}.{col} -> {pk_t}.{pk_c}"
                    if h not in existing:
                        hints.append(h)

            # Candidate: *_id matches PK id
            if col_l.endswith("_id"):
                for (pk_t_l, pk_c_l), (pk_t, pk_c) in pk_map.items():
                    if pk_t_l == t_l:
                        continue
                    if pk_c_l == "id":
                        h = f"{t}.{col} -> {pk_t}.{pk_c}"
                        if h not in existing:
                            hints.append(h)

       # Remove duplicates, keep order 
        seen = set()
        out = []
        for h in hints:
            if h not in seen:
                seen.add(h)
                out.append(h)
        return out
