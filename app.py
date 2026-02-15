import os
from typing import Dict

import streamlit as st

from core.sql_generator import SQLGenerator
from core.text2sql_service import Text2SQLService, ServiceConfig


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve_local_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(BASE_DIR, path))


DATASET_DB_PATHS: Dict[str, str] = {
    "car_1": "data/spider/car_1/car_1.sqlite",
    "flight_2": "data/spider/flight_2/flight_2.sqlite",
    "pets_1": "data/spider/pets_1/pets_1.sqlite",
    "world_1": "data/spider/world_1/world_1.sqlite",
}

DEFAULT_DATASET = os.environ.get("APP_DATASET", "car_1").strip().lower()
if DEFAULT_DATASET not in DATASET_DB_PATHS:
    DEFAULT_DATASET = "car_1"

DEFAULT_PROMPT_STRATEGY = (
    os.environ.get("APP_PROMPT_STRATEGY", "zero_shot").strip().lower().replace("-", "_")
)

DEFAULT_DB_PATH = resolve_local_path(DATASET_DB_PATHS[DEFAULT_DATASET])

APP_LOG_PATH = resolve_local_path(os.environ.get("APP_LOG_PATH", "results/app/app_logs.jsonl"))
REPAIR_ROUNDS = int(os.environ.get("APP_REPAIR_ROUNDS", "2"))


def get_dataset_db_path(dataset_name: str) -> str:
    rel_path = DATASET_DB_PATHS.get(dataset_name, DATASET_DB_PATHS["car_1"])
    return resolve_local_path(rel_path)


def init_state() -> None:
    if "dataset_name" not in st.session_state:
        st.session_state.dataset_name = DEFAULT_DATASET

    if "db_path" not in st.session_state:
        st.session_state.db_path = DEFAULT_DB_PATH

    if "prompt_strategy" not in st.session_state:
        st.session_state.prompt_strategy = DEFAULT_PROMPT_STRATEGY

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "service" not in st.session_state:
        st.session_state.service = None


def ensure_service() -> None:
    # Validate strategy against supported list (falls du die neuen classmethods hast)
    if hasattr(SQLGenerator, "supported_strategies"):
        if st.session_state.prompt_strategy not in SQLGenerator.supported_strategies():
            st.session_state.prompt_strategy = "zero_shot"

    cfg = ServiceConfig(
        repair_rounds=REPAIR_ROUNDS,
        log_path=APP_LOG_PATH,
    )

    if st.session_state.service is None:
        st.session_state.service = Text2SQLService(
            db_path=st.session_state.db_path,
            prompt_strategy=st.session_state.prompt_strategy,
            config=cfg,
        )


def rebuild_service(db_path: str, strategy: str) -> None:
    # close old
    if st.session_state.service is not None:
        try:
            st.session_state.service.close()
        except Exception:
            pass

    st.session_state.service = Text2SQLService(
        db_path=db_path,
        prompt_strategy=strategy,
        config=ServiceConfig(repair_rounds=REPAIR_ROUNDS, log_path=APP_LOG_PATH),
    )


def main() -> None:
    st.set_page_config(page_title="Text-to-SQL Chatbot", layout="wide")
    init_state()

    st.title("Text-to-SQL Chatbot (Multi-Dataset)")
    st.caption("UI-only: logic lives in Text2SQLService (schema + LLM + execution + repair + logging).")

    with st.sidebar:
        st.header("Database")

        dataset_options = list(DATASET_DB_PATHS.keys())
        dataset_index = dataset_options.index(st.session_state.dataset_name)
        selected_dataset = st.selectbox("Spider dataset", dataset_options, index=dataset_index)

        # Strategy selector
        if hasattr(SQLGenerator, "supported_strategies"):
            strategy_options = list(SQLGenerator.supported_strategies())
            format_func = lambda s: SQLGenerator.strategy_label(s) if hasattr(SQLGenerator, "strategy_label") else s
        else:
            # fallback: if your SQLGenerator doesn't have the new API yet
            strategy_options = ["zero_shot", "few_shot", "chain_of_thought", "tree_of_thoughts"]
            format_func = lambda s: s

        strategy_index = strategy_options.index(st.session_state.prompt_strategy) if st.session_state.prompt_strategy in strategy_options else 0
        selected_strategy = st.selectbox("Prompt strategy", strategy_options, index=strategy_index, format_func=format_func)

        st.divider()
        st.header("Settings")
        st.write(f"Repair rounds: **{REPAIR_ROUNDS}**")
        st.write(f"Logs: **{APP_LOG_PATH}**")

        st.divider()
        st.subheader("Schema preview (from service)")
        ensure_service()
        st.text_area("Schema Context", st.session_state.service.schema_context, height=260)

        if st.button("Reset Chat"):
            st.session_state.chat_history = []
            st.rerun()

    # Apply dataset change
    if selected_dataset != st.session_state.dataset_name:
        st.session_state.dataset_name = selected_dataset
        st.session_state.db_path = get_dataset_db_path(selected_dataset)
        rebuild_service(st.session_state.db_path, st.session_state.prompt_strategy)
        st.session_state.chat_history = []
        st.rerun()

    # Apply strategy change
    if selected_strategy != st.session_state.prompt_strategy:
        st.session_state.prompt_strategy = selected_strategy
        ensure_service()
        st.session_state.service.set_strategy(selected_strategy)
        st.rerun()

    ensure_service()

    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("Chat")

        for item in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(item["question"])
            with st.chat_message("assistant"):
                st.code(item["sql"], language="sql")
                if not item["results_empty"] and not item["has_error"]:
                    st.dataframe(item["results"], use_container_width=True)
                elif item["has_error"]:
                    st.error(item["error_msg"])
                else:
                    st.info("No results.")

        user_query = st.chat_input("Ask a question about the selected database...")
        if user_query:
            with st.chat_message("user"):
                st.write(user_query)

            run_metadata = {
                "dataset": st.session_state.dataset_name,
                "db_path": st.session_state.db_path,
                "prompt_strategy": st.session_state.prompt_strategy,
            }

            sql, results = st.session_state.service.ask_with_repair(user_query, run_metadata=run_metadata)

            has_error = (not results.empty) and ("error" in results.columns)
            results_empty = results.empty or has_error

            with st.chat_message("assistant"):
                st.code(sql, language="sql")
                if not results_empty and not has_error:
                    st.write(f"Results ({len(results)} rows):")
                    st.dataframe(results, use_container_width=True)
                elif has_error:
                    st.error(results["error"].iloc[0])
                else:
                    st.info("No results.")

            st.session_state.chat_history.append(
                {
                    "question": user_query,
                    "sql": sql,
                    "results": results if (not results_empty and not has_error) else None,
                    "results_empty": results_empty,
                    "has_error": has_error,
                    "error_msg": results["error"].iloc[0] if has_error else None,
                }
            )

    with col2:
        st.subheader("Notes")
        st.markdown(
            "- Prompt strategies are selected in the sidebar.\n"
            "- Repair loop + logging are handled inside Text2SQLService.\n"
            "- Schema context is generated by SchemaContextBuilder (db-agnostic).\n"
        )


if __name__ == "__main__":
    main()
