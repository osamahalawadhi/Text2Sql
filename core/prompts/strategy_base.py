# core/prompts/strategy_base.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class StrategyMeta:
    key: str                # e.g., "zero_shot"
    label: str              # UI label
    version: str            # e.g., "v1"
    description: str        # what does the strategy do?
    hypothesis: str         # why might it help?
    changes: str            # what changes in the prompt/process?


class PromptStrategyBase:
    """
    Interface: each strategy must be able to build chat messages.
    Optionally, a strategy may later generate/select candidates (for real ToT).
    """

    meta: StrategyMeta

    def build_system_prompt(self) -> str:
        raise NotImplementedError

    def build_messages(
        self,
        user_query: str,
        schema_context: str,
        execution_error: Optional[str] = None,
        previous_error: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        raise NotImplementedError
