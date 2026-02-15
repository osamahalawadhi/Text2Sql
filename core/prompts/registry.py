# core/prompts/registry.py
from typing import Dict, Tuple

from core.prompts.strategy_base import PromptStrategyBase
from core.prompts.zero_shot import ZeroShotStrategy
from core.prompts.few_shot import FewShotStrategy
from core.prompts.chain_of_thought import ChainOfThoughtStrategy
from core.prompts.tree_of_thoughts import TreeOfThoughtsStrategy


_STRATEGIES: Dict[str, PromptStrategyBase] = {
    "zero_shot": ZeroShotStrategy(),
    "few_shot": FewShotStrategy(),
    "chain_of_thought": ChainOfThoughtStrategy(),
    "tree_of_thoughts": TreeOfThoughtsStrategy(),
}


def supported_strategy_keys() -> Tuple[str, ...]:
    return tuple(_STRATEGIES.keys())


def get_strategy(key: str) -> PromptStrategyBase:
    k = (key or "zero_shot").strip().lower().replace("-", "_")
    return _STRATEGIES.get(k, _STRATEGIES["zero_shot"])


def strategy_labels() -> Dict[str, str]:
    return {k: s.meta.label for k, s in _STRATEGIES.items()}
