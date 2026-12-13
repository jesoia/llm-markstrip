"""Attack registry.

Every attack exposes the same ``attack(env, task, config) -> {"text": str}``
entry point and can be looked up by name via :func:`get_attack` / :func:`build`.
"""
from __future__ import annotations

from .base import BaseAttack, seed_for
from .local_edit import LocalEditAttack
from .paraphrase import (
    AdaptiveLexicalRepairAttack,
    BackTranslationAttack,
    LLMParaphraseAttack,
    TwoPassRepairAttack,
    find_surviving_bigrams,
    find_surviving_content_words,
)
from .word_level import (
    AdjacentSwap,
    PairBreakingSynonymAttack,
    SynonymSubstitution,
    WordDeletion,
)

#: name -> attack class
REGISTRY: dict[str, type[BaseAttack]] = {
    LocalEditAttack.name: LocalEditAttack,
    SynonymSubstitution.name: SynonymSubstitution,
    AdjacentSwap.name: AdjacentSwap,
    WordDeletion.name: WordDeletion,
    PairBreakingSynonymAttack.name: PairBreakingSynonymAttack,
    LLMParaphraseAttack.name: LLMParaphraseAttack,
    BackTranslationAttack.name: BackTranslationAttack,
    TwoPassRepairAttack.name: TwoPassRepairAttack,
    AdaptiveLexicalRepairAttack.name: AdaptiveLexicalRepairAttack,
}


def get_attack(name: str) -> type[BaseAttack]:
    if name not in REGISTRY:
        raise KeyError(f"unknown attack {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name]


def build(name: str, **config) -> BaseAttack:
    """Instantiate an attack by name with keyword config."""
    return get_attack(name)(**config)


__all__ = [
    "BaseAttack",
    "seed_for",
    "LocalEditAttack",
    "SynonymSubstitution",
    "AdjacentSwap",
    "WordDeletion",
    "PairBreakingSynonymAttack",
    "LLMParaphraseAttack",
    "BackTranslationAttack",
    "TwoPassRepairAttack",
    "find_surviving_bigrams",
    "REGISTRY",
    "get_attack",
    "build",
]
