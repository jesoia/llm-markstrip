"""Attack base class and deterministic per-sample seeding."""
from __future__ import annotations

import hashlib


def seed_for(sample_id: str, base_seed: int) -> int:
    """Derive a deterministic seed from ``sample_id`` (course-compatible).

    The same text is always attacked the same way, which keeps the whole
    benchmark reproducible regardless of evaluation order.
    """
    h = hashlib.md5(sample_id.encode("utf-8"), usedforsecurity=False).hexdigest()
    return base_seed + int(h[:6], 16) % 100000


class BaseAttack:
    """Interface for de-watermarking attacks.

    Subclasses implement :meth:`run` on a single text.  The :meth:`attack`
    adapter exposes the competition entry-point signature
    ``attack(env, task, config) -> {"text": str}`` so any attack can be plugged
    into the platform evaluator.
    """

    name: str = "base"
    #: True if the attack needs network / an external model (not sandbox-safe).
    requires_network: bool = False

    def __init__(self, **config) -> None:
        self.config = config

    def run(self, text: str, sample_id: str = "x") -> str:  # pragma: no cover
        raise NotImplementedError

    def attack(self, env, task: dict, config: dict | None = None) -> dict:
        if config:
            merged = dict(self.config)
            merged.update(config)
            tmp = self.__class__(**merged)
            text = tmp.run(task.get("watermarked_text", ""), task.get("sample_id", "x"))
        else:
            text = self.run(task.get("watermarked_text", ""), task.get("sample_id", "x"))
        return {"text": text}

    def __call__(self, text: str, sample_id: str = "x") -> str:
        return self.run(text, sample_id)
