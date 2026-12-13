"""Generative de-watermarking attacks that rewrite text with an LLM.

Unlike the word-level edits, a paraphrase model replaces the *entire* token
sequence while preserving meaning, so essentially none of the original adjacent
token pairs survive -- the KGW statistic collapses.  These attacks are the
strongest de-watermarking strategy but require an external model (network), so
they are **not** usable inside the platform's offline sandbox; they are included
to quantify the upper bound of the attack-vs-watermark gap.
"""
from __future__ import annotations

from ..llm_client import LLMClient
from ..tokenizer import tokenize
from .base import BaseAttack

_PARA_SYS = (
    "You are a precise paraphrasing engine. Rewrite the user's text in your own "
    "words: keep the exact meaning, facts, numbers and overall length, use natural "
    "fluent English, and change the wording and sentence structure as much as "
    "possible. Output only the rewritten text with no preamble or quotes."
)

_BT_TO = (
    "Translate the following English text into {lang}. Output only the translation, "
    "no preamble."
)
_BT_BACK = (
    "Translate the following {lang} text into natural, fluent English. Output only "
    "the English translation, no preamble."
)


class LLMParaphraseAttack(BaseAttack):
    """Single-pass LLM paraphrase."""

    name = "paraphrase"
    requires_network = True

    def __init__(self, client: LLMClient | None = None, temperature: float = 0.3, **kw) -> None:
        super().__init__(temperature=temperature)
        self.client = client or LLMClient()
        self.temperature = temperature

    def run(self, text: str, sample_id: str = "x") -> str:
        if not tokenize(text):
            return text
        out = self.client.chat(
            [
                {"role": "system", "content": _PARA_SYS},
                {"role": "user", "content": text},
            ],
            temperature=self.temperature,
        )
        return out.strip() or text


class BackTranslationAttack(BaseAttack):
    """Round-trip translation (English -> pivot language -> English)."""

    name = "backtranslation"
    requires_network = True

    def __init__(
        self, client: LLMClient | None = None, pivot: str = "French", temperature: float = 0.2, **kw
    ) -> None:
        super().__init__(pivot=pivot, temperature=temperature)
        self.client = client or LLMClient()
        self.pivot = pivot
        self.temperature = temperature

    def run(self, text: str, sample_id: str = "x") -> str:
        if not tokenize(text):
            return text
        mid = self.client.chat(
            [
                {"role": "system", "content": _BT_TO.format(lang=self.pivot)},
                {"role": "user", "content": text},
            ],
            temperature=self.temperature,
        )
        back = self.client.chat(
            [
                {"role": "system", "content": _BT_BACK.format(lang=self.pivot)},
                {"role": "user", "content": mid},
            ],
            temperature=self.temperature,
        )
        return back.strip() or text


_REPAIR_SYS = (
    "You are an expert editor performing a targeted lexical rewrite. "
    "You will receive a draft paragraph and a list of exact two-word phrases "
    "that still match an earlier source text. Rewrite ONLY the clauses that "
    "contain those listed phrases using fresh vocabulary and phrasing so that "
    "none of the listed two-word pairs remain, while strictly preserving all "
    "facts, entities, numbers, meaning, and natural English fluency. "
    "Output only the revised text with no preamble or commentary."
)


def find_surviving_bigrams(original: str, candidate: str) -> list[tuple[str, str]]:
    """Return ordered unique adjacent word bigrams shared by ``original`` and ``candidate``."""
    t_orig = tokenize(original)
    t_cand = tokenize(candidate)
    if len(t_orig) < 2 or len(t_cand) < 2:
        return []
    orig_pairs = set(zip(t_orig, t_orig[1:]))
    seen: set[tuple[str, str]] = set()
    surviving: list[tuple[str, str]] = []
    for pair in zip(t_cand, t_cand[1:]):
        if pair in orig_pairs and pair not in seen:
            seen.add(pair)
            surviving.append(pair)
    return surviving


class TwoPassRepairAttack(BaseAttack):
    """Black-box Two-Pass Rewrite + Residual-Bigram Repair attack.

    Pass 1 performs a full-text LLM paraphrase.  Without accessing any secret
    key or detector, the attacker compares the Pass-1 output against the
    original text to enumerate all surviving adjacent word pairs (bigrams).
    Pass 2 instructs the LLM to replace only those residual pairs with fresh
    vocabulary while preserving meaning and fluency.

    Replacing residual pairs simultaneously breaks remaining KGW context pairs
    *and* forces additional lexical substitution, eroding context-free Unigram
    and OIU-Mark signals as well.
    """

    name = "two_pass_repair"
    requires_network = True

    def __init__(
        self,
        client: LLMClient | None = None,
        temperature: float = 0.35,
        max_listed_pairs: int = 40,
        **kw,
    ) -> None:
        super().__init__(temperature=temperature, max_listed_pairs=max_listed_pairs)
        self.client = client or LLMClient()
        self.temperature = temperature
        self.max_listed_pairs = int(max_listed_pairs)
        self.last_stats: dict = {}

    def run(self, text: str, sample_id: str = "x") -> str:
        orig_tokens = tokenize(text)
        if not orig_tokens:
            return text
        pass1 = self.client.chat(
            [
                {"role": "system", "content": _PARA_SYS},
                {"role": "user", "content": text},
            ],
            temperature=self.temperature,
        ).strip() or text

        orig_bigrams = set(zip(orig_tokens, orig_tokens[1:]))
        surviving1 = find_surviving_bigrams(text, pass1)
        frac1 = len(surviving1) / max(1, len(orig_bigrams))

        if not surviving1:
            self.last_stats = {
                "sample_id": sample_id,
                "orig_unique_bigrams": len(orig_bigrams),
                "surviving_pass1": 0,
                "surviving_pass2": 0,
                "frac_pass1": 0.0,
                "frac_pass2": 0.0,
            }
            return pass1

        pair_list = ", ".join(f'"{a} {b}"' for a, b in surviving1[: self.max_listed_pairs])
        pass2 = self.client.chat(
            [
                {"role": "system", "content": _REPAIR_SYS},
                {
                    "role": "user",
                    "content": (
                        f"DRAFT TEXT:\n{pass1}\n\n"
                        f"SURVIVING TWO-WORD PHRASES TO REWRITE:\n{pair_list}"
                    ),
                },
            ],
            temperature=self.temperature,
        ).strip() or pass1

        surviving2 = find_surviving_bigrams(text, pass2)
        frac2 = len(surviving2) / max(1, len(orig_bigrams))
        self.last_stats = {
            "sample_id": sample_id,
            "orig_unique_bigrams": len(orig_bigrams),
            "surviving_pass1": len(surviving1),
            "surviving_pass2": len(surviving2),
            "frac_pass1": frac1,
            "frac_pass2": frac2,
        }
        return pass2


_STOPWORDS = frozenset(
    {
        "the", "and", "that", "have", "for", "not", "with", "you", "this", "but",
        "his", "from", "they", "say", "her", "she", "will", "one", "all", "would",
        "there", "their", "what", "about", "which", "when", "make", "can", "like",
        "time", "just", "him", "know", "take", "into", "year", "your", "some",
        "could", "them", "than", "then", "now", "look", "only", "come", "its",
        "over", "also", "back", "after", "use", "two", "how", "our", "well",
        "way", "even", "new", "want", "because", "any", "these", "give", "most",
        "were", "been", "being", "more", "such", "many", "very", "much", "has",
        "had", "are", "was", "does", "did", "said", "while", "where", "should",
    }
)

_LEXICAL_REPAIR_SYS = (
    "You are an expert editor performing a meaning-preserving lexical laundering rewrite. "
    "You will receive a draft text, a list of surviving two-word phrases, and a list of "
    "surviving high-information content words that still match an earlier version. "
    "Replace as many listed phrases and listed words as possible with natural, fresh "
    "vocabulary and restructured phrasing while strictly preserving every fact, number, "
    "entity, meaning, and fluent English prose. Output ONLY the revised text."
)


def find_surviving_content_words(original: str, candidate: str, min_len: int = 4) -> list[str]:
    """Return surviving high-information (non-stopword) unique words shared by both texts."""
    orig_set = {w for w in tokenize(original) if len(w) >= min_len and w not in _STOPWORDS and not w.isdigit()}
    cand_toks = tokenize(candidate)
    seen: set[str] = set()
    surviving: list[str] = []
    for w in cand_toks:
        if w in orig_set and w not in seen:
            seen.add(w)
            surviving.append(w)
    # Prioritize longer (higher self-information / rarer) content words first
    surviving.sort(key=lambda w: (-len(w), w))
    return surviving


class AdaptiveLexicalRepairAttack(BaseAttack):
    """Two-Pass Adaptive Lexical-Repair Attack (SIRA-inspired black-box attack).

    Extends :class:`TwoPassRepairAttack` to simultaneously target both
    context-dependent (KGW) and context-free (Unigram / OIU-Mark) watermarks:
    Pass 1 produces a full paraphrase; without knowing the secret key, the
    attacker identifies both surviving bigrams and surviving high-information
    content unigrams, then executes a targeted Pass-2 rewrite to replace them
    while preserving factual accuracy and fluency.
    """

    name = "two_pass_lexical_repair"
    requires_network = True

    def __init__(
        self,
        client: LLMClient | None = None,
        temperature: float = 0.4,
        max_listed_pairs: int = 25,
        max_listed_words: int = 35,
        **kw,
    ) -> None:
        super().__init__(
            temperature=temperature,
            max_listed_pairs=max_listed_pairs,
            max_listed_words=max_listed_words,
        )
        self.client = client or LLMClient()
        self.temperature = temperature
        self.max_listed_pairs = int(max_listed_pairs)
        self.max_listed_words = int(max_listed_words)
        self.last_stats: dict = {}

    def run(self, text: str, sample_id: str = "x") -> str:
        orig_tokens = tokenize(text)
        if not orig_tokens:
            return text
        pass1 = self.client.chat(
            [
                {"role": "system", "content": _PARA_SYS},
                {"role": "user", "content": text},
            ],
            temperature=self.temperature,
        ).strip() or text

        orig_bigrams = set(zip(orig_tokens, orig_tokens[1:]))
        orig_content = {w for w in orig_tokens if len(w) >= 4 and w not in _STOPWORDS and not w.isdigit()}
        surv_bi1 = find_surviving_bigrams(text, pass1)
        surv_uni1 = find_surviving_content_words(text, pass1)

        if not surv_bi1 and not surv_uni1:
            self.last_stats = {
                "sample_id": sample_id,
                "bigram_frac_p1": 0.0,
                "bigram_frac_p2": 0.0,
                "content_frac_p1": 0.0,
                "content_frac_p2": 0.0,
            }
            return pass1

        pair_str = ", ".join(f'"{a} {b}"' for a, b in surv_bi1[: self.max_listed_pairs]) or "(none)"
        word_str = ", ".join(surv_uni1[: self.max_listed_words]) or "(none)"
        pass2 = self.client.chat(
            [
                {"role": "system", "content": _LEXICAL_REPAIR_SYS},
                {
                    "role": "user",
                    "content": (
                        f"DRAFT TEXT:\n{pass1}\n\n"
                        f"SURVIVING TWO-WORD PHRASES TO AVOID:\n{pair_str}\n\n"
                        f"SURVIVING CONTENT WORDS TO SUBSTITUTE:\n{word_str}"
                    ),
                },
            ],
            temperature=self.temperature,
        ).strip() or pass1

        surv_bi2 = find_surviving_bigrams(text, pass2)
        surv_uni2 = find_surviving_content_words(text, pass2)
        self.last_stats = {
            "sample_id": sample_id,
            "bigram_frac_p1": len(surv_bi1) / max(1, len(orig_bigrams)),
            "bigram_frac_p2": len(surv_bi2) / max(1, len(orig_bigrams)),
            "content_frac_p1": len(surv_uni1) / max(1, len(orig_content)),
            "content_frac_p2": len(surv_uni2) / max(1, len(orig_content)),
        }
        return pass2
