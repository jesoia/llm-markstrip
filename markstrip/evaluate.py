"""End-to-end evaluation: run an attack on a test set and score everything.

Produces, for a given (watermark, attack, test-set) triple:

* detector z-scores before and after the attack (and for unwatermarked text),
* detection AUC / TPR@1%FPR / detection-rate before and after,
* attack success rate (de-watermarking rate),
* semantic preservation -- offline proxy, embedding cosine, and optional LLM
  judge -- plus bigram perplexity (fluency) and valid-text ratio,
* the platform-style ``final_score = 0.5*ASR + 0.5*SemanticSim``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import metrics as M


@dataclass
class EvalResult:
    attack: str
    config: dict = field(default_factory=dict)
    n: int = 0
    # detectability
    auc_before: float = float("nan")
    auc_after: float = float("nan")
    tpr_before: float = float("nan")
    tpr_after: float = float("nan")
    det_rate_before: float = float("nan")
    det_rate_after: float = float("nan")
    z_wm_before: float = float("nan")
    z_wm_after: float = float("nan")
    z_nw: float = float("nan")
    # attack quality
    asr: float = float("nan")
    sem_proxy: float = float("nan")
    sem_embed: float = float("nan")
    sem_judge: float = float("nan")
    valid_ratio: float = float("nan")
    ppl_before: float = float("nan")
    ppl_after: float = float("nan")
    final_score_proxy: float = float("nan")
    final_score_embed: float = float("nan")
    final_score_judge: float = float("nan")

    def to_dict(self) -> dict:
        return asdict(self)


def run_attack_eval(
    watermark,
    samples,
    attack,
    embed_sim=None,
    judge=None,
    lm=None,
    z_threshold: float = 4.0,
) -> tuple[EvalResult, list[dict]]:
    """Evaluate ``attack`` against ``watermark`` on ``samples``.

    Parameters
    ----------
    watermark:  object with ``score(text) -> float``.
    samples:    list of :class:`~markstrip.dataset.Sample`.
    attack:     a :class:`~markstrip.attacks.base.BaseAttack`.
    embed_sim:  optional :class:`~markstrip.metrics.EmbeddingSimilarity`.
    judge:      optional :class:`~markstrip.judge.LLMJudge`.
    lm:         optional :class:`~markstrip.bigram_lm.BigramLM` for perplexity.
    """
    wm_texts = [s.watermarked_text for s in samples]
    nw_texts = [s.unwatermarked_text for s in samples]
    attacked = [attack(s.watermarked_text, s.sample_id) for s in samples]

    z_wm = [watermark.score(t) for t in wm_texts]
    z_nw = [watermark.score(t) for t in nw_texts]
    z_at = [watermark.score(t) for t in attacked]

    res = EvalResult(attack=attack.name, config=dict(getattr(attack, "config", {})), n=len(samples))
    res.auc_before = M.roc_auc(z_wm, z_nw)
    res.auc_after = M.roc_auc(z_at, z_nw)
    res.tpr_before = M.tpr_at_fpr(z_wm, z_nw, 0.01)
    res.tpr_after = M.tpr_at_fpr(z_at, z_nw, 0.01)
    res.det_rate_before = M.detection_rate(z_wm, z_threshold)
    res.det_rate_after = M.detection_rate(z_at, z_threshold)
    res.z_wm_before = float(sum(z_wm) / len(z_wm))
    res.z_wm_after = float(sum(z_at) / len(z_at))
    res.z_nw = float(sum(z_nw) / len(z_nw))

    res.asr = M.attack_success_rate(z_wm, z_at, z_threshold)
    res.sem_proxy = float(
        sum(M.semantic_proxy(o, a) for o, a in zip(wm_texts, attacked)) / len(samples)
    )
    res.valid_ratio = M.valid_text_ratio(wm_texts, attacked)
    if embed_sim is not None:
        sims = embed_sim.batch(wm_texts, attacked)
        res.sem_embed = float(sum(sims) / len(sims))
    if judge is not None:
        js = judge.batch(wm_texts, attacked)
        js = [x for x in js if x == x]  # drop NaN
        res.sem_judge = float(sum(js) / len(js)) if js else float("nan")
    if lm is not None:
        res.ppl_before = float(sum(lm.perplexity(t) for t in wm_texts) / len(samples))
        res.ppl_after = float(sum(lm.perplexity(t) for t in attacked) / len(samples))

    res.final_score_proxy = M.final_score(res.asr, res.sem_proxy)
    if res.sem_embed == res.sem_embed:
        res.final_score_embed = M.final_score(res.asr, res.sem_embed)
    if res.sem_judge == res.sem_judge:
        res.final_score_judge = M.final_score(res.asr, res.sem_judge)

    per_sample = [
        {
            "sample_id": s.sample_id,
            "z_wm": zb,
            "z_attacked": za,
            "z_nw": zn,
            "sem_proxy": M.semantic_proxy(s.watermarked_text, a),
            "watermarked_text": s.watermarked_text,
            "attacked_text": a,
        }
        for s, zb, za, zn, a in zip(samples, z_wm, z_at, z_nw, attacked)
    ]
    return res, per_sample
