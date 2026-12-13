"""Prompt set and labelled watermarked / unwatermarked test-set builder."""
from __future__ import annotations

from dataclasses import dataclass

#: 40 short, general-purpose English prompts used to elicit generations.  They
#: are domain-mixed (news, tech, science, everyday) so the watermark and attacks
#: are not tuned to one topic.
DEFAULT_PROMPTS: list[str] = [
    "The government announced a new policy that",
    "Scientists have discovered that the human brain",
    "In the latest technology news, the company revealed",
    "The economy is expected to grow as businesses",
    "A recent study published in the journal found that",
    "The international community responded to the crisis by",
    "Researchers at the university developed a system that",
    "The weather service issued a warning after",
    "The stock market reacted sharply when investors",
    "Health officials recommend that people should",
    "The new software update improves performance by",
    "During the conference, the director explained that",
    "The city council approved a plan to build",
    "Engineers tested the prototype and found that",
    "The report highlights several key problems with",
    "According to the survey, most customers prefer",
    "The team of experts concluded that the data",
    "A spokesperson for the organization said that",
    "The museum opened a new exhibition featuring",
    "Farmers in the region are struggling because",
    "The company plans to expand its operations into",
    "Students across the country are learning to",
    "The court ruled that the decision was",
    "Energy providers are investing in renewable sources to",
    "The hospital introduced a program designed to",
    "Travelers were advised to avoid the area after",
    "The committee reviewed the proposal and decided to",
    "Developers released an application that lets users",
    "The research group analyzed thousands of samples and",
    "Local residents expressed concern about the plan to",
    "The bank reported strong earnings driven by",
    "A new law requires that all vehicles must",
    "The documentary explores how climate change affects",
    "The factory adopted new machinery in order to",
    "Investigators believe the incident was caused by",
    "The author argues that modern society has become",
    "The startup raised millions in funding to develop",
    "Officials confirmed that the project will be completed",
    "The library digitized its collection so that readers",
    "Analysts predict that demand for electric cars will",
]


@dataclass
class Sample:
    sample_id: str
    prompt: str
    watermarked_text: str
    unwatermarked_text: str
    language: str = "en"


def build_testset(
    watermark,
    prompts: list[str] | None = None,
    max_new_tokens: int = 160,
    seed: int = 42,
) -> list[Sample]:
    """Generate a paired WM / NW sample for every prompt using ``watermark``.

    ``watermark`` must expose ``generate(prompt, watermarked, seed, max_new_tokens)``
    (both :class:`~markstrip.watermark.KGWWatermark` and
    :class:`~markstrip.hf_watermark.HFKGWWatermark` satisfy this).  WM and NW share
    the same per-sample seed so they differ only by the watermark bias.
    """
    prompts = prompts or DEFAULT_PROMPTS
    out: list[Sample] = []
    for i, prompt in enumerate(prompts):
        sid = f"s{i:03d}"
        s = seed + i
        wm = watermark.generate(prompt, watermarked=True, seed=s, max_new_tokens=max_new_tokens)
        nw = watermark.generate(prompt, watermarked=False, seed=s, max_new_tokens=max_new_tokens)
        out.append(Sample(sid, prompt, wm, nw))
    return out
