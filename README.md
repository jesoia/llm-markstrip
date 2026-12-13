# MarkStrip v0.2 (`llm-markstrip`)

**Attacking, Defending, and Properly Evaluating LLM Text Watermarks**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Pytest-37%2F37%20Passed-brightgreen.svg)](tests/)
[![Security: Bandit](https://img.shields.io/badge/Bandit-0%20High%20%2F%200%20Medium-brightgreen.svg)](markstrip/)

**MarkStrip v0.2** is a reproducible, end-to-end Python library, CLI toolkit, and benchmark suite for studying large language model (LLM) statistical text watermarking across **BigramLM**, **GPT-2 124M**, and **Qwen3-4B-Instruct-2507**. It unifies four statistical defenses, eight zero-oracle black-box removal attacks, and three-way semantic evaluation (surface proxies, dense embeddings, and dual-family independent LLM judges).

![MarkStrip v0.2 Architecture](figures/fig_v2_architecture.png)

---

## Key Contributions & Highlights

1. **Canonical OIU-Mark (BPE-Invariant, Deduplicated Unigram Watermarking)**
   - Proves exact null-hypothesis variance inflation for raw unigram counting ($\operatorname{Var}_{H_0}(z_{\text{raw}}) = \sum c_w^2 / T > 1$) and eliminates false positives on repetitive prose via unique-token deduplication (**0.0% FPR** at both $z^*=3.0$ and $z^*=4.0$ across 600 unwatermarked passages vs. 11.0% / 2.0% for Unigram-Raw).
   - Fixes BPE whitespace/capitalization boundary leakage (`"word"` vs. `" word"` vs. `"Word"`) via surface-canonical green-list mapping, cutting Qwen3-4B swap ASR from `28.6%` to **0.0%** and Pair-Breaking Synonym Attack (PBSA) ASR from `71.4%` to **27.3%** with `1.000` fluency retention.
2. **Sem-OIU (Dual-Channel Lexical + Anisotropy-Centered Semantic LSH)**
   - Combines Canonical OIU-Mark with corpus-mean-centered, QR-orthonormal multi-hyperplane semantic LSH (`Qwen3-Embedding-0.6B`), batched Best-of-$K$ maximum-margin sentence generation, near-duplicate sentence deduplication, and unit-variance Stouffer fusion.
   - Cuts Qwen3-4B valid generative-attack ASR vs. lexical-only OIU-Mark: **Paraphrase `90.9% -> 50.0%`**, **Back-translation `36.4% -> 13.6%`**, **Two-Pass Bigram-Repair `95.5% -> 68.2%`**, and **Adaptive Lexical-Repair `95.5% -> 54.5%`** while maintaining **0.0% FPR** at $z^*=4.0$.
3. **Diagnostic & Zero-Oracle Black-Box Attacks**
   - **PBSA (Pair-Breaking Synonym Attack)**: Achieves `100.0%` KGW evasion with an exact `1.000` surface-proxy score despite catastrophic neural perplexity (`297.3`), directly exposing surface-proxy gaming.
   - **Two-Pass Bigram-Repair (`2P-Bigram`) & Adaptive Lexical-Repair (`2P-Lexical`)**: Zero-oracle black-box attacks achieving `84.6%–92.3%` KGW ASR on Qwen3-4B while clearing strict dual-judge semantic gates (`0.870–0.964`).
4. **Dual-Family Judge Audit of Evaluation Metric Inversion**
   - Across $n=960$ Qwen3-4B attacked passages ($n=2,340$ pooled across three model scales), surface lexical-overlap proxies are strongly **negatively correlated** with independent LLM judges (`r = -0.664` vs. Cloud Doubao, `r = -0.684` vs. Local Qwen3-4B; pooled `r = -0.637`), whereas the two independent judges strongly agree (`r = +0.827`).

---

## Core Experimental Snapshot (Qwen3-4B-Instruct-2507, $N=30$, 180 tok)

| Defense | Clean AUC / $z$ | Swap ASR | PBSA ASR | Paraphrase ASR | Back-tr. ASR | 2P-Bigram ASR | 2P-Lexical ASR | Repetitive FPR@$z^*=4.0$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KGW ($h=1$)** | 0.994 / 6.60 | 88.5% | 100.0% | 53.8% | 46.2% | 92.3% | 84.6% | 0.0% (6.0% @ $z^*=3$) |
| **Unigram-Raw** | 1.000 / 9.06 | 16.7% | 40.0% | 50.0% | 13.3% | 70.0% | 46.7% | **2.0%** (**11.0%** @ $z^*=3$) |
| **Canonical OIU-Mark** | **1.000** / 5.01 | **0.0%** | **27.3%** | 90.9% | 36.4% | 95.5% | 95.5% | **0.0%** (**0.0%** @ $z^*=3$) |
| **Sem-OIU (Dual-Channel)** | 0.941 / 5.15 | 45.5% | 68.2% | **50.0%** | **13.6%** | **68.2%** | **54.5%** | **0.0%** |

![Cross-Scale ASR Heatmap](figures/fig_v2_heatmap.png)

![Evaluation Metric Mis-Ranking](figures/fig_v2_metric_gap.png)

---

## Installation

```bash
git clone https://github.com/jesoia/llm-markstrip.git
cd llm-markstrip

# Core package (pure Python + numpy)
pip install -e .

# Full suite (Hugging Face models, embeddings, LLM client, tests, figures)
pip install -e ".[embed,llm,hf,dev]"
```

---

## Quick Start (CLI & Python SDK)

### Command-Line Interface

```bash
# 1. Generate and detect watermarked text with KGW or OIU-Mark
markstrip generate --scheme oiu_mark --delta 3.0 --prompt "The council approved a plan" --max-new-tokens 120 > wm.txt
markstrip detect --scheme oiu_mark --infile wm.txt

# 2. Run a black-box removal attack (e.g., PBSA or local_edit) and re-detect
markstrip attack --name pbsa --infile wm.txt > attacked.txt
markstrip detect --scheme oiu_mark --infile attacked.txt

# 3. Compare multiple defenses across attacks interactively
markstrip compare --schemes kgw,oiu_mark --attacks swap,local_edit,pbsa --n 10
```

### Python Library Integration

```python
from markstrip import build_watermark, load_default_lm
from markstrip.attacks import build as build_attack

lm = load_default_lm()
kgw = build_watermark("kgw", lm, config={"delta": 1.0})
oiu = build_watermark("oiu_mark", lm, config={"delta": 3.0})

txt_kgw = kgw.generate("Scientists have discovered that", watermarked=True, seed=42)
txt_oiu = oiu.generate("Scientists have discovered that", watermarked=True, seed=42)

pbsa = build_attack("pbsa")
print("KGW after PBSA:", kgw.detect(pbsa(txt_kgw, "s0")))
print("OIU after PBSA:", oiu.detect(pbsa(txt_oiu, "s0")))
```

See [examples/third_party_pipeline.py](examples/third_party_pipeline.py) for a complete external integration workflow.

### Reproducing Benchmarks & Figures

```bash
# Regenerate all 300-DPI paper figures from saved JSON results (CPU, ~3 seconds)
python experiments/make_paper_figures.py

# Re-run BigramLM & GPT-2 benchmark suite
export OPENAI_API_KEY="..."   # or ARK_API_KEY for Volcengine Ark / OpenAI-compatible API
python experiments/run_v2_suite.py

# Re-run CUDA GPU Qwen3-4B + Sem-OIU + Dual-Judge suite (recommended: >=24 GB GPU)
python experiments/run_4090_suite.py
```

---

## Testing & Security Verification

```bash
pytest -q                # 37/37 automated unit & regression tests passed (<1s)
bandit -r markstrip -ll  # Static security audit: 0 High / 0 Medium issues
```

---

## Repository Structure

```text
markstrip/                # Core library (19 modules, 3,777 total / 3,244 non-blank LOC)
  tokenizer.py            # Deterministic word tokenizer + non-cryptographic vocab hash
  bigram_lm.py            # Lightweight bigram base LM for controlled CPU experiments
  watermark.py            # KGW, Unigram-Raw, and OIU-Mark (BigramLM)
  hf_watermark.py         # GPU-vectorized O(1) KGW, Canonical OIU-Mark & Sem-OIU on HF LMs
  semantic_lsh.py         # Anisotropy-centered QR-orthonormal semantic LSH & Stouffer fusion
  synonyms.py             # Curated English synonym lexicon & canonical head normalizer
  attacks/                # 8 zero-oracle black-box attacks (local edits, PBSA, paraphrase, 2P-Repair)
  metrics.py              # ROC-AUC, TPR@FPR, FPR, ASR, 3-way semantic metrics, bootstrap CIs
  judge.py                # Cloud API judge & local open-weights HF LLM-as-a-Judge
  llm_client.py           # OpenAI-compatible client with deterministic SHA-256 disk cache
  evaluate.py             # End-to-end evaluation harness
  report.py               # Markdown/JSON summaries & 300-DPI figure helpers
  cli.py                  # Interactive CLI entry point
examples/                 # Third-party Python pipeline integration script
experiments/              # Multi-scale Bigram, GPT-2, and Qwen3-4B experiment & figure scripts
results/                  # Verified JSON benchmark artifacts (v2/ and v2_4090/)
figures/                  # Publication-grade 300-DPI PNG figures
tests/                    # 37-case pytest verification suite
data/bigram.json          # Bundled bigram base model
```

---

## Responsible Use & License

MarkStrip is a **defensive AI-security research and evaluation toolkit** designed to harden statistical text watermarks and audit semantic benchmarking methodologies. All attacks operate solely on locally watermarked research outputs and are never directed against deployed third-party services.

Released under the **MIT License** — see [LICENSE](LICENSE).
