# A Systematic Study of Linguistic Robustness in Small LLMs

> How Paraphrase Type, Input Formality, and Task Variation Drive Output Inconsistency

**Course:** CS4063 – Natural Language Processing, Spring 2026  
**Institution:** FAST-NUCES Lahore  
**Instructor:** Dr. Maryam Bashir

---

## Overview

A trustworthy language model should produce semantically equivalent outputs for semantically equivalent inputs — regardless of how they're phrased. In practice, small LLMs frequently violate this.

This project systematically evaluates **linguistic robustness** in two small sequence-to-sequence models — **Flan-T5 Small** and **mT5 Small** — across three NLP tasks and four paraphrase categories, investigating whether output inconsistency is driven by the model, the task, or the nature of the linguistic variation.

---

## Research Questions

1. Do different paraphrase types (lexical, syntactic, formality, negation) produce systematically different levels of output inconsistency?
2. Does input formality independently influence model consistency, or is its effect subsumed by broader paraphrase variation?
3. Is inconsistency a property of the **model** or the **task**?

---

## Key Findings

| Model | Mean Consistency Score | Noise Floor |
|---|---|---|
| mT5 Small | **0.943** | 0.822 |
| Flan-T5 Small | 0.374 | 0.358 |

- **ANOVA across paraphrase types:** F=0.0015, p=0.9999 — no single paraphrase category is significantly more disruptive than another
- **Formality as independent predictor:** t-test p=0.9767 — formality shift alone does not drive inconsistency
- **Task-level breakdown:** Generation (0.719) > Sentiment (0.659) > QA (0.596)
- **Cross-model failure overlap:** Jaccard index of 0.015 — the two models fail on architecturally distinct inputs
- **Conclusion:** Output inconsistency is predominantly a **model-level property** tied to architecture and pretraining, not a function of linguistic input variation

---

## Approach

### Models
- `google/flan-t5-small` — 80M params, instruction-tuned on FLAN mixture
- `google/mt5-small` — 300M params, multilingual T5 pretrained on mC4

Both run zero-shot on CPU, greedy decoding with temperature=0.7, top-p=0.9.

### Paraphrase Taxonomy
| Type | Description |
|---|---|
| Lexical Substitution | Content words replaced with WordNet synonyms |
| Syntactic Restructuring | Sentence structure altered, meaning preserved |
| Formality Shift | Register converted between formal/informal |
| Polarity-Preserving Negation | Same proposition via negated constructions |

### Datasets
| Dataset | Task | Samples |
|---|---|---|
| SST-2 (GLUE) | Sentiment Classification | 300 |
| SQuAD v1.1 | Question Answering | 300 |
| Curated Prompts | Open-Ended Generation | 300 |

**Total:** 3,600 paraphrase-output pairs evaluated per model.

### Consistency Metric

```
Consistency Score = 0.5 × ROUGE-L(o_orig, o_para) + 0.5 × CosSim(v_orig, v_para)
```

Composite of ROUGE-L (lexical overlap) and spaCy `en_core_web_lg` cosine similarity (semantic similarity).

---

## Repo Structure

```
├── NLP_Project_Final.ipynb       # Full experiment pipeline
├── NLP_Project_Report.docx       # Final report
├── Project_Proposal_NLP.docx     # Original proposal
└── README.md
```

---

## Reproducing the Experiments

All experiments run on **Google Colab (CPU)** — no GPU required.

```python
# 1. Open NLP_Project_Final.ipynb in Colab
# 2. Run Block 1 to mount Drive and set project root
# 3. Run Block 3 to install dependencies
# 4. Execute remaining blocks sequentially
# Total runtime: ~4–6 hours for full evaluation across both models
```

**Dependencies:** Python 3.12, PyTorch, HuggingFace Transformers 4.x, spaCy 3.8 (`en_core_web_lg`), NLTK, `rouge-score`, scikit-learn, scipy, pandas, matplotlib, seaborn

---

## References

- Ribeiro et al. (2022) — CheckList behavioral testing framework
- Longpre et al. (2023) — Prompt sensitivity in small instruction-tuned models
- Elazar et al. (2022) — Pararel factual consistency dataset
- Pavlick & Tetreault (2022) — Formality in natural language
- Muennighoff et al. (2022) — mT5 cross-lingual transfer
- Wei et al. (2022) — Flan instruction-following capabilities
