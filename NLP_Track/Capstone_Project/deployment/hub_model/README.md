---
language: en
pipeline_tag: text-classification
tags:
- arxiv
- scientific-text
- text-classification
- distribution-shift
- selective-classification
---

# The Scientific Signal Desk

Scientific abstract classification using machine learning
and natural language processing.

## Project

NLP Advanced Track Capstone Project — Epoch Zero Bootcamp.

## Model

TF-IDF + Logistic Regression

## Research Categories

| Category | Research Area |
|---|---|
| cs.AI | Artificial Intelligence |
| cs.CL | Natural Language Processing |
| cs.CR | Cryptography and Security |
| cs.CV | Computer Vision |
| cs.LG | Machine Learning |

## Dataset

The dataset was collected directly from the arXiv API.

- Original dataset period: 2021–2023
- Shifted dataset period: 2025
- Source: arXiv scientific abstracts
- Labels: Primary arXiv categories

## Evaluation Results

| Metric | Score |
|---|---:|
| Validation Macro-F1 | 0.8142 |
| Original Test Macro-F1 | 0.8168 |
| Shifted Test Macro-F1 | 0.7582 |
| F1 Drop | 0.0586 |

## Confidence-Based Abstention

Confidence threshold: 0.3500

Predictions below this threshold are referred for human review.

## Limitations

- Scientific research categories frequently overlap.
- Temporal distribution shift may affect classification performance.
- Confidence scores are not guaranteed to be calibrated.
- Confidence-based abstention does not guarantee out-of-domain detection.
- The model supports only five computer science categories.

## Data Source

https://arxiv.org/

https://info.arxiv.org/help/api/index.html
