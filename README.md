# Résumé → vacancy matching with a fine-tuned multilingual embedding model

Retrieving suitable IT vacancies for a candidate's résumé. A bi-encoder
(`intfloat/multilingual-e5-base`) is fine-tuned with a contrastive loss and hard negatives
so that it ranks vacancies by both skills and seniority. The main failure of off-the-shelf
embeddings this targets: showing a junior a vacancy that asks for 5+ years.

## Data

[Djinni recruitment dataset](https://huggingface.co/datasets/lang-uk/recruitment-dataset-candidate-profiles-english)
(MIT; Drushchak & Romanyshyn, UNLP 2024): anonymised English candidate profiles and job
descriptions from the Ukrainian IT job board Djinni. Profiles containing URLs or phone
numbers are dropped as an extra precaution; no other personal data is used.

Weak labels (`src/build_pairs.py`):

- **positive**: same Primary Keyword, candidate experience within [required, required + 3] years;
- **hard negative**: same keyword, but the vacancy asks for at least 2 more years than the candidate has;
- vacancies are split by publication time (train 2020–2022, val Jan–Apr 2023, test May–Sep 2023),
  candidates by id (90/5/5), so no test text is seen in training.

Training: 73,705 (résumé, vacancy, hard negative) triplets. Evaluation: 1,000 résumés ×
5,000 vacancies per split; grade 2 = keyword + experience fit, 1 = keyword only.

## Results

Test split (1,000 résumés, 5,000 vacancies):

| Model | nDCG@10 | Recall@10 | Seniority error@10 ↓ |
|---|---|---|---|
| TF-IDF | 0.451 | 0.677 | 0.207 |
| multilingual-e5-base, zero-shot | 0.527 | 0.708 | 0.207 |
| **multilingual-e5-base, fine-tuned** | **0.729** | **0.748** | **0.020** |

Validation: nDCG@10 0.506 → 0.694, seniority error 0.246 → 0.015.

- *Recall@10*: share of résumés with at least one fully fitting vacancy in the top 10.
- *Seniority error@10*: share of top-10 vacancies with the right keyword that ask 2+ years
  more experience than the candidate has.

Caveat: the labels come from the same rule the model is trained on, so part of the gain is
the model learning that rule. A human-labelled benchmark is the next step.

Training setup: InfoNCE with in-batch and hard negatives, temperature 0.05, in-batch vacancies
with the same keyword masked out, 1 epoch, lr 2e-5, résumé 192 / vacancy 256 tokens,
"query: " / "passage: " prefixes; ~41 min on 2× T4 (Kaggle).

## Reproduce

```bash
pip install -r requirements.txt datasets
mkdir -p data/raw/djinni
python -c "
from datasets import load_dataset
for n in ['candidate-profiles-english', 'job-descriptions-english']:
    load_dataset(f'lang-uk/recruitment-dataset-{n}', split='train').to_parquet(f'data/raw/djinni/{n}.parquet')
"
python src/build_pairs.py data/raw/djinni     # -> data/pairs_train.parquet, data/eval_*.parquet
python src/evaluate.py test                   # TF-IDF and zero-shot e5 baselines
```

Fine-tuning: upload the files from `data/` as a Kaggle dataset and run
`notebooks/match_e5_djinni.ipynb` on GPU. It writes `match_e5_djinni.json` (metrics before
and after) and the fine-tuned weights.

## Layout

```
src/build_pairs.py         weak labels, hard negatives, time-based split
src/evaluate.py            nDCG@10, Recall@10, seniority error@10
notebooks/match_e5_djinni.ipynb   contrastive fine-tuning (GPU)
results/                   metrics (json)
```
