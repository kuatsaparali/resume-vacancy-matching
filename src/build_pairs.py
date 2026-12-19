"""Weakly labelled résumé -> vacancy pairs from the Djinni dataset (MIT, Drushchak & Romanyshyn, UNLP 2024).

A vacancy is a positive for a résumé when both share the Primary Keyword and the candidate's
experience fits the vacancy: at least the required years and at most 3 years above it.
The hard negative has the same keyword but asks for at least 2 more years than the candidate
has: same skills, wrong seniority, the case plain embeddings are expected to get wrong.

Leakage control: vacancies are split by time (2020-2022 train, Jan-Apr 2023 val, May-Sep 2023 test),
candidates by id (90/5/5). A test pair never shares a text with training.

Output (data/):
  pairs_train.parquet          query, positive, hard_negative
  eval_{val,test}_queries.parquet, eval_{val,test}_corpus.parquet, eval_{val,test}_qrels.parquet
    qrels: grade 2 = keyword and experience fit, 1 = keyword only (any experience)

Usage: python src/build_pairs.py data/raw/djinni
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(sys.argv[1])
OUT = Path("data"); OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(42)

NON_TECH = {"Design", "Marketing", "Recruiter", "HR", "Sales", "Artist", "Other", "Lead Generation",
            "SEO", "Lead", "Project Manager", "Product Manager", "Scrum Master", "Technical Writing",
            "Block-chain", "Product Owner", "React", "SAP"}   # the last four occur once, only in vacancies
REQ = {"no_exp": 0, "1y": 1, "2y": 2, "3y": 3, "5y": 5}
PII = r"https?://|www\.|github\.com|linkedin\.com|t\.me/|@[\w-]+\.\w|\+\s?\d{1,3}[\s(-]*\d{2,3}[\s)-]*\d{3}"

c = pd.read_parquet(SRC / "candidate-profiles-english.parquet",
                    columns=["id", "Position", "CV", "Primary Keyword", "Experience Years"])
j = pd.read_parquet(SRC / "job-descriptions-english.parquet",
                    columns=["id", "Position", "Long Description", "Primary Keyword", "Exp Years", "Published"])
n_c, n_j = len(c), len(j)

c = c[~c["Primary Keyword"].isin(NON_TECH) & c["CV"].notna()]
c = c[~c["CV"].str.contains(PII, regex=True)]           # drop the ~1% with links or phone numbers
c = c[c["CV"].str.split().str.len() >= 20]
c = c.assign(key=c["Primary Keyword"], exp=c["Experience Years"].astype(float),
             text=c["Position"].fillna("") + ". " + c["CV"])

j = j[~j["Primary Keyword"].isin(NON_TECH) & j["Long Description"].notna() & j["Exp Years"].isin(REQ)]
j = j.assign(key=j["Primary Keyword"], req=j["Exp Years"].map(REQ),
             text=j["Position"].fillna("") + ". " + j["Long Description"],
             date=pd.to_datetime(j["Published"], utc=True).dt.tz_localize(None))
j = j.drop_duplicates("text")
j["split"] = np.where(j.date < "2023-01-01", "train", np.where(j.date < "2023-05-01", "val", "test"))
c["split"] = rng.choice(["train", "val", "test"], size=len(c), p=[0.9, 0.05, 0.05])

fits = lambda exp, req: (req <= exp) & (exp <= req + 3)

# Training triplets: one positive and one hard negative per candidate, from train vacancies only.
jt = j[j.split == "train"]
by_key = {k: g for k, g in jt.groupby("key")}
rows = []
for cand in c[c.split == "train"].itertuples():
    g = by_key.get(cand.key)
    if g is None:
        continue
    pos = g[fits(cand.exp, g.req)]
    neg = g[g.req >= cand.exp + 2]
    if len(pos) == 0 or len(neg) == 0:
        continue
    rows.append((cand.text, pos.text.iloc[rng.integers(len(pos))], neg.text.iloc[rng.integers(len(neg))], cand.key, cand.exp))
pairs = pd.DataFrame(rows, columns=["query", "positive", "hard_negative", "key", "exp"])
pairs.to_parquet(OUT / "pairs_train.parquet", index=False)

# Retrieval eval: 1000 candidate queries against up to 5000 vacancies of the same period.
for split in ["val", "test"]:
    corpus = j[j.split == split]
    corpus = corpus.sample(min(5000, len(corpus)), random_state=42)
    queries = c[(c.split == split) & c.key.isin(set(corpus.key))].sample(1000, random_state=42)
    q = []
    for cand in queries.itertuples():
        same = corpus[corpus.key == cand.key]
        grade = np.where(fits(cand.exp, same.req), 2, 1)
        q += [(cand.id, jid, int(gr)) for jid, gr in zip(same.id, grade)]
    queries[["id", "text", "key", "exp"]].to_parquet(OUT / f"eval_{split}_queries.parquet", index=False)
    corpus[["id", "text", "key", "req"]].to_parquet(OUT / f"eval_{split}_corpus.parquet", index=False)
    pd.DataFrame(q, columns=["query_id", "doc_id", "grade"]).to_parquet(OUT / f"eval_{split}_qrels.parquet", index=False)
    print(f"{split}: {len(queries)} queries, {len(corpus)} vacancies, {len(q)} judged pairs "
          f"({sum(g == 2 for *_, g in q)} grade 2)")

print(f"candidates {n_c} -> tech, clean {len(c)} | vacancies {n_j} -> tech {len(j)}")
print("vacancies by split:", j.split.value_counts().to_dict())
print(f"training triplets: {len(pairs)}  (candidates with no fitting vacancy or no harder one were skipped)")
print("triplets by experience:", pairs.exp.round().value_counts().sort_index().to_dict())
print("top keywords:", pairs.key.value_counts().head(8).to_dict())
