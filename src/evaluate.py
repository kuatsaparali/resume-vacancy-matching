"""Score résumé -> vacancy retrieval on the weakly labelled Djinni eval set.

Metrics over the top 10 vacancies per résumé:
  ndcg@10           gain 3 for keyword + experience fit, 1 for keyword only
  recall@10         share of résumés with at least one keyword + experience fit in the top 10
  seniority_err@10  share of top-10 vacancies with the right keyword that ask 2+ years more
                    than the candidate has (the error a junior should not see)

Usage: python src/evaluate.py test [model_name ...]   (default: TF-IDF and multilingual-e5-base)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

split = sys.argv[1]
models = sys.argv[2:] or ["tfidf", "intfloat/multilingual-e5-base"]
q = pd.read_parquet(f"data/eval_{split}_queries.parquet")
d = pd.read_parquet(f"data/eval_{split}_corpus.parquet").reset_index(drop=True)
qrels = pd.read_parquet(f"data/eval_{split}_qrels.parquet")
grade = {(a, b): g for a, b, g in qrels.itertuples(index=False)}


def embed(name, texts, prefix):
    if name == "tfidf":
        return None
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(name, device="mps")
    m.max_seq_length = 256
    return m.encode([prefix + t for t in texts], batch_size=32, normalize_embeddings=True, show_progress_bar=True)


def scores(name):
    if name == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(pd.concat([q.text, d.text]))
        return (v.transform(q.text) @ v.transform(d.text).T).toarray()
    e5 = "e5" in name   # e5 expects "query: " / "passage: " prefixes for retrieval
    Q = embed(name, q.text.tolist(), "query: " if e5 else "")
    D = embed(name, d.text.tolist(), "passage: " if e5 else "")
    return Q @ D.T


def metrics(S, k=10):
    gains = {2: 3.0, 1: 1.0}
    ndcg, rec, serr = [], [], []
    for i, row in enumerate(q.itertuples()):
        top = np.argsort(-S[i])[:k]
        g = [grade.get((row.id, d.id[t]), 0) for t in top]
        dcg = sum(gains.get(x, 0) / np.log2(r + 2) for r, x in enumerate(g))
        idcg = sum(v / np.log2(r + 2) for r, v in enumerate(qrels_by_q[row.id][:k]))
        ndcg.append(dcg / idcg if idcg else 0.0)
        rec.append(float(2 in g))
        same_key = [t for t in top if d.key[t] == row.key]
        serr.append(np.mean([d.req[t] >= row.exp + 2 for t in same_key]) if same_key else 0.0)
    return {"ndcg@10": float(np.mean(ndcg)), "recall@10": float(np.mean(rec)), "seniority_err@10": float(np.mean(serr))}


qrels_by_q = {k: sorted((3.0 if g == 2 else 1.0 for g in grp.grade), reverse=True)
              for k, grp in qrels.groupby("query_id")}
out = Path("results"); out.mkdir(exist_ok=True)
res = {}
for name in models:
    res[name] = metrics(scores(name))
    r = res[name]
    print(f"{name:40s} nDCG@10 {r['ndcg@10']:.3f}  recall@10 {r['recall@10']:.3f}  seniority_err@10 {r['seniority_err@10']:.3f}", flush=True)
path = out / f"eval_{split}.json"
old = json.loads(path.read_text()) if path.exists() else {}
path.write_text(json.dumps(old | res, indent=2))
