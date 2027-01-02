#!/usr/bin/env python3
"""Classic NLP classifiers on the pretraining corpus (CPU, scikit-learn).

Tasks
  source7   : which of the 7 sources is a passage from (baseline for 'do MoE experts specialise by source')
  source7_short : same from the first 200 characters only
  edu       : fineweb_edu (1) vs dclm_baseline (0), i.e. an educational-quality classifier
  dclm_filter : dclm_qc7_fw3_exact (1, a quality-filtered subset) vs dclm_baseline (0): can a linear
                model relearn the filter?
Models: multinomial naive Bayes, logistic regression, linear SVM on hashed word 1-2 grams (tf-idf), and
logistic regression on char 3-5 grams. Also a learning curve (train size) and top features.
Docs are sampled at random byte offsets; train and test docs are disjoint, and a doc-level exact
duplicate check between them is reported.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

RAW = Path("/mnt/scratch/prod_corpus/raw_jsonl")
SOURCES = ["dclm_baseline", "dclm_qc7_fw3_exact", "fineweb_edu", "cosmopedia_v2",
           "finemath_4plus", "python_edu", "tinystories"]
N_PER = 12_000
MAXC = 3000


def sample(src, n, seed):
    p = RAW / f"{src}.jsonl"
    size, rng, out = os.path.getsize(p), random.Random(seed), {}
    with open(p, "rb") as f:
        while len(out) < n:
            off = rng.randrange(size)
            f.seek(off)
            f.readline()
            pos = f.tell()
            line = f.readline()
            if line and pos not in out:
                out[pos] = json.loads(line)["t"][:MAXC]
    return list(out.values())


def split(texts_by_label, seed=0):
    rng = random.Random(seed)
    tr, te = [], []
    for y, docs in texts_by_label.items():
        docs = docs[:]
        rng.shuffle(docs)
        k = int(len(docs) * 0.8)
        tr += [(d, y) for d in docs[:k]]
        te += [(d, y) for d in docs[k:]]
    rng.shuffle(tr)
    dup = len({d for d, _ in tr} & {d for d, _ in te})
    return [d for d, _ in tr], np.array([y for _, y in tr]), [d for d, _ in te], np.array([y for _, y in te]), dup


def word_feats(tr, te):
    hv = HashingVectorizer(ngram_range=(1, 2), n_features=2 ** 20, alternate_sign=False, norm=None)
    tf = TfidfTransformer(sublinear_tf=True)
    return tf.fit_transform(hv.transform(tr)), tf.transform(hv.transform(te))


def run_task(name, data, out, binary):
    t0 = time.time()
    Xtr_t, ytr, Xte_t, yte, dup = split(data)
    Xtr, Xte = word_feats(Xtr_t, Xte_t)
    models = {"naive_bayes": MultinomialNB(alpha=0.1),
              "logreg": LogisticRegression(C=4.0, max_iter=300),
              "linear_svm": LinearSVC(C=0.5)}
    res = {"task": name, "n_train": len(ytr), "n_test": len(yte), "train_test_exact_dups": dup,
           "labels": sorted(set(ytr.tolist())), "models": {}}
    for mname, m in models.items():
        m.fit(Xtr, ytr)
        pred = m.predict(Xte)
        r = {"acc": round(accuracy_score(yte, pred), 4), "macro_f1": round(f1_score(yte, pred, average="macro"), 4)}
        if binary and hasattr(m, "predict_proba"):
            r["auc"] = round(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]), 4)
        if not binary:
            r["confusion"] = confusion_matrix(yte, pred, labels=res["labels"]).tolist()
        res["models"][mname] = r
    # char n-grams
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=300_000, sublinear_tf=True)
    Ctr, Cte = cv.fit_transform(Xtr_t), cv.transform(Xte_t)
    m = LogisticRegression(C=4.0, max_iter=300).fit(Ctr, ytr)
    res["models"]["char_logreg"] = {"acc": round(accuracy_score(yte, m.predict(Cte)), 4)}
    # learning curve for logreg on words
    lc = {}
    for n in (100, 300, 1000, 3000, len(ytr)):
        mm = LogisticRegression(C=4.0, max_iter=300).fit(Xtr[:n], ytr[:n])
        lc[n] = round(accuracy_score(yte, mm.predict(Xte)), 4)
    res["learning_curve_logreg_acc"] = lc
    # interpretable top words (word unigrams, separate small vectoriser)
    tv = TfidfVectorizer(max_features=50_000, sublinear_tf=True, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
    W = tv.fit_transform(Xtr_t)
    mm = LogisticRegression(C=4.0, max_iter=300).fit(W, ytr)
    vocab = np.array(tv.get_feature_names_out())
    coefs = mm.coef_ if not binary else np.vstack([-mm.coef_[0], mm.coef_[0]])
    res["top_words"] = {str(lab): vocab[np.argsort(-coefs[i])[:20]].tolist() for i, lab in enumerate(mm.classes_)}
    res["elapsed_s"] = round(time.time() - t0, 1)
    (out / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(name, {k: v["acc"] for k, v in res["models"].items()}, "curve", lc, f"{res['elapsed_s']}s", flush=True)
    return res


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    docs = {s: sample(s, N_PER, seed=i) for i, s in enumerate(SOURCES)}
    print("sampled", {s: len(v) for s, v in docs.items()}, flush=True)
    summary = {}
    summary["source7"] = run_task("source7", docs, out, binary=False)["models"]
    summary["source7_short"] = run_task("source7_short", {s: [d[:200] for d in v] for s, v in docs.items()},
                                        out, binary=False)["models"]
    summary["edu"] = run_task("edu", {1: docs["fineweb_edu"], 0: docs["dclm_baseline"]}, out, binary=True)["models"]
    summary["dclm_filter"] = run_task("dclm_filter", {1: docs["dclm_qc7_fw3_exact"], 0: docs["dclm_baseline"]},
                                      out, binary=True)["models"]
    (out / "result.json").write_text(json.dumps({"labels": SOURCES, "summary": summary}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
