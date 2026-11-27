"""Discover narrative themes using centroid terms and cosine silhouette."""
import json

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .baseline import tickets
from .common import CFG, ROOT, database
from .features import vectorizer


def cluster() -> None:
    """Choose k on a fixed sample, persist assignments and export descriptions."""
    rows = tickets()
    tfidf = vectorizer()
    vectors = tfidf.fit_transform(rows.text)
    scores, models = {}, {}
    for k in CFG["k"]:
        fit = KMeans(n_clusters=k, random_state=CFG["seed"], n_init=10).fit(vectors)
        scores[k] = silhouette_score(vectors, fit.labels_, metric="cosine",
                                     sample_size=min(len(rows), CFG["silhouette_sample"]),
                                     random_state=CFG["seed"])
        models[k] = fit
    best = models[max(scores, key=scores.get)]
    vocab = tfidf.get_feature_names_out()
    descriptions = []
    curated = ROOT / "reports/theme_names.json"
    names = json.loads(curated.read_text()) if curated.exists() else {}
    for i, center in enumerate(best.cluster_centers_):
        terms = vocab[center.argsort()[-10:][::-1]].tolist()
        key = ", ".join(terms)
        name = names.get(key, " / ".join(terms[:3]).title())
        descriptions.append({"cluster": i, "name": name, "terms": key})
    with database() as db:
        db.execute("DELETE FROM clusters")
        db.executemany("INSERT INTO clusters VALUES (?,?,?)",
                       [(tid, int(i), descriptions[i]["name"])
                        for tid, i in zip(rows.index, best.labels_)])
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    pd.DataFrame(descriptions).to_csv(out / "themes.csv", index=False)
    (out / "silhouette.json").write_text(json.dumps(scores, indent=2))
    print(pd.DataFrame(descriptions).to_string(index=False))


if __name__ == "__main__":
    cluster()
