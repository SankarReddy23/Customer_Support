"""Probability ranking and transactional prediction logging."""
import hashlib

from sklearn.pipeline import Pipeline

from .common import database


def predict(model: Pipeline, version: str, texts: list[str]) -> list[dict]:
    """Rank product probabilities and persist a hash of each accepted input."""
    results, logs = [], []
    for text, probs in zip(texts, model.predict_proba(texts)):
        top = [{"category": str(model.classes_[i]), "probability": float(probs[i])}
               for i in probs.argsort()[-3:][::-1]]
        result = {"category": top[0]["category"], "confidence": top[0]["probability"],
                  "top_3": top}
        results.append(result)
        logs.append((hashlib.sha256(text.encode()).hexdigest(), result["category"],
                     result["confidence"], version))
    with database() as db:
        db.executemany("INSERT INTO predictions(hash,category,confidence,version) "
                       "VALUES (?,?,?,?)", logs)
    return results
