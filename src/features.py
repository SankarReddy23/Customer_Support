"""Sparse narrative features shared by modeling and discovery."""
import re

from sklearn.feature_extraction.text import TfidfVectorizer

from .common import CFG


def normalize(text: str) -> str:
    """Remove common CFPB redaction placeholders and lowercase the narrative."""
    return re.sub(r"\bx{2,}\b|\d+", " ", text.lower())


def vectorizer() -> TfidfVectorizer:
    """Construct an unfitted word TF-IDF transformer."""
    return TfidfVectorizer(preprocessor=normalize, stop_words="english",
                           sublinear_tf=True, max_features=CFG["features"])
