"""Compare the active version's latest prediction mix with its training mix."""
from collections import Counter

from scipy.spatial.distance import jensenshannon

from .artifacts import active
from .common import CFG, database


def divergence(reference: dict, observed: dict) -> float:
    """Compute base-two Jensen-Shannon divergence over the union of labels."""
    labels = sorted(reference.keys() | observed.keys())
    return float(jensenshannon([reference.get(k, 0) for k in labels],
                               [observed.get(k, 0) for k in labels], base=2) ** 2)


def shifted(reference: dict, observed: dict, threshold: float) -> bool:
    """Indicate whether an observed distribution exceeds the drift threshold."""
    return divergence(reference, observed) > threshold


def monitor() -> dict:
    """Persist at most one decision per full prediction window endpoint."""
    _, meta = active()
    with database() as db:
        rows = db.execute("SELECT id,category FROM predictions WHERE version=? "
                          "ORDER BY id DESC LIMIT ?", (meta["version"], CFG["window"])).fetchall()
        if len(rows) < CFG["window"]:
            return {"status": "insufficient data", "available": len(rows)}
        score = divergence(meta["distribution"], Counter(r[1] for r in rows))
        flag = score > CFG["threshold"]
        db.execute("INSERT INTO drift(version,end_id,divergence,flagged) VALUES (?,?,?,?) "
                   "ON CONFLICT(version,end_id) DO NOTHING",
                   (meta["version"], rows[0][0], score, int(flag)))
        return {"divergence": score, "flagged": flag}


if __name__ == "__main__":
    print(monitor())
