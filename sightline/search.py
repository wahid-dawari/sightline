import json
from pathlib import Path

from .describe import match, parse_query

MIN_SCORE = 0.3


def search(folder: str | Path, text: str) -> dict:
    """Rank the people in a saved run by how well they fit a description."""
    query = parse_query(text)
    people = json.loads((Path(folder) / "results.json").read_text())["people"]
    scored = [{**p, "score": round(match(query, p["upper"], p["lower"], p["items"]), 2)} for p in people]
    hits = sorted((p for p in scored if p["score"] >= MIN_SCORE), key=lambda p: -p["score"])
    return {"people": hits, "ignored": list(query.ignored),
            "understood": bool(query.upper or query.lower or query.items)}
