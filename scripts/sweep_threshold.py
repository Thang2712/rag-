"""Find the best handoff threshold on eval/questions.csv.

Retrieves once per question, then tries every useful threshold offline for
two signals:
  - dense : best bge-m3 cosine score among the candidates
  - final : docs[0]["score"] (reranker score when USE_RERANKER=1)

Configs are ranked by COST = 2 * missed + 1 * wrong, because letting an
unanswerable question reach the LLM is worse than an unnecessary handoff.

Usage:
    python -m scripts.sweep_threshold
"""

import csv

from app import config
from app.retriever import retrieve

QUESTION_FILE = "eval/questions.csv"
MISSED_WEIGHT = 2   # should hand off, but bot answered
WRONG_WEIGHT = 1    # had an answer, but bot handed off


def load_scores() -> list[dict]:
    with open(QUESTION_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    data = []
    for row in rows:
        docs = retrieve(row["question"])
        data.append({
            "question": row["question"],
            "should": row["should_handoff"] == "yes",
            "dense": max((d["dense_score"] for d in docs), default=0.0),
            "final": docs[0]["score"] if docs else 0.0,
        })
    return data


def evaluate(data: list[dict], key: str, t: float) -> tuple[int, int, int]:
    """Return (correct, missed, wrong) for rule: handoff if data[key] < t."""
    correct = missed = wrong = 0
    for d in data:
        predicted = d[key] < t
        if predicted == d["should"]:
            correct += 1
        elif d["should"]:
            missed += 1
        else:
            wrong += 1
    return correct, missed, wrong


def candidate_thresholds(values: list[float]) -> list[float]:
    """Midpoints between consecutive observed scores: every threshold that can change a decision."""
    v = sorted(set(values))
    return [v[0] - 1e-6] + [(a + b) / 2 for a, b in zip(v, v[1:])] + [v[-1] + 1e-6]


def report(data: list[dict], key: str) -> None:
    n = len(data)
    rows = []
    for t in candidate_thresholds([d[key] for d in data]):
        c, mi, wr = evaluate(data, key, t)
        rows.append((MISSED_WEIGHT * mi + WRONG_WEIGHT * wr, -c, t, c, mi, wr))
    rows.sort()
    print(f"\nSignal '{key}' - best by cost (2*missed + wrong):")
    for cost, _, t, c, mi, wr in rows[:5]:
        print(f"  t={t:.4f}  {c}/{n} ({c / n:.0%})  missed={mi}  wrong={wr}  cost={cost}")


def report_combined(data: list[dict]) -> None:
    """Rule C: hand off only if BOTH the reranker AND the dense score are low."""
    n = len(data)
    rows = []
    for t in candidate_thresholds([d["final"] for d in data]):
        for dt in candidate_thresholds([d["dense"] for d in data]):
            correct = missed = wrong = 0
            for d in data:
                predicted = d["final"] < t and d["dense"] < dt
                if predicted == d["should"]:
                    correct += 1
                elif d["should"]:
                    missed += 1
                else:
                    wrong += 1
            cost = MISSED_WEIGHT * missed + WRONG_WEIGHT * wrong
            rows.append((cost, -correct, t, dt, correct, missed, wrong))
    rows.sort()
    print("\nRule C: final < t AND dense < d - best by cost:")
    for cost, _, t, dt, c, mi, wr in rows[:5]:
        print(f"  t={t:.4f} d={dt:.3f}  {c}/{n} ({c / n:.0%})  missed={mi}  wrong={wr}  cost={cost}")


def main() -> None:
    data = load_scores()
    print(f"USE_RERANKER={config.USE_RERANKER}  current SCORE_THRESHOLD={config.SCORE_THRESHOLD}")
    report(data, "dense")
    if config.USE_RERANKER:
        report(data, "final")
        report_combined(data)

    key = "final" if config.USE_RERANKER else "dense"
    print(f"\nScore distribution by '{key}':")
    for d in sorted(data, key=lambda d: d[key]):
        tag = "HANDOFF" if d["should"] else "answer "
        print(f"  {d[key]:.4f}  dense {d['dense']:.3f}  {tag}  {d['question']}")


if __name__ == "__main__":
    main()
