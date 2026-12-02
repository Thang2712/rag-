import csv 

from app import config 
from app.retriever import retrieve

QUESTION_FILE = "eval/questions.csv"

def load_questions() -> list[dict]: 
    with open(QUESTION_FILE, encoding="utf-8") as f: 
        return list(csv.DictReader(f))


def evaluate_one(row: dict) -> dict:
    docs = retrieve(row["question"])
    top_score = docs[0]["score"] if docs else 0.0 
    retrieved_ids = [d["doc_id"] for d in docs]

    expected = row["expected_doc_id"]                      # e.g. "policy-contact|policy-night-gate"
    acceptable = set(expected.split("|")) if expected else set()
    should_handoff = row["should_handoff"] == "yes"
    predicted_handoff = top_score < config.SCORE_THRESHOLD

    hit_at_1 = bool(retrieved_ids) and retrieved_ids[0] in acceptable
    hit_at_4 = bool(acceptable & set(retrieved_ids))

    handoff_ok  = predicted_handoff == should_handoff

    return {
        "question": row["question"], 
        "expected": expected, 
        "retrieved_ids": retrieved_ids, 
        "top_score": top_score, 
        "hit_at_1": hit_at_1, 
        "hit_at_4": hit_at_4, 
        "handoff_ok": handoff_ok, 
        "should_handoff": should_handoff, 
    }

def main() -> None: 
    rows = load_questions()
    results = [evaluate_one(r) for r in rows]

    with_doc = [r for r in results if r["expected"]]
    hit1 = sum(r["hit_at_1"] for r in with_doc)
    hit4 = sum(r["hit_at_4"] for r in with_doc)
    handoff = sum(r["handoff_ok"] for r in results)

    print(f"Threshold: {config.SCORE_THRESHOLD}")
    print(f"Retrieval@1: {hit1}/{len(with_doc)} ({hit1 / len(with_doc):.0%})")
    print(f"Retrieval@4: {hit4}/{len(with_doc)} ({hit4 / len(with_doc):.0%})")
    print(f"Handoff OK:  {handoff}/{len(results)} ({handoff / len(results):.0%})")


    print("\n---Retrieval failures (top-1 wrong) ---\n")
    for r in with_doc: 
        if not r["hit_at_1"]:
            top = r["retrieved_ids"][0] if r["retrieved_ids"] else "-"
            print(f"[{r['top_score']:.3f}] {r['question']}")
            print(f"        expected: {r['expected']}  |  got: {top}")

    print("\n---Handoff Failures ---")
    for r in results: 
        if not r["handoff_ok"]: 
            kind = "missed handoff" if r["should_handoff"] else "wrong handoff"
            print(f"[{r['top_score']:.3f}] {kind}: {r['question']}")
if __name__ == "__main__": 
    main()