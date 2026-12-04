"""Score final-answer generations against a prepared HanDyVQA split."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from .data import read_data, tagged_json
from .infer import parse_prediction
from .prepare import sha256


def score(rows, predictions):
    gold = {}
    for row in rows:
        if row["_stage"] != "answer":
            continue
        qid = row.get("question_id")
        if not qid or qid in gold:
            raise ValueError("Gold answers require unique question_id metadata")
        gold[qid] = row
    if not gold:
        raise ValueError("No gold final answers")
    by_id = {}
    for pred in predictions:
        if pred.get("stage") != "answer" or pred.get("context") != "supplied_history":
            raise ValueError("Expected final-answer predictions with supplied_history context")
        qid = pred.get("question_id")
        if qid not in gold or qid in by_id:
            raise ValueError(f"Unexpected or duplicate prediction ID: {qid}")
        if pred.get("instruction") != gold[qid]["instruction"]:
            raise ValueError(f"Prediction question does not match gold: {qid}")
        by_id[qid] = pred
    groups = defaultdict(lambda: dict(total=0, received=0, valid=0, correct=0, abstained=0))
    failures = []
    for qid, row in gold.items():
        pred = by_id.get(qid)
        valid, correct, abstained = False, False, False
        if pred is not None:
            try:
                answer = parse_prediction(pred.get("response", ""), row)
                valid = True
                abstained = answer["answer"] is None
                correct = answer["answer"] == tagged_json(row["output"], "answer")["answer"]
            except (ValueError, TypeError, AttributeError) as exc:
                failures.append({"question_id": qid, "error": str(exc)})
        for key in ("overall", row.get("question_type", "unknown")):
            stats = groups[key]
            for field, value in (("total", 1), ("received", pred is not None),
                                 ("valid", valid), ("correct", correct), ("abstained", abstained)):
                stats[field] += int(value)
    for stats in groups.values():
        stats.update(missing=stats["total"] - stats["received"],
                     invalid=stats["received"] - stats["valid"],
                     accuracy=stats["correct"] / stats["total"],
                     format_validity=stats["valid"] / stats["received"] if stats["received"] else None,
                     coverage=stats["received"] / stats["total"])
    return {"context": "supplied_history", "end_to_end_tool_evaluation": False,
            "missing_and_invalid_count_as_incorrect": True,
            "metrics": dict(groups), "format_errors": failures}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--output", required=True, help="New metrics JSON")
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise ValueError("Metrics output already exists")
    rows = read_data(args.data, check_media=False)
    predictions = [json.loads(line) for line in Path(args.predictions).read_text().splitlines() if line.strip()]
    result = score(rows, predictions)
    result.update(data=str(Path(args.data).resolve()), predictions=str(Path(args.predictions).resolve()))
    result["sha256"] = {"data": sha256(args.data), "predictions": sha256(args.predictions)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
