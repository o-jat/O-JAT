"""Score official test/validation questions against all accepted answer indices."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from gu_sft.infer import parse_prediction
from gu_sft.rollout import parse_action
from scripts.prepare_handyvqa_test import digest, read_jsonl, validate_questions, write_json


def load_subset(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "preparation.json").read_text())
    if manifest.get("status") != "complete" or manifest.get("subset") not in ('single_answer_only','all_answers'):
        raise ValueError("Expected a completed evaluation bundle")
    for name in ("test.jsonl", "test_prompts.jsonl", "labels.json"):
        if digest(directory / name) != manifest["output_sha256"][name]:
            raise ValueError(f"Subset checksum mismatch: {name}")
    rows = read_jsonl(directory / "test.jsonl")
    ids = validate_questions(rows, expected_split=manifest.get('dataset_split', 'test'))
    if not ids or len(rows)!=manifest.get('retained_questions',len(rows)):
        raise ValueError('Annotation count differs from the evaluation manifest')
    if manifest['subset']=='single_answer_only' and any(len(r['answer_idx'])!=1 for r in rows):
        raise ValueError('Single-answer bundle contains multiple accepted answers')
    prompts = read_jsonl(directory / "test_prompts.jsonl")
    if len(prompts) != len(ids) or {p["question_id"] for p in prompts} != ids:
        raise ValueError("Prompt IDs do not match test annotations")
    labels = json.loads((directory / "labels.json").read_text())
    if labels != {r["question_id"]: r["answer_idx"] for r in rows}:
        raise ValueError("Labels do not match test annotations")
    return rows, {p["question_id"]: p for p in prompts}


def score(rows, prompts, predictions, context="tool_rollout", *, allow_simulation=False):
    if context not in {"tool_rollout", "video_only"}:
        raise ValueError("Unknown test evaluation context")
    dataset_split = rows[0].get('optional_split') if rows else 'test'
    ids = validate_questions(rows, expected_split=dataset_split)
    if not ids:
        raise ValueError("Evaluation scoring requires nonempty annotations")
    by_id = {}
    for p in predictions:
        if p.get('simulation_only') and not allow_simulation:
            raise ValueError('Simulated predictions cannot be scored as real evaluation')
        qid = p.get("question_id")
        if qid not in ids or qid in by_id:
            raise ValueError(f"Unknown or duplicate prediction: {qid}")
        prompt = prompts[qid]
        if (p.get("stage") != "answer" or p.get("context") != context
                or p.get("instruction") != prompt["instruction"] or p.get("input") != prompt["input"]):
            raise ValueError(f"Prediction context/question/video mismatch: {qid}")
        by_id[qid] = p
    groups = defaultdict(lambda: dict(total=0, received=0, valid=0, correct=0, abstained=0, failed=0,
                                     response_format_failures=0, samples_with_parse_failures=0, parse_failure_steps=0))
    per_question = []
    for q in rows:
        qid = q["question_id"]
        p = by_id.get(qid)
        valid = correct = abstained = False
        answer = None
        error = None
        parse_failure_steps = sum(max(1,len(event.get('parse_failures', [])))
                                  for event in (p or {}).get('trace', [])
                                  if event.get('failure_kind') == 'response_format')
        if p is not None:
            try:
                if p.get("error"):
                    raise ValueError(str(p["error"]))
                if context == 'tool_rollout':
                    kind, answer = parse_action(p.get('response', ''), len(q['options']))
                    if kind != 'answer':
                        raise ValueError('Expected a final answer, received a tool call')
                else:
                    answer = parse_prediction(p.get("response", ""), dict(prompts[qid], _stage="answer"))
                valid = True
                abstained = answer["answer"] is None
                correct = answer["answer"] in q["answer_idx"]
            except (ValueError, TypeError, AttributeError) as exc:
                error = str(exc)
        for key in ("overall", q["question_type"]):
            for field, value in (("total", 1), ("received", p is not None), ("valid", valid),
                                 ("correct", correct), ("abstained", abstained),
                                 ("failed", p is not None and bool(p.get("error"))),
                                 ("response_format_failures", p is not None and bool(p.get('error'))
                                  and p.get('failure_kind') == 'response_format')):
                groups[key][field] += int(value)
            groups[key]['samples_with_parse_failures'] += int(parse_failure_steps > 0)
            groups[key]['parse_failure_steps'] += parse_failure_steps
        per_question.append(dict(question_id=qid, correct=correct, valid=valid,
                                 prediction=answer, gold_answers=q['answer_idx'],
                                 gold_answer=q['answer_idx'][0] if len(q['answer_idx'])==1 else None,error=error,
                                 failure_kind=p.get('failure_kind') if p else None))
    for g in groups.values():
        g.update(missing=g["total"] - g["received"], invalid=g["received"] - g["valid"],
                 accuracy=g["correct"] / g["total"], coverage=g["received"] / g["total"],
                 format_validity=g["valid"] / g["received"] if g["received"] else None)
    return dict(subset='all_answers' if any(len(q['answer_idx'])>1 for q in rows) else 'single_answer_only',
                official_full_test=False, dataset_split=dataset_split, context=context,
                accuracy_rule='One predicted option is correct if it belongs to the official answer_idx list',
                simulation_only=any(p.get('simulation_only', False) for p in by_id.values()),
                missing_invalid_and_failed_count_as_incorrect=True, metrics=dict(groups),
                per_question=per_question)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--context", choices=("tool_rollout", "video_only"), default="tool_rollout")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise ValueError("Metrics output already exists")
    rows, prompts = load_subset(args.test_dir)
    result = score(rows, prompts, read_jsonl(Path(args.predictions)), args.context)
    result["sha256"] = {"test": digest(Path(args.test_dir) / "test.jsonl"),
                        "predictions": digest(args.predictions)}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "per_question"}, indent=2))


if __name__ == "__main__":
    main()
