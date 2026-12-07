"""Create a separate single-answer HanDyVQA test subset without copying videos."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

from gu_sft.infer import read_prompts
from scripts.prepare_handyvqa_test import digest, read_jsonl, validate_questions, write_json, write_jsonl


def balanced_sample(rows, total, seed):
    classes = sorted({q['question_type'] for q in rows})
    if type(total) is not int or total < 1 or not classes or total % len(classes):
        raise ValueError('Total must be positive and divisible by the number of classes')
    per_class = total // len(classes)
    rng = random.Random(seed)
    selected = []
    for category in classes:
        candidates = sorted((q for q in rows if q['question_type'] == category), key=lambda q: q['question_id'])
        if len(candidates) < per_class:
            raise ValueError(f'Not enough single-answer candidates in {category}')
        selected.extend(rng.sample(candidates, per_class))
    # Fix the order independently of source order; the sample is without replacement.
    return sorted(selected, key=lambda q: q['question_id']), dict(
        method='equal_class_random_without_replacement', seed=seed, total=total,
        per_class=per_class, classes=classes, candidate_order='question_id')


def domain_sample(rows, total, seed, in_domain_classes, other_percent=50):
    """Random sampling with a specified domain mix, balanced within each group."""
    classes = sorted({q['question_type'] for q in rows})
    inside = sorted(set(in_domain_classes))
    outside = sorted(set(classes) - set(inside))
    if (type(total) is not int or total < 1 or type(other_percent) is not int
            or not 0 < other_percent < 100 or not inside or not outside
            or not set(inside) <= set(classes) or len(inside) != len(in_domain_classes)):
        raise ValueError('Require a positive total, a percentage in (0,100), and two disjoint nonempty domain groups')
    other_total = (total * other_percent + 50) // 100
    totals = {'other': other_total, 'in_domain': total - other_total}
    groups = {'other': outside, 'in_domain': inside}
    quotas = {}
    # Use a separate stream for quota remainders, keeping sampling independent.
    allocation_rng = random.Random(seed)
    for name, categories in groups.items():
        base, extra = divmod(totals[name], len(categories))
        if base < 1:
            raise ValueError('Total is too small to represent every category in both domain groups')
        remainder_order = categories.copy()
        allocation_rng.shuffle(remainder_order)
        quotas.update({category: base + (category in remainder_order[:extra]) for category in categories})
    rng = random.Random(seed)
    selected = []
    for category in classes:
        candidates = sorted((q for q in rows if q['question_type'] == category), key=lambda q: q['question_id'])
        if len(candidates) < quotas[category]:
            raise ValueError(f'Not enough single-answer candidates in {category}')
        selected.extend(rng.sample(candidates, quotas[category]))
    return sorted(selected, key=lambda q: q['question_id']), dict(
        method='domain_stratified_random_without_replacement', seed=seed, total=total,
        classes=classes, in_domain_classes=inside, other_classes=outside,
        requested_other_percent=other_percent, group_counts=totals,
        realized_other_percent=100 * other_total / total, category_counts=quotas,
        candidate_order='question_id', group_rounding='nearest_integer_half_up',
        within_group_allocation='equal_counts_with_seeded_remainder')


def prepare(source, output, balanced_total=None, seed=42, *, domain_total=None,
            in_domain_classes=None, other_percent=50, keep_multiple_answers=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Output already exists; choose a new subset directory")
    if balanced_total is not None and domain_total is not None:
        raise ValueError('Choose balanced sampling or domain sampling, not both')
    if (domain_total is None) != (in_domain_classes is None):
        raise ValueError('Domain sampling requires both total and in-domain classes')
    preparation = json.loads((source / "preparation.json").read_text())
    # Check the source bundle before filtering, including records to be excluded.
    for name, expected in preparation["output_sha256"].items():
        if Path(name).name != name or digest(source / name) != expected:
            raise ValueError(f"Source checksum mismatch: {name}")
    questions = read_jsonl(source / "test.jsonl")
    dataset_split = preparation.get('dataset_split', 'test')
    ids = validate_questions(questions, expected_split=dataset_split)
    prompts = read_jsonl(source / "test_prompts.jsonl")
    media = read_jsonl(source / "media_manifest.jsonl")
    labels = json.loads((source / "labels.json").read_text())
    by_id = {q["question_id"]: q for q in questions}
    for name, rows in (("prompts", prompts), ("media", media)):
        if len(rows) != len(ids) or {r["question_id"] for r in rows} != ids:
            raise ValueError(f"Duplicate or mismatched {name} IDs")
    if set(labels) != ids:
        raise ValueError("Label IDs do not match annotations")
    allowed = {"question_id", "question_type", "video_id", "narration_uid", "system",
               "instruction", "input", "options", "history"}
    for p in prompts:
        q = by_id[p["question_id"]]
        if set(p) != allowed or p["history"] != []:
            raise ValueError(f"Unexpected prompt fields/history: {p['question_id']}")
        embedded = json.loads(p["instruction"].rsplit("\n\n", 1)[1])
        if embedded != {k: q[k] for k in ("question", "options")}:
            raise ValueError(f"Prompt question/options mismatch: {q['question_id']}")
        if any(p[k] != q[k] for k in ("question_type", "video_id", "narration_uid", "options", "input")):
            raise ValueError(f"Prompt metadata mismatch: {q['question_id']}")
        if labels[q["question_id"]] != q["answer_idx"]:
            raise ValueError(f"Label mismatch: {q['question_id']}")
    read_prompts(source / "test_prompts.jsonl", stage="segment", check_media=True)
    kept = [q for q in questions if keep_multiple_answers or len(q["answer_idx"]) == 1]
    if not kept:
        raise ValueError("No single-answer questions remain")
    sampling = None
    if balanced_total is not None:
        kept, sampling = balanced_sample(kept, balanced_total, seed)
    elif domain_total is not None:
        kept, sampling = domain_sample(kept, domain_total, seed, in_domain_classes, other_percent)
    kept_ids = {q["question_id"] for q in kept}
    kept_media = []
    for m in media:
        q = by_id[m["question_id"]]
        video = (source / m["video_path"]).resolve()
        if (str(video) != q["input"] or m["sha256"] != q["video_sha256"]
                or video.stat().st_size != m["bytes"]):
            raise ValueError(f"Video metadata mismatch: {q['question_id']}")
        if q["question_id"] in kept_ids:
            kept_media.append(dict(m, video_path=str(video)))
    # Absolute paths retain the original verified media; the full set is untouched.
    kept = [dict(q, video_path=q["input"]) for q in kept]
    output.mkdir(parents=True)
    write_jsonl(output / "test.jsonl", kept)
    write_jsonl(output / "test_prompts.jsonl", [p for p in prompts if p["question_id"] in kept_ids])
    write_jsonl(output / "media_manifest.jsonl", kept_media)
    write_json(output / "labels.json", {q["question_id"]: q["answer_idx"] for q in kept})
    excluded = [{"question_id": q["question_id"], "question_type": q["question_type"],
                 "answer_idx": q["answer_idx"], "reason": "multiple_accepted_answers"
                 if not keep_multiple_answers and len(q['answer_idx']) != 1 else ('not_selected_by_domain_sampling'
                 if domain_total is not None else 'not_selected_by_balanced_sampling')}
                for q in questions if q["question_id"] not in kept_ids]
    write_jsonl(output / "excluded_questions.jsonl", excluded)
    names = ("test.jsonl", "test_prompts.jsonl", "media_manifest.jsonl", "labels.json", "excluded_questions.jsonl")
    result = {"status": "complete", "subset": 'all_answers' if keep_multiple_answers else 'single_answer_only', "official_full_test": False,
              "dataset_split": dataset_split,
              "source": str(source), "source_preparation_sha256": digest(source / "preparation.json"),
              "filter": 'none: all accepted answers retained' if keep_multiple_answers else "len(answer_idx) == 1", "source_questions": len(questions),
              "retained_questions": len(kept), "excluded_questions": len(excluded),
              "excluded_multiple_answer_questions": sum(not keep_multiple_answers and len(q['answer_idx']) != 1 for q in questions)
                  + preparation.get('excluded_multiple_answer_questions', preparation.get('excluded_questions', 0)
                                    if preparation.get('subset') == 'single_answer_only' and not preparation.get('sampling') else 0),
              "retained_categories": dict(Counter(q["question_type"] for q in kept)),
              "retained_multiple_answer_questions": sum(len(q['answer_idx'])>1 for q in kept),
              "excluded_categories": dict(Counter(q["question_type"] for q in excluded)),
              "option_counts": dict(Counter(len(q["options"]) for q in kept)),
              "media_copied": False, "prompt_context": "empty_history_first_tool_turn",
              "output_sha256": {name: digest(output / name) for name in names}}
    if sampling:
        result['sampling'] = sampling
    # Written last: consumers require this completion manifest.
    write_json(output / "preparation.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--balanced-total', type=int, help='Uniform random sample with equal counts per class')
    group.add_argument('--domain-total', type=int, help='Random sample with a specified other/in-domain mix')
    parser.add_argument('--in-domain-classes', nargs='+', help='Categories represented in policy SFT training')
    parser.add_argument('--other-percent', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--keep-multiple-answers', action='store_true',
                        help='Sample from all questions and preserve every official accepted answer')
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_dir, args.output_dir, args.balanced_total, args.seed,
                            domain_total=args.domain_total, in_domain_classes=args.in_domain_classes,
                            other_percent=args.other_percent,keep_multiple_answers=args.keep_multiple_answers), indent=2))


if __name__ == "__main__":
    main()
