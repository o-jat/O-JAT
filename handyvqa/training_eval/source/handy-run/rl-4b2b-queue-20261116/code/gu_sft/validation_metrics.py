"""Reward-oriented HanDyVQA validation using recorded histories, never tools."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re

from .data import STAGES, read_data, tagged_json, validate_answer, question_options
from .evaluate import score
from .infer import parse_prediction
from .prepare import sha256


def binary_auroc(labels, values):
    """WMW AUROC with half credit for ties; single-class results are undefined."""
    if len(labels) != len(values) or any(y not in (0, 1) for y in labels):
        raise ValueError("Invalid AUROC inputs")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("Nonfinite AUROC score")
    positive = [v for y, v in zip(labels, values) if y]
    negative = [v for y, v in zip(labels, values) if not y]
    if not positive or not negative:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in positive for n in negative) / (len(positive) * len(negative))


def format_checks(text, row):
    stage = row["_stage"]
    tag = "answer" if stage == "answer" else "tool"
    think = bool(re.search(r"<think>.*?</think>", text, re.S))
    payload_tag = bool(re.search(fr"<{tag}>.*?</{tag}>", text, re.S))
    envelope = bool(re.fullmatch(fr"\s*<think>\s*\S.*?</think>\s*<{tag}>.*?</{tag}>\s*", text, re.S))
    envelope = envelope and all(text.count(t) == 1 for t in ("<think>", "</think>", f"<{tag}>", f"</{tag}>"))
    other = "tool" if tag == "answer" else "answer"
    envelope = envelope and f"<{other}>" not in text and f"</{other}>" not in text
    payload, schema, sequence, arguments = None, False, False, False
    try:
        payload = tagged_json(text, tag)
    except (ValueError, TypeError):
        pass
    if payload is not None:
        if tag == "answer":
            try:
                options = question_options(row)
                validate_answer(payload, len(options) if options else None)
                schema = bool(payload["report"].strip())
            except (ValueError, KeyError, TypeError):
                pass
        else:
            schema = payload.get("name") in STAGES[:-1] and isinstance(payload.get("arguments"), dict)
            sequence = payload.get("name") == stage
            arguments = schema and sequence and payload["arguments"] == tagged_json(row["output"], "tool")["arguments"]
    result = dict(think_tag=think, payload_tag=payload_tag, envelope_format=envelope,
                  json_object=payload is not None, schema_valid=schema,
                  strict_format=envelope and schema)
    if tag == "tool":
        result.update(tool_sequence_correct=sequence, tool_arguments_exact_match=arguments)
        json_reward = 1.0 if schema else 0.5 if payload is not None else 0.0
        result["adapted_tool_reward"] = 0.4 * (think and payload_tag) + 0.3 * json_reward + 0.3 * sequence
    else:
        required = {"report", "answer", "confidence"}
        fields = len(required & set(payload or {})) / len(required)
        result["adapted_answer_format_reward"] = 0.3 * think + 0.3 * payload_tag + 0.4 * fields
    return result


def analyze(rows, predictions):
    gold = {(r["question_id"], r["_stage"]): r for r in rows}
    if len(gold) != len(rows):
        raise ValueError("Duplicate reference question/stage")
    found = {}
    for pred in predictions:
        key = (pred.get("question_id"), pred.get("stage"))
        if key not in gold or key in found:
            raise ValueError(f"Unexpected or duplicate prediction: {key}")
        if pred.get("context") != "supplied_history" or pred.get("instruction") != gold[key]["instruction"]:
            raise ValueError(f"Prediction context/question mismatch: {key}")
        found[key] = pred
    result = score(rows, [p for p in predictions if p["stage"] == "answer"])
    groups, detailed, answer_pairs = {}, [], []
    auc_labels, auc_scores = [], []
    for row in rows:
        pred = found.get((row["question_id"], row["_stage"]))
        text = pred.get("response", "") if pred else ""
        checks = format_checks(text, row)
        stats = groups.setdefault(row["_stage"], dict(total=0, received=0, sums=defaultdict(float)))
        stats["total"] += 1
        stats["received"] += int(pred is not None)
        for key, value in checks.items():
            stats["sums"][key] += value
        detail = dict(question_id=row["question_id"], stage=row["_stage"], received=pred is not None, **checks)
        if row["_stage"] == "answer":
            reference = tagged_json(row["output"], "answer")
            parsed, correct = None, False
            try:
                parsed = parse_prediction(text, row)
                correct = parsed["answer"] == reference["answer"]
            except (ValueError, TypeError, AttributeError):
                pass
            report = parsed["report"].strip() if parsed else ""
            answered = parsed is not None and parsed["answer"] is not None
            if answered:
                auc_labels.append(int(correct))
                auc_scores.append(parsed["confidence"])
            detail.update(correct=correct, strict_format_and_correct=checks["strict_format"] and correct,
                          confidence=parsed["confidence"] if parsed else None,
                          predicted_answer=parsed["answer"] if parsed else None,
                          gold_answer=reference["answer"])
            answer_pairs.append(dict(question_id=row["question_id"], reference=reference["report"], candidate=report))
        detailed.append(detail)
    for stage, stats in groups.items():
        stats["rates"] = {k: v / stats["total"] for k, v in stats.pop("sums").items()}
    auc = binary_auroc(auc_labels, auc_scores)
    result.update(format_by_stage=groups, per_example=detailed,
                  accuracy=result["metrics"]["overall"]["accuracy"],
                  strict_format_and_correct_accuracy=sum(x.get("strict_format_and_correct", False) for x in detailed) / len(answer_pairs),
                  confidence_correctness_auroc=dict(value=auc, scored=len(auc_labels), total=len(answer_pairs),
                      correct=sum(auc_labels), incorrect=len(auc_labels)-sum(auc_labels),
                      distinct_confidence_scores=len(set(auc_scores)),
                      definition="P(confidence(correct)>confidence(incorrect)) + half credit for ties",
                      population="Valid non-abstaining final answers; missing/invalid/abstaining outputs excluded and counted in coverage",
                      undefined_reason="Only one correctness class is present" if auc is None else None),
                  reward_alignment=dict(source="TubeletGraph/rl.py", tool_weights=[0.4, 0.3, 0.3],
                      answer_format_weights=[0.3, 0.3, 0.4],
                      answer_required_fields=["report", "answer", "confidence"],
                      excluded_vad_only_terms=["anomaly presence/frame IoU", "six anomaly reasoning headings"]))
    return result, answer_pairs


def text_metrics(pairs, roberta_path, bert_path, device):
    import torch
    from bert_score import BERTScorer
    from transformers import AutoTokenizer, AutoModel
    available = [i for i, pair in enumerate(pairs) if pair["candidate"].strip()]
    values = [dict(precision=0.0, recall=0.0, f1=0.0, legacy_bert_cls_cosine=0.0) for _ in pairs]
    scorer = BERTScorer(model_type=str(roberta_path), num_layers=17, lang="en", device=device,
                        batch_size=8, nthreads=2, idf=False, rescale_with_baseline=False, use_fast_tokenizer=False)
    if available:
        precision, recall, f1 = scorer.score([pairs[i]["candidate"] for i in available],
                                            [pairs[i]["reference"] for i in available])
        for j, i in enumerate(available):
            values[i].update(precision=float(precision[j]), recall=float(recall[j]), f1=float(f1[j]))
    score_hash = scorer.hash
    del scorer
    if device == "cuda":
        torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(bert_path, local_files_only=True)
    model = AutoModel.from_pretrained(bert_path, local_files_only=True).to(device).eval()
    for start in range(0, len(available), 16):
        indices = available[start:start+16]
        texts = [pairs[i]["candidate"] for i in indices] + [pairs[i]["reference"] for i in indices]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        with torch.inference_mode():
            vectors = model(**encoded).last_hidden_state[:, 0, :]
        vectors = vectors / (vectors.norm(dim=1, keepdim=True) + 1e-9)
        cosine = (vectors[:len(indices)] * vectors[len(indices):]).sum(dim=1).cpu().tolist()
        for i, value in zip(indices, cosine):
            values[i]["legacy_bert_cls_cosine"] = value
    del model
    average = {key: sum(value[key] for value in values) / len(values) for key in values[0]}
    return dict(**average, scored_reports=len(available), total_reports=len(pairs),
                missing_or_invalid_report_policy="Zero score; retained in all-question average",
                text_fields="generated answer.report versus distilled reference answer.report",
                bertscore=dict(model=json.loads((Path(roberta_path)/"metric_model_source.json").read_text()),
                    num_layers=17, idf=False, rescale_with_baseline=False, use_fast_tokenizer=False, hash=score_hash),
                legacy_bert=dict(model=json.loads((Path(bert_path)/"metric_model_source.json").read_text()),
                    method="Final-layer CLS cosine, max_length=128; same embedding method as TubeletGraph/eval_general.py"),
                per_question=[dict(question_id=pair["question_id"], **value) for pair,value in zip(pairs,values)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--roberta-model", required=True)
    p.add_argument("--bert-model", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    target = Path(args.output)
    if target.exists():
        raise FileExistsError(target)
    rows = read_data(args.data)
    predictions = [json.loads(line) for line in Path(args.predictions).read_text().splitlines() if line.strip()]
    result, pairs = analyze(rows, predictions)
    result["report_similarity"] = text_metrics(pairs, args.roberta_model, args.bert_model, args.device)
    result["sha256"] = {"data": sha256(args.data), "predictions": sha256(args.predictions),
                        "reward_source": sha256(Path(__file__).resolve().parents[1]/"TubeletGraph/rl.py")}
    result["source_files"] = dict(data=str(Path(args.data).resolve()), predictions=str(Path(args.predictions).resolve()))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"accuracy": result["accuracy"], "confidence_correctness_auroc": result["confidence_correctness_auroc"],
                      "bertscore_f1": result["report_similarity"]["f1"],
                      "legacy_bert_cls_cosine": result["report_similarity"]["legacy_bert_cls_cosine"],
                      "format_by_stage": result["format_by_stage"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
