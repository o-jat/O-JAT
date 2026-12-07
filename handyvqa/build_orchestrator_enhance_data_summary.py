#!/usr/bin/env python3
"""Build an experimental, lossy SFT dataset with an overall track description.

Use only the existing track structured state for the track observation.
Remove clip lists, exact timestamps, and detailed interaction lists from SFT history.
Summarization preserves source files, prompts, and selected assistant targets.
This summary cannot restore the removed detail and does not call a model.
"""
import argparse
import copy
from pathlib import Path

import build_orchestrator_enhance_data as legacy
from task_data import atomic_text, dumps, loads, validate
from sft_templates import DEFAULT_SEED, add_template_arguments, template_metadata


def _paths(input_path, output_path, original_output=None):
    source, target = Path(input_path).resolve(), Path(output_path).resolve()
    original = Path(original_output).resolve() if original_output is not None else None
    paths = [source, target] + ([original] if original is not None else [])
    if len(set(paths)) != len(paths):
        raise ValueError("Input and output paths must differ")
    for path in paths[1:]:
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}. Choose a new output path")
    return source, target, original


def _jsonl(samples):
    return "".join(dumps(sample) + "\n" for sample in samples)


def overall_description(state):
    validate(state, "state")
    parts = []
    for field, label in (("target_entity", "Target"), ("state_before", "Before"),
                         ("motion_or_interaction", "Action or interaction"), ("observed_state", "Observation"),
                         ("state_after", "After"), ("state_change", "Overall change")):
        value = state[field]
        if value is None:
            continue
        value = value.strip()
        parts.append(f"{label}: {value}" + ("" if value.endswith((".", "!", "?")) else "."))
    return {"overall_description": " ".join(parts), "transition_status": state["transition_status"]}


def summarize_samples(samples):
    result = copy.deepcopy(samples)
    removed_changes = removed_interactions = 0
    for sample in result:
        if len(sample["history"]) < 3:
            continue
        text = sample["history"][2][1]
        prefix, suffix = "<information>", "</information>"
        if not text.startswith(prefix) or not text.endswith(suffix):
            raise ValueError("The track observation must use information tags")
        evidence = loads(text[len(prefix):-len(suffix)])
        summary = overall_description(evidence["structured_state"])
        removed_changes += len(evidence["state_changes"])
        removed_interactions += len(evidence["identified_events"])
        sample["history"][2][1] = prefix + dumps(summary) + suffix
    return result, removed_changes, removed_interactions


def make_samples(row, base, *, template_mode="varied", seed=DEFAULT_SEED):
    return summarize_samples(legacy.make_samples(row, base, template_mode=template_mode, seed=seed))[0]


def create_multi_round_dataset(input_jsonl, output_jsonl, *, original_output=None,
                               template_mode="varied", seed=DEFAULT_SEED):
    templates = template_metadata(template_mode, seed)
    source, target, original_target = _paths(input_jsonl, output_jsonl, original_output)
    original_samples, summary_samples, seen, excluded = [], [], set(), 0
    removed_changes = removed_interactions = 0
    for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = loads(line)
            if row.get("split") != "train" or row.get("status") != "accepted":
                excluded += 1
                continue
            qid = row.get("question_id")
            if not qid or qid in seen:
                raise ValueError("Missing or duplicate question_id")
            old = legacy.make_samples(row, source.parent, template_mode=template_mode, seed=seed)
            new, changes, interactions = summarize_samples(old)
            original_samples.extend(old)
            summary_samples.extend(new)
            removed_changes += changes
            removed_interactions += interactions
            seen.add(qid)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise ValueError(f"Input line {number}: {exc}") from exc
    if not summary_samples:
        raise ValueError("No accepted training samples. No output file was written")
    old_text, new_text = _jsonl(original_samples), _jsonl(summary_samples)
    atomic_text(target, new_text)
    if original_target is not None:
        atomic_text(original_target, old_text)
    return {"videos": len(seen), "sft_samples": len(summary_samples), "excluded": excluded,
            "original_bytes": len(old_text.encode()), "summary_bytes": len(new_text.encode()),
            "lossless": False, "summary_source": "track.structured_state",
            "removed_state_change_records": removed_changes, "removed_interaction_records": removed_interactions,
            "output": str(target), "original_output": str(original_target) if original_target is not None else None, **templates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input_path", required=True)
    parser.add_argument("-o", "--output_path", required=True)
    parser.add_argument("--original-output", help="Also write full-evidence samples with the same selected templates to a new file")
    add_template_arguments(parser)
    args = parser.parse_args()
    print(dumps(create_multi_round_dataset(args.input_path, args.output_path,
                                         original_output=args.original_output,
                                         template_mode=args.template_mode, seed=args.seed), indent=2))
