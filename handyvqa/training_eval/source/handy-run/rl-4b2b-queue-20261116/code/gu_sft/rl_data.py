"""Legacy-v7 reward auditing, sampling, and SFT-compatible frame caching.

The active paper objective is implemented in rl_paper_rewards.py. Legacy
reward helpers remain available to reproduce records from older runs.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile
import fcntl

from TubeletGraph.vlm_response import loads as strict_json
from .data import parse_action, question_options, tagged_json, validate_answer
from .vision import VISION_DEFAULTS, make_frame_loader


def format_reward(text, tag):
    """Require exactly one think block followed by exactly one action block."""
    if not isinstance(text, str):
        return 0.0
    tags = ("<think>", "</think>", f"<{tag}>", f"</{tag}>")
    if any(text.count(t) != 1 for t in tags):
        return 0.0
    other = "answer" if tag == "tool" else "tool"
    if any(t in text for t in (f"<{other}>", f"</{other}>", "<information>", "</information>")):
        return 0.0
    return float(bool(re.fullmatch(
        rf"\s*<think>\s*\S.*?</think>\s*<{tag}>.*?</{tag}>\s*", text, re.S)))


def valid_tool_call(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("arguments"), dict):
        return False
    name, args = payload.get("name"), payload["arguments"]
    if name == "segment":
        return set(args) == {"num_scan_frames"} and type(args["num_scan_frames"]) is int and args["num_scan_frames"] > 0
    if name == "narrate":
        return (set(args) == {"objects"} and isinstance(args["objects"], list)
                and all(isinstance(x, str) and x.strip() for x in args["objects"]))
    if name == "track":
        return set(args) == {"fps"} and type(args["fps"]) is int and 2 <= args["fps"] <= 10
    return False


def history_evidence(history):
    """Validated observations from the fixed segment -> narrate -> track history.

    Recog has no prerequisites; narrate needs recognized objects; track needs
    recognized objects followed by a scene narrate. This checks available
    recorded evidence, not whether an observation is visually true.
    """
    evidence = set()
    for assistant, observation in history:
        try:
            tool = tagged_json(assistant, "tool")
            if not valid_tool_call(tool):
                continue
            raw = observation.strip()
            if raw.startswith("<information>") and raw.endswith("</information>"):
                raw = raw[len("<information>"):-len("</information>")].strip()
            value = strict_json(raw)
        except (ValueError, TypeError):
            continue
        if (tool["name"] == "segment" and isinstance(value, list) and value
                and all(isinstance(x, str) and x.strip() for x in value)):
            evidence.add("segment")
        elif (tool["name"] == "narrate" and "segment" in evidence and isinstance(value, dict)
              and isinstance(value.get("narrate"), str) and value["narrate"].strip()):
            evidence.add("narrate")
    return sorted(evidence)


def tool_reward(text, evidence, expected_tool, alpha1=0.4, alpha2=0.3,
                wrong_stage_reward=0.2):
    """Gate all credit on the evaluation parser; award partial stage credit.

    Only usable, typed calls enter the existing weighted prerequisite score.
    Recorded evidence supplies prerequisites; no final answer is required.
    """
    if not (0 <= alpha1 <= 1 and 0 <= alpha2 <= 1 and alpha1 + alpha2 <= 1):
        raise ValueError("Tool weights must be nonnegative and sum to at most one")
    if not 0 <= wrong_stage_reward < 1:
        raise ValueError("Wrong-stage tool reward must be in [0, 1)")
    if expected_tool not in ("segment", "narrate", "track"):
        raise ValueError("Missing or invalid HandVQA expected_tool metadata")
    try:
        kind, payload = parse_action(text)
    except (ValueError, TypeError):
        return 0.0
    if kind != "tool":
        return 0.0
    if payload["name"] != expected_tool:
        return float(wrong_stage_reward)
    prerequisites = {"segment": set(), "narrate": {"segment"}, "track": {"segment", "narrate"}}
    name = payload.get("name")
    order = float(isinstance(name, str) and name in prerequisites
                  and prerequisites[name].issubset(set(evidence)))
    return alpha1 + alpha2 + (1 - alpha1 - alpha2) * order


def answer_metadata(row):
    options = question_options(row)
    if not options:
        raise ValueError(f"Missing options for {row.get('question_id')}")
    target = validate_answer(tagged_json(row["output"], "answer"), len(options))
    if target["answer"] is None:
        raise ValueError("HandVQA RL requires a labeled option as ground truth")
    return target["answer"], len(options)


def answer_reward(text, gold_answer, option_count, partial_reward=0.2):
    """Gate on a usable answer; give partial credit for a valid wrong option."""
    if type(gold_answer) is not int or type(option_count) is not int:
        raise ValueError("Missing HandVQA reward metadata")
    if not 0 <= gold_answer < option_count:
        raise ValueError("Gold answer outside the options")
    if not 0 <= partial_reward < 1:
        raise ValueError("Answer partial reward must be in [0, 1)")
    try:
        kind, pred = parse_action(text, option_count)
    except (ValueError, TypeError, KeyError):
        return 0.0
    if kind != "answer" or pred["answer"] is None or not pred["report"].strip():
        return 0.0
    return 1.0 if pred["answer"] == gold_answer else float(partial_reward)


def reward_selftest():
    good = '<think>Evidence.</think><answer>{"report":"Evidence.","answer":0,"confidence":0.9}</answer>'
    assert answer_reward(good, 0, 5) == 1
    assert answer_reward(good, 1, 5) == .2
    assert answer_reward(good, 1, 5, partial_reward=0) == 0
    assert answer_reward(good.replace('"answer":0', '"answer":null'), 0, 5) == 0
    for malformed in ("", good + good, good.replace('<think>Evidence.</think>', ''),
                      good.replace('"answer":0', '"answer":true'),
                      good.replace('"confidence":0.9', '"confidence":NaN')):
        assert answer_reward(malformed, 0, 5) == 0
    track = '<think>Need states.</think><tool>{"name":"track","arguments":{"fps":4}}</tool>'
    assert abs(tool_reward(track, ["segment", "narrate"], "track") - 1) < 1e-9
    assert abs(tool_reward(track, [], "track") - .7) < 1e-9
    assert tool_reward(track.replace('"fps":4', '"fps":"4"'), ["segment", "narrate"], "track") == 0
    segment = '<think>Scan.</think><tool>{"name":"segment","arguments":{"num_scan_frames":1}}</tool>'
    assert tool_reward(segment, [], "segment") == 1
    assert tool_reward(segment.replace('</think>', '</think>assistant'), [], "segment") == 0
    assert tool_reward(segment.split('</think>')[1], [], "segment") == 0
    assert tool_reward(segment, ["segment"], "narrate") == .2
    assert tool_reward(segment, ["segment", "narrate"], "track") == .2
    for malformed in ('<tool>[]</tool>', '<tool>{"name":[]}</tool>', '<tool>null</tool>'):
        assert tool_reward(malformed, [], "segment") == 0
    print("HandVQA reward self-test passed")


def sample_questions(parsed, max_samples, answer_frac, seed, strategy="stratified"):
    """Balance question types, with each question contributing once per round.

    Fractions 1/0 select answer/tool rows even without a cap. With no cap and
    an intermediate fraction, keep all rounds; the ratio only controls a cap.
    """
    if not 0 <= answer_frac <= 1:
        raise ValueError("answer_frac must be in [0, 1]")
    groups = {}
    for entry in parsed:
        row = entry["row"]
        qid, category = row.get("question_id"), row.get("question_type")
        if not qid or category not in ("location", "parts", "process", "state"):
            raise ValueError("HandVQA rows require question_id and question_type")
        group = groups.setdefault(qid, {"category": category, "rounds": {}})
        stage = len(row.get("history", []))
        if group["category"] != category or stage in group["rounds"]:
            raise ValueError(f"Inconsistent or duplicate question round: {qid}")
        group["rounds"][stage] = entry

    eligible = [e for e in parsed if (answer_frac != 1 or e["turn_type"] == "answer")
                and (answer_frac != 0 or e["turn_type"] == "tool")]
    if max_samples <= 0:
        return eligible
    if strategy == "head":
        return eligible[:max_samples]

    rng = random.Random(seed)
    strata = {}
    for group in groups.values():
        strata.setdefault(group["category"], []).append(group)
    for category in sorted(strata):
        rng.shuffle(strata[category])
    ordered = []
    for i in range(max(map(len, strata.values()), default=0)):
        for category in sorted(strata):
            if i < len(strata[category]):
                ordered.append(strata[category][i])

    answers, tools = [], []
    for group in ordered:
        answers.extend(e for e in group["rounds"].values() if e["turn_type"] == "answer")
    # Rotate the initial tool stage across questions, then visit each remaining
    # stage. A small tool budget covers all transitions instead of only segment.
    for offset in range(3):
        for i, group in enumerate(ordered):
            entry = group["rounds"].get((i + offset) % 3)
            if entry is not None and entry["turn_type"] == "tool":
                tools.append(entry)
    n_answer = round(max_samples * answer_frac)
    selected = answers[:n_answer] + tools[:max_samples - n_answer]
    return sorted(selected, key=lambda e: e["lineno"])


def vision_settings(model_id, sample_interval=None, max_image_size=None):
    settings = dict(VISION_DEFAULTS)
    config = Path(model_id) / "gu_sft_config.json"
    if config.is_file():
        saved = json.loads(config.read_text())
        settings.update({k: saved[k] for k in settings if k in saved})
    if settings["vision_preprocessing"] != "vad":
        raise ValueError("This HandVQA RL adapter requires a VAD-preprocessed SFT model")
    if sample_interval is not None:
        settings["sample_interval"] = sample_interval
    if max_image_size is not None:
        settings["max_image_size"] = max_image_size
    return settings


def cached_frame_paths(filename, cache_root, settings):
    """Cache the exact SFT loader output as lossless PNGs for datasets.Image."""
    source = Path(filename).resolve(strict=True)
    files = sorted(source.iterdir()) if source.is_dir() else [source]
    identity = dict(version=1, source=str(source), settings=settings,
                    files=[(str(p), p.stat().st_size, p.stat().st_mtime_ns)
                           for p in files if p.is_file()])
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder = Path(cache_root) / ("handyvqa_" + digest)
    folder.parent.mkdir(parents=True, exist_ok=True)
    # Only one training rank may publish a video's frame manifest at a time.
    with (folder.parent / (folder.name + '.lock')).open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return _cached_frames_locked(source, folder, settings)


def _cached_frames_locked(source, folder, settings):
    manifest = folder / "frames.json"
    try:
        paths = [folder / name for name in json.loads(manifest.read_text())]
        if paths and all(p.is_file() for p in paths):
            return [str(p) for p in paths]
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    frames = make_frame_loader(settings, cache_size=0)(str(source))
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for i, frame in enumerate(frames):
        name = f"frame_{i:05d}.png"
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".png", delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            frame.save(temporary, format="PNG")
            os.replace(temporary, folder / name)
        finally:
            temporary.unlink(missing_ok=True)
        names.append(name)
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as tmp:
        json.dump(names, tmp)
        temporary = Path(tmp.name)
    try:
        os.replace(temporary, manifest)
    finally:
        temporary.unlink(missing_ok=True)
    return [str(folder / name) for name in names]
