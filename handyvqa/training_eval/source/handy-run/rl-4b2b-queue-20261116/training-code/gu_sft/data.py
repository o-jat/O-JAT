"""Validation and portable path resolution for four-round HanDyVQA data."""
import json
from collections import Counter
from pathlib import Path

from TubeletGraph.vlm_response import loads as response_json

from .checkpoint_compat import normalize_tool_name

STAGES = ("segment", "narrate", "track", "answer")


def question_details(row):
    """Extract only question and option text for the report judge."""
    if isinstance(row.get('question'),str) and isinstance(row.get('options'),list):
        candidates = [row]
    else:
        candidates = []
        decoder = json.JSONDecoder()
        for index,char in enumerate(row['instruction']):
            if char != '{':
                continue
            try:
                value,_ = decoder.raw_decode(row['instruction'][index:])
            except ValueError:
                continue
            if isinstance(value,dict) and 'question' in value and 'options' in value:
                candidates.append(value)
    for value in candidates:
        question,options = value.get('question'),value.get('options')
        if (isinstance(question,str) and question.strip() and isinstance(options,list) and options
                and all(isinstance(option,str) and option.strip() for option in options)):
            return question,list(options)
    raise ValueError('Missing question or option texts for report judging')


def question_options(row):
    """Read explicit options or the question JSON embedded in the instruction."""
    if isinstance(row.get("options"), list):
        return row["options"]
    decoder = json.JSONDecoder()
    for index, char in enumerate(row["instruction"]):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(row["instruction"][index:])
        except ValueError:
            continue
        if isinstance(value, dict) and isinstance(value.get("options"), list):
            return value["options"]
    return None


def validate_answer(target, option_count=None):
    """Shared HanDyVQA answer contract for training targets and predictions."""
    if (not isinstance(target, dict) or "answer" not in target
            or (target["answer"] is not None and
                (type(target["answer"]) is not int or target["answer"] < 0))
            or not isinstance(target.get("report"), str)
            or type(target.get("confidence")) not in (int, float)
            or not 0 <= target["confidence"] <= 1):
        raise ValueError("Invalid accepted answer target")
    if option_count is not None and target["answer"] is not None and target["answer"] >= option_count:
        raise ValueError("Answer index is outside the question's options")
    return target


def parse_action(text, option_count=None):
    """Shared policy action contract for evaluation and RL reward gating."""
    import re
    if not isinstance(text, str):
        raise ValueError('Policy action must be text')
    match = re.fullmatch(r'\s*<think>(.*?)</think>\s*<(tool|answer)>(.*?)</\2>\s*', text, re.S)
    if not match or not match[1].strip():
        raise ValueError('Expected <think>reasoning</think> followed by one <tool> or <answer> JSON block')
    if any(tag in match[1] + match[3] for tag in ('<tool>', '</tool>', '<answer>', '</answer>',
                                                  '<information>', '</information>', '<think>', '</think>')):
        raise ValueError('Nested/multiple action blocks or fabricated observations are not allowed')
    value = response_json(match[3])
    if match[2] == 'answer':
        return 'answer', validate_answer(value, option_count)
    if not isinstance(value, dict) or set(value) != {'name', 'arguments'}:
        raise ValueError('Tool must contain name and arguments')
    name, args = normalize_tool_name(value['name']), value['arguments']
    value = dict(value, name=name)
    if not isinstance(name, str) or name not in ('segment', 'narrate', 'track') or not isinstance(args, dict):
        raise ValueError('Unknown tool or malformed arguments')
    key = {'segment': 'num_scan_frames', 'narrate': 'objects', 'track': 'fps'}[name]
    if set(args) != {key}:
        raise ValueError(f'{name} requires exactly the {key} argument')
    arg = args[key]
    if name == 'narrate':
        if not isinstance(arg, list) or any(not isinstance(x, str) or not x.strip() for x in arg):
            raise ValueError('narrate.objects must be a list of nonempty strings')
    elif type(arg) is not int or (name == 'segment' and arg < 1) or (name == 'track' and not 2 <= arg <= 10):
        raise ValueError('num_scan_frames must be a positive integer; fps must be an integer in [2,10]')
    return 'tool', value


def resolve_input_path(value, source, video_root=None, input_prefix=None):
    root = Path(video_root).resolve() if video_root else Path(source).resolve().parent
    path = Path(value)
    if input_prefix and path.is_absolute():
        if not video_root:
            raise ValueError("--input-prefix requires --video-root")
        try:
            return (root / path.relative_to(input_prefix)).resolve()
        except ValueError as exc:
            raise ValueError(f"Input outside --input-prefix: {value}") from exc
    return (root / path).resolve() if not path.is_absolute() else path.resolve()


def jsonl_lines(source):
    with source.open(encoding="utf-8") as stream:
        yield from enumerate(stream, 1)


def read_data(filename, video_root=None, input_prefix=None, check_media=True):
    source = Path(filename).resolve()
    rows, seen = [], set()
    for line_no, line in jsonl_lines(source):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            for key in ("system", "instruction", "input", "output"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"{key} must be a nonempty string")
            history = row.get("history")
            if not isinstance(history, list) or len(history) not in range(4):
                raise ValueError("history must contain 0 to 3 pairs")
            for pair in history:
                if (not isinstance(pair, list) or len(pair) != 2
                        or any(not isinstance(s, str) or not s.strip() for s in pair)):
                    raise ValueError("history entries must be two nonempty strings")
            stage = STAGES[len(history)]
            if stage == "answer":
                target = tagged_json(row["output"], "answer")
                options = question_options(row)
                validate_answer(target, len(options) if options is not None else None)
            else:
                target = tagged_json(row["output"], "tool")
                if target.get("name") != stage or not isinstance(target.get("arguments"), dict):
                    raise ValueError(f"Expected a {stage} tool target")
            path = resolve_input_path(row["input"], source, video_root, input_prefix)
            if check_media and not path.exists():
                raise ValueError(f"Missing visual input: {path}")
            row["input"] = str(path)
            identity = (row["input"], row["system"], row["instruction"], len(history))
            if identity in seen:
                raise ValueError("Duplicate question/round")
            seen.add(identity)
            row["_stage"] = stage
            row["_source"] = f"{source}:{line_no}"
            rows.append(row)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"{source}:{line_no}: {exc}") from exc
    if not rows:
        raise ValueError(f"Empty dataset: {source}")
    return rows


def tagged_json(text, tag):
    start, end = f"<{tag}>", f"</{tag}>"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"Expected exactly one {tag} block")
    value = json.loads(text.split(start, 1)[1].split(end, 1)[0])
    if not isinstance(value, dict):
        raise ValueError(f"{tag} must contain a JSON object")
    return value


def audit(rows):
    groups = {}
    for row in rows:
        key = (row["input"], row["system"], row["instruction"])
        groups.setdefault(key, {})[len(row["history"])] = row
    for group in groups.values():
        if set(group) != set(range(4)):
            raise ValueError("Each question must have all four rounds in the same split")
        for index in range(1, 4):
            previous, current = group[index - 1], group[index]
            if (current["history"][:-1] != previous["history"]
                    or current["history"][-1][0] != previous["output"]):
                raise ValueError(f"Inconsistent trajectory at {current['_source']}")
    return {"rows": len(rows), "questions": len(groups),
            "visual_inputs": len({r["input"] for r in rows}),
            "stages": dict(Counter(r["_stage"] for r in rows))}


def check_split_overlap(train, validation):
    for key in ("input", "question_id", "video_id", "narration_uid", "video_sha256"):
        left = {r[key] for r in train if r.get(key) is not None}
        right = {r[key] for r in validation if r.get(key) is not None}
        if left & right:
            raise ValueError(f"Training/validation overlap in {key}")


