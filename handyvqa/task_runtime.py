"""One prompt/API boundary for all HanDyVQA VLM calls, including native workers."""
import base64
import hashlib
import os
import re
from pathlib import Path

from task_data import digest, dumps, evaluation_action, loads, read, unwrap, write
from task_prompts import EVIDENCE_RULES, PRIVATE_RULES, SYSTEM_PROMPT


# Independent of answer-correction retries and the API client's network retries.
MAX_FORMAT_RETRIES = 2

OBSERVATION_SYSTEM = """You execute a visual observation requested by the video question-answering assistant.
Inspect the supplied images and evidence yourself. Return the requested observation inside <answer> and </answer>.
You may precede it with a short visible-evidence summary. Only the caller can issue tool calls.
Follow the observation schema in the user request."""


def enabled():
    return bool(os.environ.get("OVAD_TASK_CONTEXT"))


def image_content(paths):
    content = []
    for path in paths:
        ext = Path(path).suffix.lower()
        mime = "image/png" if ext == ".png" else "image/jpeg"
        data = base64.b64encode(Path(path).read_bytes()).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
    return content


def ask(prompt, images=(), *, client=None, model=None, content=None, private=False, name="vlm"):
    """Return answer content. Cache the raw response before checking its format."""
    context = read(os.environ["OVAD_TASK_CONTEXT"])
    row = context["row"]
    model = model or os.environ["OVAD_VLM_MODEL"]
    stage = os.environ.get("OVAD_TASK_STAGE", "segment")
    user_text = EVIDENCE_RULES + "\n" + dumps({"question": row["question"], "options": row["options"]})
    user_text += "\n" + prompt
    user_text += ("\nGive a short evidence summary inside <think>. Put the requested result inside <answer>. "
                  "Format requirements in this task describe the content inside <answer>. "
                  "For a non-JSON result, encode that result as a JSON string inside <answer>.")
    blocks = list(content) if content is not None else image_content(images)
    blocks.append({"type": "text", "text": user_text})
    private_text = ""
    if context.get("evaluation"):
        if set(row) != {"question_id", "question", "options"} or private or context.get("label_hint_all_stages"):
            raise ValueError("Evaluation workers require a label-blind context")
    elif private or stage == "track" or context.get("label_hint_all_stages", False):
        private_text = PRIVATE_RULES + "\n" + dumps({"accepted_indices": row["answer_idx"],
            "accepted_options": [row["options"][i] for i in row["answer_idx"]]})
        blocks.append({"type": "text", "text": private_text})
    system = OBSERVATION_SYSTEM if context.get("evaluation") else SYSTEM_PROMPT
    messages = [{"role": "system", "content": system}, {"role": "user", "content": blocks}]
    signature = digest({"messages": messages, "model": model, "api": context["api"],
                        "endpoint": os.environ.get("OVAD_VLM_BASE_URL", "")})
    directory = Path(context["sample_dir"]) / "vlm_responses" / stage
    path = directory / (name + "_" + signature + ".json")
    error_path = path.with_suffix(".error.json")
    archive = Path(context["sample_dir"]) / "vlm_format_retries" / stage / path.stem

    def request(active_blocks, request_signature, retry_index):
        nonlocal client
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=os.environ["OPENAI_API_KEY"],
                base_url=os.environ.get("OVAD_VLM_BASE_URL") or None, timeout=120, max_retries=2)
        try:
            if context["api"] == "responses":
                converted = []
                for block in active_blocks:
                    if block["type"] == "text":
                        converted.append({"type": "input_text", "text": block["text"]})
                    elif block["type"] == "image_url":
                        converted.append({"type": "input_image", **block["image_url"],
                                          "image_url": block["image_url"]["url"]})
                        converted[-1].pop("url")
                    else:
                        raise ValueError("Unsupported multimodal content type")
                response = client.responses.create(model=model,
                    input=[messages[0], {"role": "user", "content": converted}],
                    max_output_tokens=context["max_output_tokens"])
                raw = response.output_text
            else:
                response = client.chat.completions.create(model=model,
                    messages=[messages[0], {"role": "user", "content": active_blocks}],
                    max_tokens=context["max_output_tokens"], temperature=0,
                    **({"extra_headers": {"X-OVAD-OOM-Level": str(context["oom_level"])}}
                       if "oom_level" in context else {}))
                raw = response.choices[0].message.content
        except Exception as exc:
            if context.get("evaluation") and os.environ.get("OVAD_OOM_MARKER"):
                from eval.oom_audit import note_oom
                if note_oom(exc, f"Qwen {stage}/{name}"):
                    raise
            # Keep authentication data and server response bodies out of logs.
            error = {"error_type": type(exc).__name__, "stage": stage,
                     "signature": signature, "format_retry_index": retry_index}
            write(error_path, error)
            write(archive / f"attempt_{retry_index}.error.json", error)
            raise RuntimeError(f"VLM request failed ({type(exc).__name__}). See {error_path}") from None
        image_hashes = [hashlib.sha256(b["image_url"]["url"].encode()).hexdigest()
                        for b in active_blocks if b["type"] == "image_url"]
        instruction = [b["text"] for b in active_blocks if b["type"] == "text" and b["text"] != private_text]
        record = {"signature": request_signature, "question_id": row["question_id"], "stage": stage, "name": name, "model": model,
                     "system": system, "instruction": instruction, "image_sha256": image_hashes,
                     "private_supervision_used": bool(private_text),
                     "attempt_index": context.get("attempt_index", 0), "response": raw}
        if retry_index:
            record.update(parent_signature=signature, format_retry_index=retry_index)
        return record

    if path.exists():
        record = read(path)
        print(f"[Cache] Parsing saved VLM response: {path.name}", flush=True)
    else:
        record = request(blocks, signature, 0)
        write(path, record)

    # Keep unsuccessful attempts outside the selected-response export directory.
    # The canonical path contains the selected raw response, never a filtered rewrite.
    task = next((b["text"] for b in blocks if b["type"] == "text"), "")
    retry_limit = MAX_FORMAT_RETRIES if name in {"tracking", "grounding", "grounding_recheck"} else 0
    last_error = None
    for index in range(retry_limit + 1):
        if index:
            attempt_path = archive / f"attempt_{index}.json"
            marker = archive / f"attempt_{index}.request.json"
            if attempt_path.exists():
                record = read(attempt_path)
            elif marker.exists():
                # A request started but no response was saved. Do not reset its budget.
                print(f"[Format retry] Attempt {index} already started without a saved response.", flush=True)
                continue
            else:
                correction = format_retry_instruction(task)
                retry_blocks = blocks + [{"type": "text", "text": correction}]
                request_signature = digest({"messages": [messages[0], {"role": "user", "content": retry_blocks}],
                    "model": model, "api": context["api"], "endpoint": os.environ.get("OVAD_VLM_BASE_URL", "")})
                write(marker, {"parent_signature": signature, "signature": request_signature,
                               "format_retry_index": index, "instruction": correction})
                print(f"[Format retry] {name}: {index}/{retry_limit}", flush=True)
                record = request(retry_blocks, request_signature, index)
                write(attempt_path, record)
        try:
            answer = parse_worker_response(record["response"], prompt, blocks, name, evaluation=context.get("evaluation", False))
        except ValueError as exc:
            last_error = exc
            attempt_path = archive / f"attempt_{index}.json"
            if not attempt_path.exists():
                write(attempt_path, record)
            error = {"error_type": type(exc).__name__, "error_message": str(exc),
                     "stage": stage, "signature": signature, "format_retry_index": index}
            write(archive / f"attempt_{index}.error.json", error)
            write(error_path, error)
            continue
        if index:
            write(path, record)
        if error_path.exists():
            # Preserve historical errors, including legacy markers, before clearing the active failure.
            write(archive / "resolved_error.json", read(error_path))
            error_path.unlink()
        return answer
    error = read(error_path)
    error.update(format_retries_exhausted=True, max_format_retries=retry_limit)
    if context.get("evaluation") and name == "grounding" and bbox_task(prompt):
        # The box only narrows the SAM3 search. Preserve the rejected responses
        # and let the caller segment the full frame, as for a null box.
        write(archive / "full_frame_fallback.json", error)
        error_path.unlink()
        print("[Grounding] Invalid crop after format retries. Segmenting the full frame.", flush=True)
        return "null"
    write(error_path, error)
    if context.get("evaluation") and context.get("native_format_failure"):
        write(context["native_format_failure"], error)
    raise last_error


def format_retry_instruction(task):
    text = ("The previous response failed the format check. Generate the response again from the same visual evidence.\n"
            "Put the evidence summary only inside <think>. Put the requested result only inside <answer>.\n"
            "Use each wrapper exactly once. Do not add text outside these wrappers.\n")
    text += "Return the requested result directly. Do not return a tool call.\n"
    if bbox_task(task):
        return text + ('Inside <answer>, return null or an object with exactly x1, y1, x2, y2.\n'
                       'Use JSON integers from 0 to 100. Do not spell numbers as words.\n'
                       'Require x1 < x2 and y1 < y2.\n')
    labels = tracking_labels(task)
    if labels:
        text += ("Inside <answer>, return one JSON object with these keys: " + ", ".join(labels) + ".\n"
                 "Include each key exactly once. Give each key a nonempty string value. Do not add other keys.\n")
        if "IDENTITY_STATUS" in labels:
            text += "For IDENTITY_STATUS, use consistent, conflict, or uncertain.\n"
        if "STATE_CHANGED" in labels:
            text += "For STATE_CHANGED, use yes or no.\n"
    elif '"object_change"' in task:
        text += ("Inside <answer>, return one JSON object with action, object_change, and material_released.\n"
                 "Include each key exactly once. Give each key a nonempty string value.\n")
    elif "yes or no" in task:
        text += 'Inside <answer>, return the JSON string "yes" or "no".\n'
    return text


def parse_worker_response(raw, prompt, blocks, name, *, evaluation=False):
    """Validate the saved response, then adapt its payload for native parsers."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("The VLM returned no text")
    if evaluation:
        kind, payload = evaluation_action(raw)
        if kind != "answer":
            raise ValueError("An observation worker must return an answer")
    else:
        payload = unwrap(raw)
    try:
        value = loads(payload)
    except ValueError:
        # Legacy tracking workers also return unquoted label lines or yes/no.
        # Do not reinterpret malformed JSON objects as free-form text.
        task = next((b["text"] for b in blocks if b["type"] == "text"), "")
        if (name != "tracking" or payload.startswith(('{', '[', '"'))
                or not (tracking_labels(task) or "yes or no" in task)):
            raise
        value = payload
    answer = value if isinstance(value, str) else dumps(value)
    return validate_worker(value, answer, prompt, blocks, name)


def tracking_labels(task):
    if "STATE_CHANGED:" in task:
        return ["STATE_CHANGED", "CHANGE_TYPE", "CHANGE_DESCRIPTION"]
    if "OBJECT:" in task:
        labels = ["OBJECT", "STATE", "MATERIAL", "BBOX"]
        if "IDENTITY_STATUS:" in task:
            labels += ["IDENTITY_STATUS", "IDENTITY_REASON"]
        return labels
    if "CONTACT_TYPE:" in task:
        return ["CONTACT_TYPE", "FORCE_DIRECTION", "VISIBLE_EFFECT", "ACTION_VERB"]
    return []


def bbox_task(prompt):
    return "NORMALIZED coordinates" in prompt and all(key in prompt for key in ('"x1"', '"y1"', '"x2"', '"y2"'))


def validate_worker(value, answer, prompt, blocks, name):
    if name == "grounding" and bbox_task(prompt):
        if value is None:
            return answer
        if (not isinstance(value, dict) or set(value) != {"x1", "y1", "x2", "y2"}
                or any(type(v) is not int or not 0 <= v <= 100 for v in value.values())
                or value["x1"] >= value["x2"] or value["y1"] >= value["y2"]):
            raise ValueError("Bounding box requires ordered integer coordinates from 0 to 100, or null")
    if name == "grounding" and "list ALL distinct" in prompt:
        if not isinstance(value, list) or not value or any(not isinstance(s, str) or not s.strip() for s in value):
            raise ValueError("Recognition requires a nonempty JSON list of object names")
    if name != "tracking":
        return answer
    task = next((b["text"] for b in blocks if b["type"] == "text"), "")
    labels = tracking_labels(task)
    if labels:
        if isinstance(value, dict):
            parsed = value
        elif isinstance(value, str):
            parsed = {}
            label = None
            for line in value.splitlines():
                if not line.strip():
                    continue
                match = re.fullmatch(r"\s*([A-Z][A-Z0-9_]*)\s*:\s*(.*)", line)
                if match:
                    label, field = match.groups()
                    if label in parsed:
                        raise ValueError(f"Duplicate tracking label: {label}")
                    parsed[label] = field.strip()
                elif label is not None:
                    parsed[label] += "\n" + line.strip()
                else:
                    raise ValueError("Tracking text must start with a field label")
        else:
            raise ValueError("Tracking requires a JSON object or labelled text")
        if not set(labels) <= set(parsed):
            raise ValueError("Tracking is missing required labels: " + ", ".join(label for label in labels if label not in parsed))
        if any(not isinstance(parsed[label], str) or not parsed[label].strip() for label in labels):
            raise ValueError("Each tracking label requires a nonempty string")
        if "STATE_CHANGED" in labels and parsed["STATE_CHANGED"].strip().lower() not in {"yes", "no"}:
            raise ValueError("STATE_CHANGED must be yes or no")
        if "IDENTITY_STATUS" in labels and parsed["IDENTITY_STATUS"].strip().lower() not in {"consistent", "conflict", "uncertain"}:
            raise ValueError("IDENTITY_STATUS must be consistent, conflict, or uncertain")
        # Preserve the raw response on disk. Adapt only the downstream return value.
        answer = "\n".join(label + ": " + " ".join(parsed[label].splitlines()).strip() for label in labels)
    elif '"object_change"' in task:
        required = ("action", "object_change", "material_released")
        if (not isinstance(value, dict) or not set(required) <= set(value)
                or any(not isinstance(value[k], str) or not value[k].strip() for k in required)):
            raise ValueError("Action analysis requires action, object_change, and material_released strings")
        answer = dumps({key: value[key] for key in required})
    elif "yes or no" in task and answer.strip().lower() not in {"yes", "no"}:
        raise ValueError("Visibility and class comparisons require yes or no")
    return answer


def assert_no_errors(sample_dir):
    errors = list((Path(sample_dir) / "vlm_responses").rglob("*.error.json"))
    if errors:
        raise ValueError(f"{len(errors)} VLM calls failed. The sample cannot be exported")
