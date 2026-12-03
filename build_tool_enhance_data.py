import argparse
import json
import re
from tool_space.track_prompts import TRACK_SYSTEM_PROMPT, TRACK_INSTRUCTION_PROMPT


def _strip_info(text: str) -> str:
    t = (text or "").strip()
    t = re.sub("^<information>\\s*", "", t)
    t = re.sub("\\s*</information>$", "", t)
    return t.strip()


def _extract_objects(info_text: str) -> list:
    inner = _strip_info(info_text)
    try:
        objs = json.loads(inner)
        if isinstance(objs, list):
            return objs
    except Exception:
        pass
    return []


def _parse_state_info(info_text: str):
    inner = _strip_info(info_text)
    m = re.search(
        "State Changes:\\s*(.*?)\\s*Identified Events:\\s*(.*)$", inner, re.DOTALL
    )
    if not m:
        return ([], [inner] if inner else [])

    def _load(blob):
        blob = blob.strip()
        try:
            return json.loads(blob)
        except Exception:
            return blob

    sc = _load(m.group(1))
    ev = _load(m.group(2))
    state_changes = (
        sc if isinstance(sc, list) else [] if not sc else [{"description": str(sc)}]
    )
    identified_events = ev if isinstance(ev, list) else [ev] if ev else []
    return (state_changes, identified_events)


def build(input_path, output_path):
    count = 0
    with open(input_path) as source, open(output_path, "w") as target:
        for line in source:
            row = json.loads(line)
            if "<answer>" not in row.get("output", ""):
                continue
            history = row.get("history", [])
            if len(history) != 3:
                raise ValueError("Answer rows must contain three tool results")
            objects = _extract_objects(history[0][1])
            changes, events = _parse_state_info(history[2][1])
            result = dict(
                tool="track",
                system=TRACK_SYSTEM_PROMPT,
                instruction=TRACK_INSTRUCTION_PROMPT.format(
                    objects=json.dumps(objects, ensure_ascii=False)
                ),
                input=row["input"],
                context=json.dumps(objects, ensure_ascii=False),
                output="<state>\n"
                + json.dumps(
                    dict(state_changes=changes, identified_events=events),
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n</state>",
            )
            target.write(json.dumps(result, ensure_ascii=False) + "\n")
            count += 1
    if not count:
        raise ValueError("No answer rows found")
    print(f"Wrote {count} specialist rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()
    build(args.input, args.output)
