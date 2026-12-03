"""Normalize older checkpoint calls and teacher annotations at their input boundary."""

import json
import re

_TOOL_ALIASES = {"recog": "segment", "caption": "narrate"}


def normalize_tool_calls(text):
    def replace(match):
        try:
            call = json.loads(match.group(1))
        except (ValueError, TypeError):
            return match.group(0)
        if (
            not isinstance(call, dict)
            or not isinstance(call.get("name"), str)
            or call["name"] not in _TOOL_ALIASES
        ):
            return match.group(0)
        call["name"] = _TOOL_ALIASES[call["name"]]
        return "<tool>" + json.dumps(call, ensure_ascii=False) + "</tool>"

    return re.sub(r"<tool>\s*(.*?)\s*</tool>", replace, text, flags=re.DOTALL)


def normalize_teacher_report(report):
    report = dict(report)
    if "narration" not in report and "caption" in report:
        report["narration"] = report.pop("caption")
    return report
