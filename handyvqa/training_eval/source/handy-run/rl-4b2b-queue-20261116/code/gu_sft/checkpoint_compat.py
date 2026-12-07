"""Normalize legacy HandyVQA checkpoint tool calls at the model boundary."""
import re

TOOL_ALIASES = {"recog": "segment", "caption": "narrate"}


def normalize_tool_name(name):
    return TOOL_ALIASES.get(name, name) if isinstance(name, str) else name


def normalize_trajectory_text(text):
    """Migrate captured prompts and observations, never question/option metadata."""
    return re.sub(r"\b(recog|caption)\b", lambda match: TOOL_ALIASES[match[0]], text)
