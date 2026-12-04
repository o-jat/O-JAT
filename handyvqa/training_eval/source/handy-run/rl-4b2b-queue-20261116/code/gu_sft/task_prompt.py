"""Shared HanDyVQA user instruction for training and evaluation."""
import hashlib
import json


TASK_INSTRUCTION = (
    'Use visible evidence and supplied observations. The question and answer options guide attention. They are not visual evidence.\n'
    'Do not invent objects, states, motions, interactions, or temporal relations. Preserve uncertainty.\n'
    'Do not assume that similar objects must have identical states.\n'
    'Answer the multiple-choice video question using the grounding, structured state evidence, and visible frames. Return exactly:\n'
    '{"report": "Concise factual evidence report", "answer": null, "confidence": 0.0}.\n'
    'Answer is one zero-based option index, or null if evidence is insufficient. Confidence is a finite number from 0 to 1 reflecting the visual evidence.'
)
TASK_INSTRUCTION_SHA256 = hashlib.sha256(TASK_INSTRUCTION.encode()).hexdigest()


def format_instruction(question):
    """Allow only question/options into the task, never labels or targets."""
    return TASK_INSTRUCTION + '\n\n' + json.dumps(
        {key: question[key] for key in ('question', 'options')}, ensure_ascii=False)


def rewrite_instruction(instruction):
    """Replace the task prefix while preserving the exact question/options suffix."""
    suffix = instruction.rsplit('\n\n', 1)[-1]
    question = json.loads(suffix)
    if (not isinstance(question, dict) or set(question) != {'question', 'options'}
            or not isinstance(question['question'], str) or not question['question'].strip()
            or not isinstance(question['options'], list) or not question['options']
            or any(not isinstance(o, str) or not o.strip() for o in question['options'])):
        raise ValueError('Expected only question and options after the task instruction')
    return TASK_INSTRUCTION + '\n\n' + suffix
