"""HanDyVQA task instructions. One shared, task-independent system prompt."""
import json

# The tool protocol and examples come from the supplied build_orchestrator_enhance_data.py.
# The anomaly-specific reasoning_trace sentence belongs to the old task and is removed.
SYSTEM_PROMPT = """Answer the given question.
You must conduct reasoning inside <think> and </think> first every time given chat history.
After reasoning, if you find you lack some knowledge, you can call a tool from [segment, narrate, track] by <tool> query </tool> and it will return the information between <information> and </information>.
You can use tools as many times as your want. If you find no further external knowledge needed, you can provide the answer inside <answer> and </answer> after another thinking.

The tools you can use are:
{
    "name": "segment",
    "description": "Use this tool to identify objects of interest in the video.",
    "arguments": {
        "type": "object",
        "properties": {
            "num_scan_frames": {
                "type": "int",
                "description": "Number of frames to sample for most complete object recognition."
            }
        },
        "required": ["num_scan_frames"]
    }
}
{
    "name": "narrate",
    "description": "Use this tool to get rough scene description.",
    "arguments": {
        "type": "object",
        "properties": {
            "objects": {
                "type": "list",
                "description": "A list of all object name strings."
            }
        },
        "required": ["objects"]
    }
}
{
    "name": "track",
    "description": "Use this tool to track object state changes across frames in the video.",
    "arguments": {
        "type": "object",
        "properties": {
            "fps": {
                "type": "int",
                "description": "Number of frames per second for state comparison, within range 2-10."
            }
        },
        "required": ["fps"]
    }
}

For example, if you want to follow a pipeline of object recognition, narration, and tracking, you can use the following tool:
<tool>
{"name": "segment", "arguments": {"num_scan_frames": 5}}
</tool>
<tool>
{"name": "narrate", "arguments": {"objects": ["robotic gripper", "ball"]}}
</tool>
<tool>
{"name": "track", "arguments": {"fps": 3}}
</tool>

If you want to give the final answer, follow the instruction to give your answer in JSON format:
<answer>
Your answer in JSON format
</answer>

IMPORTANT: You should always think before giving an action, i.e., calling a tool or providing the answer. You can call multiple tools in multiple rounds, with each round containing either a thinking with a tool call, or a thinking with an answer. In each round, your response should ONLY be quoted by <think> & <tool>, or <think> & <answer>. DO NOT generate <information> as it should be provided by the environment.
"""

EVIDENCE_RULES = """Use visible evidence and supplied observations. The question and answer
options guide attention. They are not visual evidence. Do not invent objects,
states, motions, interactions, or temporal relations. Preserve uncertainty.
Do not assume that similar objects must have identical states.
"""

GROUNDING = EVIDENCE_RULES + """Establish visual grounding for the question.
Identify the main objects, describe the scene coarsely, identify question-relevant
entities, and describe coarse interactions. Do not infer detailed state transitions
or select an answer option.
question_relevant_entities will be used as segmentation targets. Include only
visibly supported entities needed to answer the question: the actor's relevant
body parts, manipulated objects, and necessary reference objects. Use one short,
visually localizable noun phrase per entity, not a sentence describing an action.
Do not list an entity solely because the question or an option mentions it.
Use left/right or ordinal identifiers only when visually supported. Do not replace
an unseen target with a nearby object. Preserve uncertainty in scene_description;
return an empty entity list if no relevant entity is visually supported.
A visible relevant object remains a valid target even when its action is unclear.
Do not require a visible action before selecting that object for tracking.
Prefer a whole physical object over an edge, corner, or arbitrary region as a segmentation target.
For a part question, describe the visible part in scene_description and retain its containing object as the segmentation target.
Do not claim that a whole-object mask identifies a specific part.
Return a JSON object with exactly these fields:
{"recognized_objects": ["object"], "scene_description": "description",
 "question_relevant_entities": ["entity"], "relevant_interactions": ["interaction"]}.
"""

STATE = EVIDENCE_RULES + """Construct structured state evidence for the question.
Do not select an answer option. Set transition_status before filling other fields:
- explicit: an observed change has supported before and after states.
- partial: motion or change is supported, but at least one endpoint is uncertain.
- none: a property, condition, or occurrence is supported without a transition.
For none, state_before, state_after, and state_change must all be null.
For partial, do not invent missing endpoints. Preserve direction, manner, spatial
relations, object parts, and static properties when relevant and visibly supported.
Return a JSON object with exactly these seven fields:
{"target_entity": "entity", "transition_status": "explicit|partial|none",
 "state_before": null, "motion_or_interaction": null, "observed_state": null,
 "state_after": null, "state_change": null}.
Use a supported description string or null for each nullable field.
"""

REPORT = EVIDENCE_RULES + """Answer the multiple-choice video question using the
grounding, structured state evidence, and visible frames. Return exactly:
{"report": "Concise factual evidence report", "answer": null, "confidence": 0.0}.
answer is one zero-based option index, or null if evidence is insufficient.
confidence is a finite number from 0 to 1 reflecting the visual evidence.
"""

PRIVATE_RULES = """Private supervision is supplied only for attention guidance and
completeness checking. It is not visual evidence. Never mention or refer to this
supervision in any generated text, including <think>. Include only supported
evidence even when the private answer suggests otherwise.
"""

TRACKING_QUALITY_RULES = """
Check tracking_quality before you use an object's state descriptions.
Skipped observations indicate missing evidence. They do not indicate that no change occurred.
An insufficient_identity or insufficient_mask status means that the instance has no verified semantic description.
Do not use rejected identity descriptions as evidence.
Do not claim continuous tracking across missing observations.
Use visible frames for additional observations only when they clearly support those observations.
Distinguish direct image observations from verified tracking evidence. Preserve uncertainty about missing evidence.
"""


def instruction(row):
    return REPORT + "\n" + json.dumps({"question": row["question"],
                                      "options": row["options"]}, ensure_ascii=False)


def narrate_prompt(n_frames, objects):
    return EVIDENCE_RULES + f"""Describe these {n_frames} sampled video frames.
Detected objects: {objects}.
Give a coarse chronological scene description, question-relevant entities, and
visible interactions. Do not infer complete before-to-after state transitions or
select an answer option. Recommend an integer processing FPS from 2 to 10.
Inside <answer>, return JSON with exactly narrate (string) and fps (integer).
"""


def tracking_prompts(init_color, query_color):
    """Keep upstream parser labels, replacing anomaly-specific task instructions."""
    tasks = {
        "identify": f"""Describe the object marked with a {init_color} contour.
Preserve question-relevant appearance, location, parts, and visible state.
Use unknown for properties not visible. Answer content:
OBJECT: [specific name]
STATE: [current visible state]
MATERIAL: [visible material or unknown]
BBOX: [spatial description]""",
        "frame_check": f"""Can you clearly see the objects marked with {init_color}
and {query_color} contours? Consider blur, occlusion, and image boundaries.
Make one yes or no decision for both objects together.
Return "yes" only if both objects are clearly visible.
Return "no" if either object is unclear, hidden, or outside the image.
Inside <answer>, return exactly one JSON string: "yes" or "no".
Do not return a JSON object, a list, or separate results for each color.""",
        "state_change": f"""Compare the earlier and later frames. The same object
has a {init_color} contour. Describe supported changes in location, orientation,
shape, contents, surface, movement, or interaction. Preserve question-relevant
details, including small changes when visible. Do not force a transition.
Answer content:
STATE_CHANGED: [yes/no]
CHANGE_TYPE: [movement/deformation/material_release/surface_change/size_change/none]
CHANGE_DESCRIPTION: [supported change, or no visible change]""",
        "interaction": f"""Describe visible interaction between the object with a
{init_color} contour and the object with a {query_color} contour. Do not infer
invisible forces. Answer content:
CONTACT_TYPE: [visible contact or none]
FORCE_DIRECTION: [visible direction or unknown]
VISIBLE_EFFECT: [supported effect or none]
ACTION_VERB: [action or none]""",
        "action": f"""Compare the earlier and later frames of the object marked
with {init_color}. Another entity may have a {query_color} contour. Describe
supported actions, direction or manner, and visible result. Do not invent endpoints.
Return a JSON object with exactly these fields:
{{"action": "supported action or none", "object_change": "supported change or no visible change",
  "material_released": "yes with a visible description, no, or unknown"}}""",
        "semantic_class": f"""Compare the objects marked with {init_color} in
the two images. Are they the same type of object? Answer content: yes or no.""",
    }
    return {name: [("text", EVIDENCE_RULES + text)] for name, text in tasks.items()}
