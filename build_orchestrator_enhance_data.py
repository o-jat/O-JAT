from orchestrator_prompts import SYSTEM_PROMPT, INSTRUCTION_PROMPT
import json
import argparse
import os
import random
from checkpoint_compat import normalize_teacher_report

ROUND_A_THINK = [
    "First, I should invoke the object detection tool to identify all items present in the video.",
    "To begin, I will use the object segmentation module to extract all visible objects.",
    "The initial step is to run object segmentation to list everything appearing in the video.",
    "I will start by applying the object detection tool to find all objects.",
    "Let me first identify all objects in the video using the segment tool.",
    "The first action is to detect and enumerate all objects via the object segment tool.",
    "I need to begin with object detection to understand what is present in the scene.",
    "Step one is to use the object segmentation system to extract object instances.",
    "I will initiate the process by identifying objects using the detection tool.",
    "First, I should gather all object information through the segmentation module.",
    "Let me begin by detecting all entities in the video using object segmentation.",
    "The starting point is to run object detection across the video frames.",
    "I will first call the object segment tool to identify scene elements.",
    "To proceed, I need to detect all objects appearing in the video.",
    "The first step involves extracting object-level information via segmentation.",
    "I will begin with identifying all visible objects in the video content.",
    "Let me first analyze the video with an object detection tool.",
    "The pipeline starts by segmenting all objects in the video.",
    "I should first obtain a list of objects using the segmentation system.",
    "Initially, I will run object detection to capture all items in view.",
]
ROUND_B_THINK = [
    "Now that the objects {objects} are identified, I will generate a scene description using the narration tool.",
    "With the detected objects {objects}, I can now obtain a general narration of the video.",
    "Given the objects {objects}, it is time to produce a descriptive summary of the scene.",
    "Now that I know the objects {objects}, I will call the narration tool for a scene overview.",
    "Using the identified objects {objects}, I will generate a narration describing the video.",
    "With {objects} available, I can now derive a rough description of the scene.",
    "Now that the objects {objects} are known, I will retrieve a narration for context.",
    "Based on the objects {objects}, I will obtain a high-level scene description.",
    "With knowledge of {objects}, I will generate a narration summarizing the video.",
    "Now I will use the narration tool to describe the scene involving {objects}.",
    "Having identified {objects}, I can now produce a textual description of the video.",
    "With the objects {objects}, I will now extract a narration of the scene.",
    "Now that I have {objects}, I will create a rough narrative of the video.",
    "Using {objects} as context, I will generate a scene-level description.",
    "With object information {objects}, I can now summarize the video content.",
    "Now I will produce a narration that describes the interaction of {objects}.",
    "Based on {objects}, I will retrieve a general description of the scene.",
    "With identified objects {objects}, I will proceed to narration generation.",
    "I will now describe the video scene given the objects {objects}.",
    "Using {objects}, I will generate a concise narration for the video.",
]
ROUND_C_THINK = [
    "Now that I have the narration, I will track object state changes using the track tool.",
    "With the scene description available, I will analyze object dynamics through tracking.",
    "Given the narration, I will now monitor how object states evolve over time.",
    "Using the narration as context, I will apply object tracking to detect changes.",
    "Now I will track object behaviors and state transitions in the video.",
    "With the narration in mind, I will examine object movements and state changes.",
    "I will now use the track tool to capture temporal changes in objects.",
    "Based on the narration, I will analyze object trajectories and states.",
    "I will proceed by tracking how objects change throughout the video.",
    "With the scene description, I will investigate object-level dynamics.",
    "Now I will apply tracking to understand object state variations.",
    "Using prior information, I will detect object transitions over time.",
    "I will now examine object behavior changes via the tracking module.",
    "Given the narration, I will track object interactions and state updates.",
    "Now I will analyze temporal changes of objects using tracking.",
    "With context from the narration, I will monitor object state evolution.",
    "I will now identify how object states change frame by frame.",
    "Based on prior outputs, I will track object-level temporal dynamics.",
    "Now I will apply object tracking to detect state transitions.",
    "Using the narration, I will analyze how objects evolve in the video.",
]
ROUND_D_THINK = [
    "Great, I now have all necessary information—objects, narrations, and tracking—so I will proceed with a detailed step-by-step reasoning to analyze anomalies. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "Now that I've gathered objects, narrations, and tracking data, I will conduct an in-depth, step-by-step analysis to detect anomalies. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "With all inputs ready, including object identities, descriptions, and tracking, I will now perform thorough reasoning for anomaly detection. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "Having collected all required data, I will now reason through it step by step to identify potential anomalies. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "Now that I have objects, narrations, and tracking results, I will begin a structured reasoning process for anomaly analysis. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "With complete information at hand, I will carry out a detailed reasoning process to analyze anomalies in the video. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "Given all prior outputs, I will now perform a comprehensive step-by-step reasoning for anomaly detection. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "Now that the necessary data is available, I will analyze it carefully through stepwise reasoning to uncover anomalies. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "With objects, narrations, and tracking information prepared, I will proceed with in-depth reasoning for anomaly detection. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "Having all relevant data, I will now synthesize it through step-by-step reasoning to identify unusual patterns. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "Now that everything is collected, I will perform a detailed reasoning process to analyze anomalies. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "With all inputs ready, I will begin a systematic reasoning process for anomaly detection. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "Using the gathered objects, narrations, and tracking data, I will now reason step by step to detect anomalies. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "Now that I have complete context, I will conduct a thorough analysis through structured reasoning. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "With all required information available, I will now perform detailed reasoning to identify anomalies. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "Having assembled all prior results, I will proceed with a step-by-step analytical reasoning process. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "Now that I have sufficient data, I will carefully reason through it to detect abnormal events. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "With the full set of inputs, I will now execute a detailed reasoning workflow for anomaly analysis. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "Given all collected information, I will now carry out an in-depth reasoning process to uncover anomalies. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
    "Now that I have everything needed, I will proceed with step-by-step reasoning to analyze and detect anomalies. The reasoning trace will follow 6 steps of analysis, including observation, expectation, comparison, causation, classification, and severity. The answer format will match instruction format.",
]


def _artifact_base(video_path, component):
    from pathlib import Path

    parts = Path(video_path).with_suffix("").parts
    for anchor in ("Phys-AD", "PhysAD"):
        if anchor in parts:
            relative = Path("PhysAD", *parts[parts.index(anchor) + 1 :])
            break
    else:
        raise ValueError(f"Video path must contain Phys-AD or PhysAD: {video_path}")
    default = Path(os.environ.get("SCRATCH_BASE", "outputs")) / component
    return str(Path(os.environ.get(component.upper() + "_ROOT", default)) / relative)


def get_report_path(video_path):
    return _artifact_base(video_path, "orchestrator") + "_report.json"


def get_obj_path(video_path):
    return _artifact_base(video_path, "segment") + "_mask/obj.json"


def create_multi_round_dataset(input_jsonl, output_jsonl):
    random.seed(42)
    processed_count = 0
    skipped_count = 0
    with open(input_jsonl, "r", encoding="utf-8") as infile, open(
        output_jsonl, "w", encoding="utf-8"
    ) as outfile:
        for line in infile:
            if not line.strip():
                continue
            data = json.loads(line)
            if data.get("split") != "train":
                continue
            video_path = data.get("video_path")
            if not video_path:
                continue
            report_path = get_report_path(video_path)
            obj_path = get_obj_path(video_path)
            if not os.path.exists(report_path):
                print(
                    f"Cannot find report for path {video_path} (Expected: {report_path})"
                )
                skipped_count += 1
                continue
            if not os.path.exists(obj_path):
                print(
                    f"Cannot find obj json for path {video_path} (Expected: {obj_path})"
                )
                skipped_count += 1
                continue
            try:
                with open(report_path, "r", encoding="utf-8") as f:
                    report_data = normalize_teacher_report(json.load(f))
                with open(obj_path, "r", encoding="utf-8") as f:
                    obj_data = json.load(f)
            except Exception as e:
                print(f"Error reading files for {video_path}: {e}")
                skipped_count += 1
                continue
            info_A_str = (
                f"<information>{json.dumps(obj_data, ensure_ascii=False)}</information>"
            )
            narrate = report_data.get("narration", "")
            info_B_str = f"<information>{narrate}</information>"
            state_changes = report_data.get("state_changes", [])
            identified_events = report_data.get("identified_events", [])
            concat_C = f"State Changes:\n{json.dumps(state_changes, ensure_ascii=False)}\nIdentified Events:\n{json.dumps(identified_events, ensure_ascii=False)}"
            info_C_str = f"<information>{concat_C}</information>"
            reasoning = report_data.get("reasoning_trace", [])
            reasoning_str = (
                reasoning
                if isinstance(reasoning, str)
                else "###"
                + "\n###".join(
                    (
                        f"{step.get('step_name', 'step')}: {step.get('output', '')}"
                        for step in reasoning
                    )
                )
            )
            formatted_anomalies = []
            for anomaly in report_data.get("anomalies", []):
                formatted_anomalies.append(
                    {
                        "anomaly_type": anomaly.get("anomaly_type"),
                        "anomaly_subtype": anomaly.get("anomaly_subtype"),
                        "severity": anomaly.get("severity"),
                        "description": anomaly.get("description"),
                        "start_frame": anomaly.get("start_frame"),
                        "end_frame": anomaly.get("end_frame"),
                        "confidence": anomaly.get("confidence"),
                    }
                )
            answer_json = {
                "reasoning_trace": reasoning_str,
                "anomalies": formatted_anomalies,
                "overall_confidence": report_data.get("overall_confidence"),
                "summary": report_data.get("summary"),
            }

            def make_sample(history, output):
                return {
                    "system": SYSTEM_PROMPT,
                    "instruction": INSTRUCTION_PROMPT,
                    "input": video_path,
                    "history": history,
                    "output": output,
                }

            hist_A = []
            output_A = (
                f"<think>{random.choice(ROUND_A_THINK)}</think>"
                + ' <tool>\n{\n    "name": "segment",\n    "arguments": {\n        "num_scan_frames": 5\n    }\n}\n</tool>'
            )
            sample_A = make_sample(hist_A, output_A)
            hist_B = [[output_A, info_A_str]]
            output_B = (
                f"<think>{random.choice(ROUND_B_THINK).format(objects=json.dumps(obj_data, ensure_ascii=False))}</think>"
                + ' <tool>\n{\n    "name": "narrate",\n    "arguments": {\n        "objects": '
                + json.dumps(obj_data, ensure_ascii=False)
                + "\n    }\n}\n</tool>"
            )
            sample_B = make_sample(hist_B, output_B)
            hist_C = hist_B + [[output_B, info_B_str]]
            output_C = (
                f"<think>{random.choice(ROUND_C_THINK)}</think>"
                + ' <tool>\n{\n    "name": "track",\n    "arguments": {\n        "fps": 3\n    }\n}\n</tool>'
            )
            sample_C = make_sample(hist_C, output_C)
            hist_D = hist_C + [[output_C, info_C_str]]
            output_D = (
                f"<think>{random.choice(ROUND_D_THINK)}</think>"
                + " <answer>\n"
                + json.dumps(answer_json, indent=2, ensure_ascii=False)
                + "\n</answer>"
            )
            sample_D = make_sample(hist_D, output_D)
            outfile.write(json.dumps(sample_A, ensure_ascii=False) + "\n")
            outfile.write(json.dumps(sample_B, ensure_ascii=False) + "\n")
            outfile.write(json.dumps(sample_C, ensure_ascii=False) + "\n")
            outfile.write(json.dumps(sample_D, ensure_ascii=False) + "\n")
            processed_count += 1
    print("-" * 40)
    print("Dataset Creation Summary:")
    print(f"Original samples processed: {processed_count}")
    print(f"Total new 4-round samples saved: {processed_count * 4}")
    print(f"Samples skipped (missing files/errors): {skipped_count}")
    print(f"Output saved to: {output_jsonl}")
    if not processed_count:
        raise ValueError("No training reports found")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create 4-round multi-tool interaction dataset."
    )
    parser.add_argument(
        "-i", "--input_path", required=True, help="Path to the original VQA JSONL file."
    )
    parser.add_argument(
        "-o",
        "--output_path",
        required=True,
        help="Path to save the new 4-round JSONL file.",
    )
    args = parser.parse_args()
    create_multi_round_dataset(args.input_path, args.output_path)
