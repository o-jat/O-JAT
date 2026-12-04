# LLM judge implementation and evaluation results

The evaluator uses GPT-4.1 to measure how strongly a generated video report supports an accepted answer option. It receives the question, all option texts, the accepted option text, and the report. It returns a continuous support score plus three diagnostic scores and a short explanation.

The implementation is in [llm_judge.py](llm_judge.py). The prompt follows the supplied evaluation rubric. This is a prompted evaluation model: no separate judge was trained. For the saved untrained Qwen3-VL-8B-Instruct evaluation, the mean support score is **0.7200 over 262 reports**, or **0.3461 over all 545 questions when missing reports count as zero support**.

## What the score measures

The judge evaluates whether the report supplies the evidence needed to establish the accepted answer. It accepts paraphrases and synonyms, checks essential actions and relationships, distinguishes completed actions from attempts, and penalizes missing evidence and contradictions. Alternative options help determine whether the report is specific enough to support the accepted answer.

The judge sees text only. It measures agreement with the accepted option; it cannot independently check whether the report accurately describes the video. A high score therefore means strong textual support for the accepted answer, not verified visual grounding.

The model's selected answer index and confidence are excluded from judge requests. Every supplied report is eligible for evaluation, including reports associated with an incorrect answer or an abstention. Consequently, report support and multiple-choice accuracy are separate measurements.

## Inputs and request construction

The command-line evaluator joins two JSONL files by unique `question_id`:

| Input | Required fields | Purpose |
| --- | --- | --- |
| Question metadata | `question_id`, `question`, `options`, `answer_idx` | Supplies the question, alternative texts, and accepted zero-based indices |
| Predictions | `question_id` and a text field | Supplies the report to evaluate |

Metadata can also contain `question_type` for category summaries. The default prediction field is `report`, falling back to `evidence` when the `report` key is absent. `--report-field FIELD` selects another field. An empty string is valid input; an absent or non-string report fails validation. Unknown prediction IDs and duplicate IDs also fail validation.

For example, the metadata and prediction could be:

```json
{"question_id":"state_1","question_type":"state","question":"What happens to the door?","options":["The door opens.","The door closes.","The door stays closed."],"answer_idx":[0]}
```

```json
{"question_id":"state_1","report":"The person pulls the closed door until it is open.","answer":1,"confidence":0.9}
```

`messages_for()` constructs two messages:

1. `SYSTEM_PROMPT` contains the evaluator role, all five guideline groups, the continuous scoring anchors, and the required JSON schema.
2. `USER_PROMPT` inserts the question, complete option list, one accepted option's text, and the report into the supplied evaluation template.

Input values are JSON-encoded inside the user message. The system prompt instructs the judge to treat supplied fields as data. Private hints, narration, tool traces, answer confidence, and the selected index are not added to the request. In the example, the judge evaluates support for “The door opens.” even though the selected index is incorrect.

## Scoring rubric and response validation

The overall score uses these reference anchors, with intermediate values allowed:

| Score | Meaning |
| --- | --- |
| 1.00 | Complete support for all essential information |
| 0.75 | Strong support, with an important detail uncertain |
| 0.50 | Relevant partial support that does not clearly distinguish alternatives |
| 0.25 | Relevant objects or events with little evidence for the accepted option |
| 0.00 | No useful support, irrelevance, or an essential contradiction |

Each judge response must contain exactly these five fields. The following values are illustrative:

```json
{
  "score": 0.92,
  "semantic_correctness": 1.0,
  "information_completeness": 0.9,
  "option_discrimination": 0.87,
  "reason": "The report establishes the opening action, with a minor detail left uncertain."
}
```

`score` is the judge's direct assessment of overall semantic support. `semantic_correctness` describes agreement in meaning, `information_completeness` describes coverage of essential facts, and `option_discrimination` describes how clearly the report distinguishes the accepted option. The overall score is **not calculated as the mean of these diagnostics**.

`validate_judgement()` requires all four numeric fields to be finite numbers in [0, 1], with at most two decimal places. Booleans, numeric strings, extra or missing fields, and empty reasons are rejected. Strict JSON parsing rejects duplicate keys and non-finite constants. Markdown-wrapped JSON is invalid. The evaluator does not round, clamp, or repair invalid judge scores.

## Multiple accepted answers

When `answer_idx` contains several accepted options, `judge_report()` evaluates the report separately against each accepted option. Each request includes all original options and identifies the other accepted texts so they are not treated as incorrect competitors.

For report `i`, let `G_i` be its accepted indices and `s_ij` the score against accepted option `j`. Its final score is:

```text
sample_score_i = max(s_ij for j in G_i)
```

The reason and all three diagnostics come from the same winning judgement. Diagnostics are not maximized independently. Ties select the first winning option in `answer_idx` order. All individual judgements remain in `per_option` for inspection.

This policy treats support for any accepted answer as sufficient; it does not require the report to establish every accepted option simultaneously.

## Execution and caching

The evaluated 8B run used `gpt-4.1` through Chat Completions with `temperature=0`, JSON object output mode, a 1,024-token output limit, a 120-second timeout, and no automatic API retries. The general evaluator also supports the Responses API; that path does not explicitly set temperature.

The main functions divide the work as follows:

| Function | Responsibility |
| --- | --- |
| `load_by_id()` and `prepare_inputs()` | Read JSONL, match IDs, and validate report inputs |
| `messages_for()` | Build the rubric and report comparison request |
| `judge_option()` | Reuse a cached response or call the model, then validate the response |
| `judge_report()` | Evaluate all accepted options and select the highest overall score |
| `aggregate()` | Compute arithmetic means across reports |

A SHA-256 signature covers the constructed messages, model name, API type, endpoint, token limit, and recorded temperature setting. Each cache entry stores the request, raw response, signature, and completion flag. Changing the report, question, options, rubric, or model produces a different signature.

Returned malformed or truncated responses are saved and then rejected. A later run encounters the same cached error instead of silently replacing the response. API exceptions do not produce a score. A completed chat response must have `finish_reason="stop"`; a Responses API result must have `status="completed"`.

Caching preserves the exact judgements used in an evaluation. Temperature zero does not guarantee identical results from fresh API calls, and the model name is an alias rather than a pinned dated snapshot. These scores have not been calibrated against human ratings.

## Untrained 8B evaluation and denominators

The evaluated source is `Qwen/Qwen3-VL-8B-Instruct` in `outputs/qwen8_stock_gpu_validation_v3/`. “Untrained” here identifies the stock instruct baseline used in this project. The reproduction script, [run_llm_judge.py](../outputs/qwen8_stock_gpu_validation_v3/run_llm_judge.py), reads the saved prediction files and calls the same judge functions.

| Source outcome | Questions | Treatment |
| --- | ---: | --- |
| Answered with a report | 232 | Judge the saved report |
| Abstained with a report | 30 | Judge the saved report |
| Invalid tool observation without a report | 250 | Record as missing; no judge request |
| Invalid response without a report | 33 | Record as missing; no judge request |
| Total | 545 | 262 reports and 283 missing reports |

The 262 reports required 304 option judgements because some questions have multiple accepted answers. The script checks one report before processing the remainder with six concurrent workers. All 304 option judgements completed successfully.

The sum of the final report scores is 188.63. The two reported averages use different denominators:

```text
Report mean = 188.63 / 262 = 0.7199618321
Report coverage = 262 / 545 = 0.4807339450
Full-set score = (188.63 + 283 × 0) / 545 = 0.3461100917
```

The full-set zero assignment is an aggregation policy for missing reports, not an LLM-generated judgement about their contents. It captures both report availability and report support. The general `llm_judge.py` CLI reports means over supplied predictions and lists missing predictions; the 8B reproduction script adds this full-set calculation.

| Category | Reports / questions | Mean over reports | Full-set score with missing reports zero |
| --- | ---: | ---: | ---: |
| Action | 50 / 90 | 0.7040 | 0.3911 |
| Location | 30 / 93 | 0.4347 | 0.1402 |
| Objects | 71 / 88 | 0.9279 | 0.7486 |
| Parts | 53 / 93 | 0.6183 | 0.3524 |
| Process | 30 / 89 | 0.7283 | 0.2455 |
| State | 28 / 92 | 0.7104 | 0.2162 |
| Overall | 262 / 545 | 0.7200 | 0.3461 |

The overall mean weights reports equally; it is not the unweighted mean of the six category scores. Across the 262 reports, mean semantic correctness is 0.7317, completeness is 0.7145, and discrimination is 0.7138. Answered reports average 0.7898; reports accompanying abstentions average 0.1797.

Aggregate values retain full precision in the result file. The two-decimal requirement applies to individual judge responses, not dataset averages. For comparisons between evaluated models, keep the rubric, judge configuration, accepted-answer policy, and missing-report denominator consistent.

## Running the evaluator

Run commands from the repository root. For new JSONL predictions, set `OPENAI_API_KEY` in the environment and use:

```bash
python eval/llm_judge.py \
  --metadata handyvqa_validation_download/metadata/validation.jsonl \
  --predictions /path/to/predictions.jsonl \
  --output /path/to/llm_judge.json \
  --model gpt-4.1 \
  --api chat
```

Add `--dry-run` to validate inputs and count required option judgements without API calls. `--base-url` selects a compatible endpoint; its environment fallbacks are `OVAD_VLM_BASE_URL`, then `OPENAI_BASE_URL`. `--cache-dir` selects an existing cache directory. The default is `<output_stem>_cache/` beside the output.

Use `--system-prompt /path/to/prompt.txt` to replace the system message with the
exact contents of a UTF-8 file. The question/report message and validation rules
remain the same. The replacement prompt is included in the cache signature.

The shorter rubric supplied after the original evaluation is saved in
[report_support_v2.txt](prompts/report_support_v2.txt). To rerun all three models
with this rubric and retain the original results:

```bash
.workers/sam3/bin/python eval/rejudge_saved_reports.py
```

This runner verifies the previously saved report and metadata hashes, evaluates
reports accompanying abstentions, and counts missing reports as zero in full-set
means. It saves results and caches under each model's `llm_judge_v2/` directory,
with a combined summary at `outputs/llm_judge_v2_comparison.json`. The numeric
results described earlier in this guide refer to the original prompt.

To reproduce the saved 8B summary with its existing cache and full-set policy:

```bash
.workers/sam3/bin/python outputs/qwen8_stock_gpu_validation_v3/run_llm_judge.py
```

That reproduction script uses the repository's credential loader, which reads supported teacher/OpenAI keys from `.env` and the environment and requires the official API endpoint. The general CLI reads `OPENAI_API_KEY` directly and does not load `.env`. With unchanged inputs and configuration, the reproduction script reuses the cached judgements and rewrites the summary without new judge calls.

## Result files and validation

The saved evaluation includes:

- [llm_judge.json](../outputs/qwen8_stock_gpu_validation_v3/llm_judge.json): sample scores, reasons, accepted-option judgements, category summaries, and missing-report records.
- [llm_judge_reports.jsonl](../outputs/qwen8_stock_gpu_validation_v3/llm_judge_reports.jsonl): the 262 report inputs.
- [llm_judge_input_manifest.json](../outputs/qwen8_stock_gpu_validation_v3/llm_judge_input_manifest.json): source prediction hashes, metadata hash, judge source hash, and coverage records.
- [llm_judge_cache](../outputs/qwen8_stock_gpu_validation_v3/llm_judge_cache/): exact requests and raw judge responses.

[test_llm_judge.py](../tests/test_llm_judge.py) covers prompt inputs, cache reuse and invalidation, both API paths, strict score validation, malformed and truncated responses, multiple accepted answers, input matching, and partial-coverage summaries. The nine evaluator tests passed. The nine existing training-judge tests also passed; the training retry judge in [task_judge.py](../task_judge.py) retains its separate behavior.

For the completed 8B evaluation, all 304 individual judgements were validated, the 262 report IDs were unique, winning diagnostics matched their selected option judgement, and source prediction hashes remained unchanged.
