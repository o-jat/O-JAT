"""JSON-driven 8B evaluation contract test: no GPUs, models, images or services.

The production parsers, rollout, query retry loop, specialist bridge, diagnostics,
scorer and persistence code execute. Generation/CV boundaries return fixtures.
"""
import argparse
import ast
from collections import Counter
from contextlib import ExitStack, redirect_stdout
import copy
import importlib.abc
import io
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

from gu_sft import rollout as runner
from gu_sft import tool_worker as worker
from gu_sft.tool_backend import ProcessToolBackend
from gu_sft.evaluate_test import load_subset, score
from scripts.check_eval_ready import require_clean_smoke_record
from TubeletGraph import vlm_response as parsers
from TubeletGraph.TubeletGraph.vlm.state_change_response import (
    parse_state_change_response, StateChangeDiagnostic, frame_metadata,
)


REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO/'tests/fixtures/mock_eval'
BLOCKED = {'torch', 'transformers', 'qwen_vl_utils', 'cv2', 'openai', 'anthropic',
           'huggingface_hub', 'sam2', 'sam3', 'detectron2'}


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    runner.atomic_json(path, value)


class SafetyGuard(importlib.abc.MetaPathFinder):
    """Fail closed if an unmocked model, process or network boundary is reached."""
    def __init__(self):
        self.attempts = []
        self.stack = ExitStack()

    def deny(self, name):
        self.attempts.append(name)
        raise RuntimeError('JSON mock forbids '+name)

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in BLOCKED:
            self.deny('import '+fullname)
        return None

    def __enter__(self):
        loaded = sorted(name for name in sys.modules if name.split('.')[0] in BLOCKED)
        check(not loaded, 'Run in a fresh Python process; model libraries already loaded: '+str(loaded[:5]))
        sys.meta_path.insert(0, self)
        self.stack.enter_context(patch.dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
                                           TRANSFORMERS_OFFLINE='1', HANDY_STRICT_TOOL_ERRORS='1'))
        for obj, name in ((subprocess,'Popen'), (subprocess,'run'), (os,'system'),
                          (socket.socket,'connect'), (socket.socket,'connect_ex'), (socket,'create_connection')):
            self.stack.enter_context(patch.object(obj, name, side_effect=lambda *a,_n=name,**k:self.deny(_n)))
        self.stack.enter_context(patch.object(runner, 'Policy', side_effect=lambda *a,**k:self.deny('real policy')))
        self.stack.enter_context(patch.object(worker, '_generate_local', side_effect=lambda *a,**k:self.deny('real VLM')))
        singleton = SimpleNamespace(release=lambda:None,
            get_model_and_processor=lambda *a,**k:self.deny('model loading'))
        self.stack.enter_context(patch.dict(sys.modules, {
            'qwen_manager':SimpleNamespace(QwenSingleton=singleton,simulation_only=True),
            'PIL':SimpleNamespace(Image=SimpleNamespace(open=JSONImage,
                                 Resampling=SimpleNamespace(LANCZOS='MOCK_RESAMPLING')))}))
        return self

    def __exit__(self, *args):
        self.stack.close()
        sys.meta_path.remove(self)


class JSONImage:
    """Opaque frame descriptor: deliberately has no pixels or tensor methods."""
    def __init__(self, path):
        self.path = str(path)
        self.size = None
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def convert(self, mode):
        check(mode == 'RGB', 'Unexpected image conversion')
        return self
    def thumbnail(self, size, resample):
        self.size = list(size)


def json_messages(value):
    if isinstance(value, JSONImage):
        return dict(simulation_only=True, frame_path=value.path, requested_max_size=value.size)
    if isinstance(value, dict):
        return {k:json_messages(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [json_messages(v) for v in value]
    return value


def parse_case(name, raw, option_count=3):
    direct = dict(recognition=parsers.parse_objects, identification=parsers.parse_identification,
                  frame_check=parsers.parse_yes_no, state_change=parse_state_change_response,
                  interaction=parsers.parse_interaction, object_action=parsers.parse_object_action)
    if name in direct:
        return direct[name](raw)
    if name == 'policy_action':
        return list(runner.parse_action(raw, option_count))
    validators = dict(native_state=worker.validate_state, structured_state=worker.validate_structured_state,
                      narrate=worker.validate_narrate, tracking_observation=worker.validate_tracking)
    if name not in validators:
        raise ValueError('Unknown parser fixture: '+name)
    value = parsers.parse_state_response(raw) if name=='native_state' else parsers.parse_json_response(raw)
    validators[name](value)
    return value


def parser_checks(fixtures, output):
    results = []
    for case in fixtures['cases']:
        directory = output/case['id']
        save(directory/'input.json', dict(case, simulation_only=True))
        diagnostic = StateChangeDiagnostic(directory/'diagnostics', dict(
            sample_id=case['id'], tool_name=case['parser'], model_name='MOCK/fixture', simulation_only=True))
        diagnostic.receive(case['raw'])
        before = json.loads(diagnostic.path.read_text())
        check(before['raw_response']==case['raw'] and before['status']=='received', 'Raw response not committed before parse')
        result = dict(id=case['id'], parser=case['parser'], passed=False, simulation_only=True)
        try:
            parsed = parse_case(case['parser'], case['raw'], case.get('option_count',3))
        except (ValueError, TypeError) as exc:
            diagnostic.failed(exc, parsing=True)
            result.update(actual_error=f'{type(exc).__name__}: {exc}',
                          passed=case.get('error') is True and case.get('error_contains','') in str(exc))
        else:
            diagnostic.parsed(parsed)
            result.update(actual=parsed, passed=not case.get('error') and parsed==case.get('expected'))
        result['raw_response_retained'] = json.loads(diagnostic.path.read_text())['raw_response']==case['raw']
        result['passed'] = result['passed'] and result['raw_response_retained']
        save(directory/'result.json', result)
        results.append(result)
    return results


def graph_functions():
    """Execute unchanged production functions without importing their ML stack.

    Loading the entire graph module would import OpenCV/Torch-dependent helpers.
    Compile its exact function ASTs; replace only image/VLM I/O dependencies.
    """
    source = REPO/'TubeletGraph/TubeletGraph/vlm/prompt_vlm.py'
    names = {'get_system_prompt','get_enhanced_message_prompts','query_parsed_vlm',
             'detect_state_changes','analyze_object_interaction','comparison_pairs','identified_object'}
    tree = ast.parse(source.read_text())
    definitions = [node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    check(len(definitions)==len(names), 'Production graph function disappeared')
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future]+definitions, type_ignores=[]))
    namespace = dict(os=os, osp=os.path, json=json, StateChangeDiagnostic=StateChangeDiagnostic,
                     continue_parse_failures=parsers.continue_parse_failures,
                     parse_failure=parsers.parse_failure, is_parse_failure=parsers.is_parse_failure,
                     frame_metadata=frame_metadata, parse_state_change_response=parse_state_change_response,
                     parse_interaction=parsers.parse_interaction,
                     imageio=SimpleNamespace(imread=JSONImage), get_masked_image=lambda image,*args:image)
    from TubeletGraph.state_change_cache import cache_path, read_response, save_response
    namespace.update(cache_path=cache_path, read_response=read_response, save_response=save_response,
                     valid_object_mask=lambda mask: bool(mask))  # CV masks are opaque fixtures here.
    exec(compile(module, str(source), 'exec'), namespace)
    return namespace


class JSONBackend(ProcessToolBackend):
    """Production response/observation stages; segmentation and generation are fixtures."""
    def __init__(self, row, directory, responses, video):
        super().__init__({'keep_artifacts':False}, row, directory, '')
        self.responses = copy.deepcopy(responses)
        self.used = Counter()
        self.calls = []
        self.fixture_errors = []
        self.contract_errors = []
        self.query_count = 0
        self.video = video
        self.state = dict(frames=str(self.work/'JSON-frames'), frame_count=video['frame_count'], source_fps=video['source_fps'])
        self.config = dict(keep_artifacts=False, qwen_model='/MOCK/general-32B', track_model='/MOCK/track-32B')
        self.graph = graph_functions()
        self.prompts = self.graph['get_enhanced_message_prompts']('red','blue',hint_str='')
        self.graph['call_vlm'] = self.graph_generate
        self.graph['parse_state_change_response'] = self.checked_parser(parse_state_change_response)
        self.graph['parse_interaction'] = self.checked_parser(parsers.parse_interaction)
        self.graph_stage = None
        self.mapping = dict(sampled_source_frame_indices=video['graph_source_indices'], source_fps=video['source_fps'])
        self.question = json.loads(row['instruction'].rsplit('\n\n',1)[1])
        save(self.work/'frames.json', dict(simulation_only=True, **self.state))

    def checked_parser(self, parser):
        def parse(raw):
            records = [json.loads(path.read_text()) for pattern in ('*.vlm/*.json','*.state-change/*.json')
                       for path in self.directory.glob(pattern)]
            check(any(r.get('raw_response')==raw and r.get('status')=='received' for r in records),
                  'Graph/recognition response was not committed before parsing')
            return parser(raw)
        return parse

    def next_response(self, stage):
        index = self.used[stage]
        self.used[stage] += 1
        if stage not in self.responses or index >= len(self.responses[stage]):
            self.fixture_errors.append(f'Fixture queue exhausted: {stage}[{index}]')
            raise RuntimeError(self.fixture_errors[-1])
        item = self.responses[stage][index]
        return dict(raw=item, metadata={}) if isinstance(item,str) else item

    def graph_generate(self, **request):
        item = self.next_response(self.graph_stage)
        save(self.directory/f'graph-{self.graph_stage}-{self.used[self.graph_stage]}.request.json',
             dict(simulation_only=True, model_name=request['model_name'],
                  system_prompt=request['system_prompt'], content=json_messages(request['content_data'])))
        return item['raw']

    def local_generate(self, messages, max_new_tokens):
        stage = ('native_state' if os.environ['QWEN_MODEL_PATH']==self.config['track_model']
                 else self.query_stage)
        item = self.next_response(stage)
        self.query_count += 1
        images = [part for message in messages for part in message.get('content',[])
                  if isinstance(part,dict) and part.get('type')=='image']
        original = next(message for message in messages if message['role']=='user')
        prompt_text = original['content'][-1]['text']
        expected_count = 8 if stage in ('native_state','structured_state') else len(range(0,self.video['frame_count'],10))
        errors = []
        if len(images)!=expected_count:
            errors.append(f'{stage} visual descriptor count: {len(images)} != {expected_count}')
        if stage in ('native_state','structured_state'):
            indices = [int(Path(part['image'].path).stem) for part in images]
            if indices!=self.video['expected_specialist_frame_indices']:
                errors.append(f'{stage} source frame selection differs from fixture')
        if stage=='native_state':
            if json.dumps(self.state['objects'],ensure_ascii=False) not in prompt_text:
                errors.append('Specialist did not receive the recognized object list')
            if json.dumps(self.question,ensure_ascii=False) in prompt_text:
                errors.append('Specialist incorrectly received the QA prompt')
        elif json.dumps(self.question,ensure_ascii=False) not in prompt_text:
            errors.append(f'{stage} did not receive the question/options')
        if errors:
            self.contract_errors.extend(errors)
            raise AssertionError('; '.join(errors))
        save(self.directory/f'generation-{self.query_count:03d}.json', dict(
            simulation_only=True, stage=stage, messages=json_messages(messages),
            max_new_tokens=max_new_tokens, raw_response=item['raw']))
        metadata = dict(simulation_only=True, image_count=len(images), has_pixel_values=bool(images),
                        model_path=os.environ['QWEN_MODEL_PATH'])
        metadata.update(item.get('metadata',{}))
        return item['raw'], metadata

    def graph_query(self, stage, parser, frame_ids):
        self.graph_stage = stage
        prompt_key = {'identification':'identify','object_action':'action'}.get(stage,stage)
        return self.graph['query_parsed_vlm'](parser=self.checked_parser(parser), operation=stage, frame_ids=frame_ids,
            instance_id='MOCK-instance', object_idx='0', frame_mapping=self.mapping,
            client=None, model_name='Qwen/MOCK', system_prompt=self.graph['get_system_prompt'](),
            content_data=[self.prompts[prompt_key][0]]+[('image',JSONImage(str(i))) for i in frame_ids])[1]

    def track(self, stem):
        if not self.state.get('objects'):
            raise ValueError('track requires a successful segment call with a usable segmentation')
        info = self.graph_query('identification', parsers.parse_identification, [0])
        self.graph_stage = 'state_change'
        events = self.graph['detect_state_changes'](
            None, 'Qwen/MOCK', [f'frame-{i}' for i in range(len(self.mapping['sampled_source_frame_indices']))],
            {'prediction':{str(i):{'0':{'mock_mask':True}} for i in range(len(self.mapping['sampled_source_frame_indices']))}},
            '0', None, 'red', self.prompts,
            sample_interval=1, sample_id=self.row['question_id'], instance_id='MOCK-instance',
            frame_mapping=self.mapping)
        self.state_events = events
        frame_check = self.graph_query('frame_check', parsers.parse_yes_no, [1])
        action = self.graph_query('object_action', parsers.parse_object_action, [0,1])
        self.graph_stage = 'interaction'
        interaction = self.graph['analyze_object_interaction'](
            None, 'Qwen/MOCK', JSONImage('frame-1'), {}, {}, None, None, 'red','blue',
            self.prompts, frame_id=1, instance_id='MOCK-instance',
            frame_mapping=self.mapping)
        evidence = [dict(file='MOCK-graph.json', objects={'0':dict(info,interaction=interaction),'1':action},
                         state_changes=events, frame_check=frame_check)]
        save(self.directory/(stem+'.evidence.json'), dict(simulation_only=True,evidence=evidence))
        self.query_stage = 'structured_state'
        observation = worker.track_observation(self.config,self.state,self.directory/(stem+'.query.json'),
            question=self.question,graph_evidence=evidence,timing=self.mapping)
        worker.validate_tracking(observation)
        converted = json.loads((self.directory/(stem+'.query.structured-state.json')).read_text())
        check(observation==worker.state_observation(converted['structured_state']), 'Summary conversion mismatch')
        return observation

    def call(self, name, arguments):
        from PIL import Image
        self.count += 1
        self.calls.append(name)
        stem = f'tool-{self.count:03d}-{name}'
        save(self.directory/(stem+'.request.json'), dict(simulation_only=True, tool=name, arguments=arguments,
                                                       row=self.row, call_id=stem))
        original_glob = Path.glob
        def frame_glob(path, pattern):
            if str(path)==self.state['frames'] and pattern=='*.jpg':
                return iter(path/f'{i:07d}.jpg' for i in range(self.state['frame_count']))
            return original_glob(path, pattern)
        try:
            with patch.dict(os.environ, QWEN_MODEL_PATH=self.config['qwen_model'],
                    HANDY_SAMPLE_ID=self.row['question_id'], HANDY_TOOL_NAME=name, HANDY_TOOL_CALL_ID=stem,
                    HANDY_VLM_LOG_DIR=str(self.directory/(stem+'.vlm')),
                    HANDY_STATE_CHANGE_LOG_DIR=str(self.directory/(stem+'.state-change')), HANDY_FRAME_MAPPING=''), \
                 patch.object(Image,'open',side_effect=JSONImage), patch.object(Path,'glob',frame_glob), \
                 patch.object(worker,'_generate_local',side_effect=self.local_generate):
                if name=='segment':
                    diagnostic = StateChangeDiagnostic(self.directory/(stem+'.vlm'),
                        dict(sample_id=self.row['question_id'],tool_name=name,model_name='MOCK/recognition',simulation_only=True))
                    raw = self.next_response('segment')['raw']
                    diagnostic.receive(raw)
                    try:
                        value = self.checked_parser(parsers.parse_objects)(raw)
                    except ValueError as exc:
                        diagnostic.failed(exc,parsing=True)
                        raise
                    diagnostic.parsed(value)
                    self.state['objects'] = value
                elif name=='narrate':
                    self.query_stage = 'narrate'
                    value = worker.narrate(self.state,arguments,self.question,self.directory/(stem+'.query.json'))
                elif name=='track':
                    value = self.track(stem)
                else:
                    raise ValueError('Unknown fixture tool')
        except Exception as exc:
            from gu_sft.tool_backend import ToolExecutionError
            payload = worker.failure_payload(exc, [self.directory/(stem+suffix)
                                                    for suffix in ('.vlm', '.state-change')])
            save(self.directory/(stem+'.response.json'), dict(simulation_only=True,**payload))
            raise ToolExecutionError(payload) from exc
        save(self.directory/(stem+'.response.json'), dict(simulation_only=True,observation=value))
        return value


def workflow(case, defaults, row, directory):
    directory.mkdir(parents=True)
    responses = dict(copy.deepcopy(defaults['responses']), **copy.deepcopy(case.get('responses',{})))
    backend = JSONBackend(row,directory,responses,defaults['video'])
    generated = []
    def generate(prompt):
        index = len(generated)
        check(index < len(case['policy_responses']), 'Policy fixture queue exhausted')
        check(len(prompt['history'])==index, 'Policy did not receive all previous observations')
        for _, observation in prompt['history']:
            check(observation.startswith('<information>') and observation.endswith('</information>'), 'Bad observation envelope')
            json.loads(observation[len('<information>'):-len('</information>')])
        raw = case['policy_responses'][index]
        save(directory/f'policy-{index+1:03d}.json', dict(simulation_only=True,input=prompt,raw_response=raw))
        generated.append(raw)
        return raw
    try:
        result = runner.rollout(row,generate,backend,case.get('max_turns',defaults['max_turns']))
    finally:
        backend.close()  # Real cleanup must not delete the evidence outside work/.
    result['simulation_only'] = True
    save(directory/'rollout.json',result)
    actual = dict(valid=result['valid'],stop_reason=result['stop_reason'],tool_calls=backend.calls,
                  tool_errors=sum('tool_error' in e for e in result['trace']),
                  format_errors=sum('format_error' in e for e in result['trace']))
    # Even valid final answers with recovered tool errors must not pass the GPU smoke gate.
    smoke_rejects = False
    try:
        require_clean_smoke_record(result)
    except ValueError:
        smoke_rejects = True
    structural_smoke_accepts = True
    try:
        require_clean_smoke_record({k:v for k,v in result.items() if k!='simulation_only'})
    except ValueError:
        structural_smoke_accepts = False
    summary = dict(id=case['id'],simulation_only=True,passed=actual==case['expect'] and not backend.fixture_errors and not backend.contract_errors,
                   expected=case['expect'],actual=actual,response_counts=dict(backend.used),
                   fixture_errors=backend.fixture_errors,input_contract_errors=backend.contract_errors,
                   production_smoke_rejects_mock=smoke_rejects,
                   temporary_work_removed=not backend.work.exists())
    diagnostics = [json.loads(path.read_text()) for pattern in ('*.vlm/*.json','*.state-change/*.json')
                   for path in directory.glob(pattern)]
    summary['diagnostic_records_retained'] = len(diagnostics)
    summary['raw_response_failure_records'] = sum(r['status']=='parse_error' and isinstance(r.get('raw_response'),str)
                                                for r in diagnostics)
    stages = ('segment','identification','state_change','frame_check','object_action','interaction')
    def used_raw(stage):
        return [item if isinstance(item,str) else item['raw'] for item in backend.responses.get(stage,[])[:backend.used[stage]]]
    summary['all_graph_raw_responses_preserved'] = (Counter(r.get('raw_response') for r in diagnostics)
        == Counter(raw for stage in stages for raw in used_raw(stage)))
    query_audits = [json.loads(p.read_text()) for p in directory.glob('*.query*.json')]
    summary['all_query_raw_responses_preserved'] = (Counter(a['raw'] for audit in query_audits for a in audit.get('attempts',[]))
        == Counter(raw for stage in ('narrate','native_state','structured_state') for raw in used_raw(stage)))
    summary['recovered_errors_rejected_by_smoke_gate'] = structural_smoke_accepts == (
        actual['valid'] and actual['stop_reason']=='final_answer' and not actual['tool_errors'] and not actual['format_errors'])
    summary['expected_observation_verified'] = True
    for path in directory.glob('*.query.structured-state.json'):
        converted = json.loads(path.read_text())
        if 'structured_state' not in case.get('responses',{}):
            summary['expected_observation_verified'] &= converted['observation']==defaults['expected_track_observation']
    summary['expected_frame_comparisons_verified'] = True
    if hasattr(backend,'state_events') and 'state_change' not in case.get('responses',{}):
        summary['expected_frame_comparisons_verified'] = backend.state_events==defaults['expected_state_events']
    summary['explicit_fault_responses_consumed'] = all(backend.used[stage]==len(values)
                                                     for stage,values in case.get('responses',{}).items())
    summary['passed'] = summary['passed'] and smoke_rejects and all(summary[k] for k in (
        'temporary_work_removed','all_graph_raw_responses_preserved','all_query_raw_responses_preserved',
        'recovered_errors_rejected_by_smoke_gate','expected_observation_verified','expected_frame_comparisons_verified',
        'explicit_fault_responses_consumed'))
    save(directory/'check.json',summary)
    return summary,result


def synthetic_bundle(output, count=6):
    output.mkdir()
    media = output/'video.json'
    save(media,dict(simulation_only=True,frame_count=150,source_fps=30))
    questions, prompts = [], []
    for i in range(count):
        row = dict(question_id=f'mock_{i:03d}',question_type=['action','location','objects','parts','process','state'][i%6],
                   video_id=f'mock_video_{i}',narration_uid=f'mock_narration_{i}',question=f'MOCK question {i}: Which visible change occurs?',
                   options=['The bag rises','The bag falls','Nothing visible'],answer_idx=[0],optional_split='test',input=str(media))
        questions.append(row)
        prompts.append({**{k:row[k] for k in ('question_id','question_type','video_id','narration_uid','options','input')},
                        'system':'MOCK policy system; no model is called.',
                        'instruction':'Question\n\n'+json.dumps({k:row[k] for k in ('question','options')}),'history':[]})
    for name, values in (('test.jsonl',questions),('test_prompts.jsonl',prompts)):
        (output/name).write_text(''.join(json.dumps(r)+'\n' for r in values))
    save(output/'labels.json',{r['question_id']:r['answer_idx'] for r in questions})
    save(output/'preparation.json',dict(status='complete',subset='single_answer_only',simulation_only=True,
        retained_questions=count,output_sha256={name:runner.sha256(output/name)
        for name in ('test.jsonl','test_prompts.jsonl','labels.json')}))
    return output


def run_suite(output_dir, fixtures_dir=FIXTURES, test_dir=None, *, corpus=True):
    output, fixtures = Path(output_dir).resolve(), Path(fixtures_dir).resolve()
    output.mkdir(parents=True,exist_ok=False)
    save(output/'MOCK_ONLY.json',dict(simulation_only=True,gpu_execution_verified=False,models_loaded=False,
                                    note='JSON format/pipeline verification only; not model accuracy or visual validation'))
    report = dict(passed=False,simulation_only=True,gpu_execution_verified=False,models_loaded=False)
    save(output/'report.json',report)
    with SafetyGuard() as guard, redirect_stdout(io.StringIO()) as captured:
        try:
            parser_fixtures = json.loads((fixtures/'parser_cases.json').read_text())
            workflow_fixtures = json.loads((fixtures/'workflow_cases.json').read_text())
            for fixture in (parser_fixtures,workflow_fixtures):
                check(fixture['schema_version']==1,'Unsupported fixture schema')
                ids = [case['id'] for case in fixture['cases']]
                check(len(ids)==len(set(ids)) and all(re.fullmatch(r'[a-z0-9_]+',i) for i in ids),'Unsafe/duplicate fixture IDs')
            synthetic = synthetic_bundle(output/'synthetic-input')
            sample = runner.load_test_prompts(synthetic)[0]
            report['parser_cases'] = parser_checks(parser_fixtures,output/'parser-cases')
            report['workflow_cases'] = []
            for case in workflow_fixtures['cases']:
                row = dict(sample,question_id=case['id'])
                summary,_ = workflow(case,workflow_fixtures['defaults'],row,output/'workflows'/case['id'])
                report['workflow_cases'].append(summary)
            source = Path(test_dir).resolve() if test_dir else synthetic
            rows = runner.load_test_prompts(source)
            if corpus:
                default = workflow_fixtures['cases'][0]
                records, failed = [], []
                for row in rows:
                    summary,result = workflow(default,workflow_fixtures['defaults'],row,output/'sample-replay'/row['question_id'])
                    records.append(result)
                    if not summary['passed']:
                        failed.append(row['question_id'])
                gold,prompts = load_subset(source)
                rejected = False
                try:
                    score(gold,prompts,records)
                except ValueError as exc:
                    rejected = 'Simulated' in str(exc)
                scored = score(gold,prompts,records,allow_simulation=True)
                report['selected_sample_replay'] = dict(passed=not failed and rejected and
                    scored['metrics']['overall']['valid']==len(rows),questions=len(rows),failed=failed,
                    question_ids=[r['question_id'] for r in rows],source=str(source),
                    prompts_sha256=runner.sha256(source/'test_prompts.jsonl'),
                    production_scorer_rejects_mock=rejected,
                    scoring_denominators={k:v['total'] for k,v in scored['metrics'].items()},
                    note='Only sample metadata and synthetic responses used; videos and models were not loaded')
            from scripts.mock_eval_persistence import run_persistence_checks
            report['persistence'] = run_persistence_checks(output/'persistence',source,rows,
                                                          fixture_path=fixtures/'persistence.json')
            report['safety'] = dict(forbidden_boundary_attempts=guard.attempts,
                model_libraries_loaded=sorted(n for n in sys.modules if n.split('.')[0] in BLOCKED),
                gpu_used=False,real_models_loaded=False,network_used=False,child_processes_started=False)
            report['passed'] = (all(c['passed'] for c in report['parser_cases'])
                and all(c['passed'] for c in report['workflow_cases']) and report['persistence']['passed']
                and report.get('selected_sample_replay',{'passed':True})['passed']
                and not guard.attempts and not report['safety']['model_libraries_loaded'])
        except Exception as exc:
            report['unexpected_error'] = f'{type(exc).__name__}: {exc}'
            report['passed'] = False
        finally:
            save(output/'execution-log.json',dict(simulation_only=True,stdout=captured.getvalue()))
            files = ['scripts/mock_eval_pipeline.py','scripts/mock_eval_persistence.py',
                     'gu_sft/rollout.py','gu_sft/tool_worker.py','gu_sft/tool_backend.py','gu_sft/evaluate_test.py',
                     'gu_sft/merge_rollouts.py','gu_sft/data.py','gu_sft/infer.py','scripts/check_eval_ready.py',
                     'TubeletGraph/vlm_response.py',
                     'TubeletGraph/TubeletGraph/vlm/prompt_vlm.py','TubeletGraph/TubeletGraph/vlm/state_change_response.py']
            report['code_sha256'] = {name:runner.sha256(REPO/name) for name in files}
            report['fixture_sha256'] = {path.name:runner.sha256(path) for path in sorted(fixtures.glob('*.json'))}
            save(output/'report.json',report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',required=True,help='New mock-only directory, preferably under /scratch')
    p.add_argument('--fixtures-dir',default=str(FIXTURES))
    p.add_argument('--test-dir',help='Optional selected test bundle; read metadata only and replay every question')
    p.add_argument('--skip-corpus',action='store_true',help='Only parser, workflow and persistence checks')
    args = p.parse_args()
    report = run_suite(args.output_dir,args.fixtures_dir,args.test_dir,corpus=not args.skip_corpus)
    print(json.dumps(dict(passed=report['passed'],simulation_only=True,
        parser_cases=len(report.get('parser_cases',[])),workflow_cases=len(report.get('workflow_cases',[])),
        selected_questions=report.get('selected_sample_replay',{}).get('questions',0),
        report=str(Path(args.output_dir).resolve()/'report.json'),error=report.get('unexpected_error')),indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
