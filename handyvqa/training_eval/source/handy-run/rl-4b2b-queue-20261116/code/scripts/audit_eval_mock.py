"""Stage-by-stage CPU/JSON evaluation audit, with no models, GPU or job submission."""
import argparse
from contextlib import redirect_stdout
import importlib
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from scripts.mock_eval_pipeline import SafetyGuard, run_suite, REPO
from gu_sft.rollout import atomic_json, sha256


GROUPS = {
    'data_filter_selection_and_scoring': ['test_prepare_test','test_test_set','test_eval_domains'],
    'policy_prompt_and_action_loop': ['test_inference','test_rollout'],
    'actual_prompts_and_all_response_parsers': ['test_prompt_parser_contracts','test_vlm_response','test_state_change_response'],
    'narrate_and_json_retry_diagnostics': ['test_tool_json'],
    'actual_worker_and_policy_boundaries': ['test_eval_worker_boundaries'],
    'downstream_bridge_final_extraction_and_interruptions': ['test_eval_downstream'],
    'timeouts_and_merge': ['test_eval_preparation'],
    'real_readiness_gate_and_mock_submission': ['test_eval_readiness_contracts','test_smoke_submission'],
    'response_failure_continuation_and_scoring': ['test_eval_response_failures','test_eval_parse_step_continuation'],
    'harness_detects_deliberate_regressions': ['test_mock_eval_pipeline'],
}
# Replaced by model-free equivalents in test_eval_worker_boundaries. Never skip
# them silently or import Torch/run real children in this JSON audit.
REPLACED = {
    'test_rollout.RolloutTests.test_atomic_record_and_subprocess_failure_timeout':
        'Mock Popen process-group timeout test plus atomic worker/persistence tests',
    'test_rollout.RolloutTests.test_cli_atomic_resume_and_scorer_integration':
        'JSON persistence checks, real worker interface, readiness/scoring tests; no CUDA query',
}


def flatten(suite):
    for value in suite:
        if isinstance(value,unittest.TestSuite):
            yield from flatten(value)
        else:
            yield value


class RecordedResult(unittest.TextTestResult):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.passed_ids=[]

    def addSuccess(self,test):
        self.passed_ids.append(test.id())
        super().addSuccess(test)


def audit(output, test_dir):
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,simulation_only=True,gpu_execution_verified=False,groups={},
                replaced_non_json_tests=REPLACED,
                limitations=['No real model weights, tokenization, pixel tensors, GPU kernels or visual accuracy verified.',
                             'Graph CV outputs and recognition/segmentation dependencies are JSON mocks.',
                             'Specialist event dictionaries have no available exact training schema; only the documented envelope is verified.'])
    atomic_json(output/'report.json',report)
    old_path=sys.path[:]
    sys.path.insert(0,str(REPO/'tests'))
    try:
        # Import the lightweight test definitions before the guard patches Policy;
        # no test module is allowed to load model libraries.
        suites={name:unittest.TestSuite(test for module in modules
                     for test in flatten(unittest.defaultTestLoader.loadTestsFromModule(importlib.import_module(module)))
                     if test.id() not in REPLACED) for name,modules in GROUPS.items()}
        for name,suite in suites.items():
            log=io.StringIO()
            with SafetyGuard() as guard, redirect_stdout(log), \
                 patch.dict(os.environ,MOCK_AUDIT_ARTIFACTS=str(output/'worker-artifacts')):
                result=unittest.TextTestRunner(stream=log,verbosity=2,resultclass=RecordedResult).run(suite)
                item=dict(passed=result.wasSuccessful() and not result.skipped and not guard.attempts,
                          tests=result.testsRun,passed_ids=result.passed_ids,
                          failures=[{'test':test.id(),'traceback':error} for test,error in result.failures],
                          errors=[{'test':test.id(),'traceback':error} for test,error in result.errors],
                          skipped=[{'test':test.id(),'reason':reason} for test,reason in result.skipped],
                          forbidden_boundary_attempts=guard.attempts)
            report['groups'][name]=item
            atomic_json(output/(name+'.json'),dict(item,simulation_only=True,log=log.getvalue()))
            atomic_json(output/'report.json',report)
            print(json.dumps(dict(stage=name,passed=item['passed'],tests=item['tests'])),flush=True)
        suite_report=run_suite(output/'full-json-replay',test_dir=test_dir)
        report['full_json_replay']=dict(passed=suite_report['passed'],
            report=str(output/'full-json-replay/report.json'),parser_cases=len(suite_report.get('parser_cases',[])),
            workflows=len(suite_report.get('workflow_cases',[])),
            questions=suite_report.get('selected_sample_replay',{}).get('questions'),
            persistence_checks=len(suite_report.get('persistence',{}).get('checks',[])))
        report['tests_run']=sum(group['tests'] for group in report['groups'].values())
        report['passed']=all(g['passed'] for g in report['groups'].values()) and suite_report['passed']
        files=set(suite_report['code_sha256'])|{'scripts/audit_eval_mock.py','scripts/submit_after_smoke.py',
            'scripts/check_eval_hardware.py','gu_sft/smoke_tools.py','gu_sft/prepare_test.py',
            'scripts/prepare_handyvqa_test.py','gu_sft/vision.py'}
        files|={f'tests/{module}.py' for modules in GROUPS.values() for module in modules}
        files.update({'scripts/prepare_handyvqa_validation.py', 'scripts/eval_domains.py'})
        report['code_sha256']={name:sha256(REPO/name) for name in sorted(files)}
        report['fixture_sha256']=suite_report['fixture_sha256']
        atomic_json(output/'report.json',report)
    finally:
        sys.path[:]=old_path
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True,help='Fresh directory under scratch')
    parser.add_argument('--test-dir',required=True)
    args=parser.parse_args()
    report=audit(args.output_dir,args.test_dir)
    print(json.dumps(dict(passed=report['passed'],tests_run=report['tests_run'],
                         full_json_replay=report['full_json_replay'],
                         report=str(Path(args.output_dir).resolve()/'report.json')),indent=2),flush=True)
    raise SystemExit(0 if report['passed'] else 1)


if __name__=='__main__':
    main()
