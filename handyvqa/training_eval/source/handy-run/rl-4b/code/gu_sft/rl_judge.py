"""Strict, cached, text-only report-judge protocol. No model imports here."""
from decimal import Decimal, DecimalException
import hashlib
import http.client
import json
import math
import os
import time
from pathlib import Path
import urllib.error
import urllib.request

from TubeletGraph.vlm_response import loads as strict_json, unwrap_response

PROMPT = (Path(__file__).parent/'prompts/report_judge.txt').read_text()
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode()).hexdigest()


def parse_judge_output(text, output_format='score_only'):
    # Only complete internal judge wrappers may be removed; never extract a
    # plausible number from prose. Policy action parsing stays unchanged.
    decoded = unwrap_response(text)
    value = strict_json(decoded)
    if output_format == 'score_only':
        score = value
    elif output_format == 'score_reason_json':
        # Explicit compatibility for historical receipts, never the new wire format.
        if not isinstance(value,dict) or set(value) != {'score','reason'}:
            raise ValueError('Judge must return exactly score and reason')
        score = value['score']
        if not isinstance(value['reason'],str) or not value['reason'].strip():
            raise ValueError('Judge reason must be a nonempty sentence')
    else:
        raise ValueError('Unknown judge output format')
    if (type(score) not in (int,float) or not 0 <= score <= 1 or not math.isfinite(score)
            or Decimal(str(score)).normalize().as_tuple().exponent < -2):
        raise ValueError('Judge score must be finite in [0,1] with at most two decimal places')
    if output_format == 'score_only':
        try:
            exact = Decimal(decoded)
            if not 0 <= exact <= 1 or exact != exact.quantize(Decimal('0.01')):
                raise ValueError('Judge score must be in [0,1] with at most two decimal places')
        except DecimalException as exc:
            raise ValueError('Invalid numeric judge score') from exc
    result = dict(score=float(score))
    if output_format == 'score_reason_json':
        result['reason'] = value['reason'].strip()
    return result


def judge_input(question,options,gold_answer,report):
    if (not isinstance(question,str) or not question.strip() or not isinstance(options,list)
            or not options or any(not isinstance(option,str) or not option.strip() for option in options)
            or type(gold_answer) is not int or not 0 <= gold_answer < len(options)
            or not isinstance(report,str)):
        raise ValueError('Judge requires question, all option texts, gold option index, and report')
    # Never supply the sampled answer index/confidence, generated reasoning,
    # gold report, images, or history. The report is data inside JSON.
    return dict(question=question,options=list(options),gold_option=options[gold_answer],report=report)


def request_digest(item,configuration):
    return hashlib.sha256(json.dumps(dict(input=item,configuration=configuration),
        sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def model_fingerprint(folder):
    folder = Path(folder).resolve(strict=True)
    names = ('config.json','model.safetensors.index.json','tokenizer_config.json',
             'tokenizer.json','chat_template.json','chat_template.jinja')
    files = {name:hashlib.sha256((folder/name).read_bytes()).hexdigest()
             for name in names if (folder/name).is_file()}
    weights = sorted(folder.glob('*.safetensors'))
    if not weights:
        raise ValueError('Judge has no local safetensors weights')
    files['weights'] = [(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in weights]
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()


def judge_configuration(folder):
    return dict(design='paper_judge_v2_score_only',output_format='score_only',model=str(Path(folder).resolve()),
                model_fingerprint=model_fingerprint(folder),prompt_sha256=PROMPT_SHA256,
                dtype='bfloat16',inference_batch_size=1,
                do_sample=False,max_new_tokens=16,max_input_tokens=4096,enable_thinking=False,
                add_special_tokens=False,invalid_output_retries=2,
                unscorable_policy='mask_entire_prompt_group_v1')


class JudgeContextLimit(ValueError):
    """One report exceeds the judge context; never truncate its evidence."""


def unscorable_receipt(item,configuration,attempts,kind,error):
    return dict(status='unscorable',failure_kind=kind,error=str(error),
                configuration=configuration,request_sha256=request_digest(item,configuration),
                raw_attempts=attempts)


class JudgeClient:
    def __init__(self,state_file,model):
        self.state = json.loads(Path(state_file).read_text())
        self.configuration = judge_configuration(model)
        self.last_results = []
        self.timeout = float(os.environ.get('GU_RL_JUDGE_TIMEOUT_SECONDS', '600'))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('Judge HTTP timeout must be positive and finite')
        if self.state['configuration'] != self.configuration:
            raise ValueError('Judge server model/prompt/configuration does not match the requested judge')

    def score_many(self,items):
        if not items:
            return []
        request = urllib.request.Request(self.state['url']+'/score',
            data=json.dumps(dict(items=items),ensure_ascii=False).encode(),method='POST',
            headers={'Content-Type':'application/json','Authorization':'Bearer '+self.state['token']})
        # Cached, idempotent requests can safely retry transient HTTP/network
        # failures. Authentication/configuration/protocol errors still surface.
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request,timeout=self.timeout) as response:
                    results = strict_json(response.read().decode())['results']
                break
            except (urllib.error.URLError,TimeoutError,ConnectionError,http.client.HTTPException) as exc:
                if isinstance(exc,urllib.error.HTTPError) and exc.code not in (500,502,503,504):
                    raise
                if attempt==2:
                    raise
                time.sleep(.5*(attempt+1))
        if not isinstance(results,list) or len(results) != len(items):
            raise ValueError('Judge returned the wrong result count')
        for item,result in zip(items,results):
            validate_receipt(item,result,self.configuration)
        return results


def validate_receipt(item,result,configuration):
    if not isinstance(result,dict):
        raise ValueError('Judge receipt must be an object')
    if result.get('request_sha256') != request_digest(item,configuration):
        raise ValueError('Judge receipt does not match the report/question/model/prompt')
    if result.get('configuration') != configuration:
        raise ValueError('Judge receipt has a different frozen configuration')
    output_format = configuration.get('output_format','score_reason_json')
    if result.get('status')=='unscorable':
        if configuration.get('unscorable_policy')!='mask_entire_prompt_group_v1':
            raise ValueError('Unscorable judge receipt was not enabled in this run')
        attempts=result.get('raw_attempts')
        kind=result.get('failure_kind')
        if (kind not in ('invalid_output','context_limit','out_of_memory')
                or 'score' in result or 'reason' in result
                or not isinstance(result.get('error'),str) or not result['error']
                or not isinstance(attempts,list) or any(not isinstance(raw,str) for raw in attempts)
                or len(attempts)>configuration['invalid_output_retries']+1):
            raise ValueError('Invalid unscorable judge receipt')
        if kind=='invalid_output':
            if len(attempts)!=configuration['invalid_output_retries']+1:
                raise ValueError('Invalid judge output must exhaust the repair attempts')
            for raw in attempts:
                try:
                    parse_judge_output(raw,output_format)
                except (ValueError,TypeError):
                    continue
                raise ValueError('A valid judge score cannot be marked unscorable')
        return None
    if output_format == 'score_only':
        if 'reason' in result:
            raise ValueError('Score-only receipt cannot contain a generated reason')
        payload = result.get('score')
    else:
        payload = {key:result.get(key) for key in ('score','reason')}
    parsed = parse_judge_output(json.dumps(payload),output_format)
    attempts = result.get('raw_attempts')
    if (not isinstance(attempts,list) or not 1 <= len(attempts) <= configuration['invalid_output_retries']+1
            or any(not isinstance(attempt,str) for attempt in attempts)
            or parse_judge_output(attempts[-1],output_format) != parsed):
        raise ValueError('Judge receipt score disagrees with the raw model output')
    return parsed['score']
