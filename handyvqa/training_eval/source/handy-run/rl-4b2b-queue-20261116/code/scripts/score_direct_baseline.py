"""Post-score saved direct predictions; never rerun the evaluated VLM."""
import argparse
import json
import os
from pathlib import Path
from itertools import groupby

from gu_sft.direct_baseline import parse_answer
from gu_sft.evaluate_test import load_subset, score
from gu_sft.rollout import atomic_json, sha256
from gu_sft.validation_metrics import binary_auroc


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-dir',required=True)
    parser.add_argument('--predictions',required=True)
    parser.add_argument('--roberta-model',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    target=Path(args.output)
    if target.exists():
        raise FileExistsError(target)
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    gold,prompts=load_subset(args.test_dir)
    predictions=[json.loads(line) for line in Path(args.predictions).read_text().splitlines() if line.strip()]
    metrics=score(gold,prompts,predictions,context='video_only')
    if metrics['metrics']['overall']['received']!=len(gold):
        raise ValueError('Expected complete predictions for this post-evaluation report')
    by_id={p['question_id']:p for p in predictions}
    pairs=[]
    for row in gold:
        pred=by_id[row['question_id']]
        value=parse_answer(pred['response'],prompts[row['question_id']])
        answer=value['answer']
        pairs.append(dict(question_id=row['question_id'],question_type=row['question_type'],
                          gold_answers=row['answer_idx'],predicted_answer=answer,
                          correct=answer in row['answer_idx'],confidence=value['confidence'],
                          report=value['report'],selected_option='' if answer is None else row['options'][answer],
                          reference=[row['options'][i] for i in row['answer_idx']]))
    if sum(p['correct'] for p in pairs)!=metrics['metrics']['overall']['correct']:
        raise ValueError('Independent raw-response parsing disagrees with the scorer')
    answered=[p for p in pairs if p['predicted_answer'] is not None]
    def auroc(rows):
        labels=[int(p['correct']) for p in rows]
        values=[p['confidence'] for p in rows]
        value=binary_auroc(labels,values)
        # Independent rank-sum implementation, including average ranks for ties.
        positive_ranks,offset=0.0,0
        for _,group in groupby(sorted(zip(values,labels)),key=lambda item:item[0]):
            group=list(group)
            positive_ranks+=sum(y for _,y in group)*(offset+(len(group)+1)/2)
            offset+=len(group)
        positives=sum(labels)
        independent=(positive_ranks-positives*(positives+1)/2)/(positives*(len(labels)-positives))
        if abs(value-independent)>1e-12:
            raise ValueError('Independent AUROC implementations disagree')
        return dict(value=value,scored=len(rows),correct=sum(labels),incorrect=len(rows)-sum(labels))
    result=dict(status='computing_bertscore',simulation_only=False,
                accuracy=metrics['metrics']['overall'],
                confidence_correctness_auroc=dict(**auroc(answered),
                    population='Valid non-abstaining answers; same convention as gu_sft.validation_metrics'),
                confidence_correctness_auroc_including_abstentions=dict(**auroc(pairs),
                    population='All valid answers; abstentions count as incorrect and use their emitted confidence'),
                auroc_definition='Positive means answer correct; score is model-reported confidence, not option probabilities.',
                reference_definition='All accepted option texts from official annotations; BERTScore uses its multi-reference maximum policy. No gold evidence report is available.',
                source_files=dict(test_dir=str(Path(args.test_dir).resolve()),
                                  predictions=str(Path(args.predictions).resolve())),
                sha256=dict(predictions=sha256(args.predictions),
                            annotations=sha256(Path(args.test_dir)/'test.jsonl'),script=sha256(__file__)),
                per_question=pairs)
    target.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(target,result)
    import torch
    import bert_score
    from bert_score import BERTScorer
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model=Path(args.roberta_model).resolve()
    scorer=BERTScorer(model_type=str(model),num_layers=17,lang='en',device='cpu',
                     batch_size=8,nthreads=2,idf=False,rescale_with_baseline=False,use_fast_tokenizer=False)
    result['bertscore_configuration']=dict(model=str(model),num_layers=17,idf=False,
        rescale_with_baseline=False,use_fast_tokenizer=False,device='cpu',batch_size=8,
        bert_score_version=bert_score.__version__,hash=scorer.hash,
        source=json.loads((model/'metric_model_source.json').read_text()))
    for field in ('report','selected_option'):
        available=[i for i,p in enumerate(pairs) if p[field].strip()]
        values=[dict(precision=0.0,recall=0.0,f1=0.0) for _ in pairs]
        precision,recall,f1=scorer.score([pairs[i][field] for i in available],
                                        [pairs[i]['reference'] for i in available])
        for j,i in enumerate(available):
            values[i]=dict(precision=float(precision[j]),recall=float(recall[j]),f1=float(f1[j]))
        name=field+'_vs_gold_option_bertscore'
        result[name]=dict(**{k:sum(v[k] for v in values)/len(values) for k in ('precision','recall','f1')},
                          total=len(pairs),nonempty=len(available),empty_candidate_policy='Zero score, retained in overall mean')
        for pair,value in zip(pairs,values):
            pair[name]=value
        atomic_json(target,result)
        print(json.dumps({name:result[name]}),flush=True)
    result['status']='complete'
    atomic_json(target,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_question','source_files','sha256')},indent=2),flush=True)


if __name__=='__main__':
    main()
