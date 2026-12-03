"""A conservative, explicit plateau check; budget completion is not convergence."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def assess(rows):
    training = [r for r in rows if r['event']=='train']
    subset = [r for r in rows if r['event']=='validation' and r.get('scope')=='fixed-subset']
    full = [r for r in rows if r['event']=='validation' and r.get('scope')=='full']
    complete = [r for r in rows if r['event']=='training_schedule_complete']
    last = subset[-3:]
    losses = [r['loss_example_mean'] for r in last]
    accuracies = [r['token_accuracy'] for r in last]
    finite = bool(training and full and all(math.isfinite(r['loss']) and math.isfinite(r['grad_norm']) for r in training)
                  and all(math.isfinite(r['loss_example_mean']) and math.isfinite(r['token_accuracy']) for r in subset+full))
    spread = (max(losses)-min(losses))/max(abs(sum(losses)/len(losses)),1e-12) if losses else None
    accuracy_spread = max(accuracies)-min(accuracies) if accuracies else None
    budget_complete = bool(complete and training and full and complete[-1]['mode']=='full' and complete[-1]['global_step']==10000
                           and training[-1]['global_step']==10000 and full[-1]['global_step']==10000)
    checks = {'budget_complete':budget_complete,'finite_loss_and_gradients':finite,
              'three_comparable_late_validations':len(last)==3 and [r['global_step'] for r in last]==[6000,8000,10000],
              'late_relative_loss_spread_at_most_5pct':spread is not None and spread<=.05,
              'late_accuracy_spread_at_most_3pp':accuracy_spread is not None and accuracy_spread<=.03,
              'cosine_schedule_ended_at_zero':bool(training and abs(training[-1]['lr'])<1e-12)}
    return {'converged':all(checks.values()),'checks':checks,'global_step':training[-1]['global_step'] if training else 0,
            'criterion':'Fixed 256-example subset with fixed validation RNG: final three checks at 6000/8000/10000 have relative loss range <=5% and accuracy range <=3pp; all training loss/gradients finite; final full validation and zero LR required.',
            'relative_loss_spread':spread,'accuracy_spread':accuracy_spread,
            'late_validation':[{'step':r['global_step'],'loss':r['loss_example_mean'],'accuracy':r['token_accuracy']} for r in last],
            'final_full_validation':full[-1] if full else None,
            'limitation':'Observed validation plateau under this explicit criterion, not a proof of globally optimal weights.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    a=p.parse_args();path=a.run/'metrics.jsonl'
    report=assess([json.loads(line) for line in path.read_text().splitlines()])
    report['metrics_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    (a.run/'convergence-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
