"""Train alpha last from candidate outcomes, with all other MDN parameters frozen.

Current-policy Dirichlet samples receive a fixed, externally specified utility.
Exact certification and regional applicability govern selection. This is an
optional outcome-based objective, not a predictor of user/MetaMo preferences.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from generator.train_mdn_margin_support import grouped_split
from utils.mdn_checkpoint_loader import load_mdn_checkpoint
from utils.support_geometry import worst_case_over_support_region


def freeze_except_alpha(model):
    model.eval()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith('distribution_head.'))
        parameter.grad = None


def load_data(directory, baseline, scales_file=None, payoff_scale=1.):
    """Load raw candidate sets; scale once, retain repeat observations and provenance."""
    if not np.isfinite(payoff_scale) or payoff_scale <= 0:
        raise ValueError('payoff_scale must be finite and positive')
    supplied = None if scales_file is None else np.asarray(json.loads(Path(scales_file).read_text())['divisors'], dtype=float)
    records, sources, reference = [], [], None
    for path in sorted(Path(directory).glob('*.npz')):
        with np.load(path, allow_pickle=False) as data:
            x = np.asarray(data['context'], dtype=np.float32)
            names = data['candidate_skill_ids'].astype(str)
            v = np.asarray(data['candidate_motives'], dtype=float)
            r = np.asarray(data['candidate_payoffs'], dtype=float)
            if x.ndim != 1 or not len(x) or names.ndim != 1 or len(names)<2 or len(set(names)) != len(names):
                raise ValueError('Require flat contexts and distinct candidate IDs')
            if v.ndim != 2 or v.shape[0] != len(names) or v.shape[1]<2 or r.shape != (len(names),):
                raise ValueError('Invalid candidate outcome dimensions')
            if not all(np.isfinite(a).all() for a in (x,v,r)) or (names==baseline).sum()!=1:
                raise ValueError('Require finite data and exactly one baseline candidate')
            if 'values_are_raw' in data and not bool(data['values_are_raw']):
                raise ValueError('Only raw outcomes are supported; refusing double scaling')
            embedded = np.asarray(data['objective_scales'], dtype=float) if 'objective_scales' in data else None
            scales = supplied if supplied is not None else embedded
            if scales is None:
                scales = np.ones(v.shape[1])
            if scales.shape != (v.shape[1],) or not np.isfinite(scales).all() or (scales<=0).any():
                raise ValueError('Invalid motive divisors')
            if supplied is not None and embedded is not None and (embedded.shape!=scales.shape or not np.allclose(embedded,scales)):
                raise ValueError('Supplied and embedded scales disagree')
            objective_names = tuple(map(str,data['objective_names'])) if 'objective_names' in data else tuple(f'objective_{i}' for i in range(v.shape[1]))
            if len(objective_names)!=v.shape[1] or len(set(objective_names))!=len(objective_names):
                raise ValueError('Invalid objective names')
            gamma = float(data['gamma']) if 'gamma' in data else None
            if gamma is not None and (not np.isfinite(gamma) or not 0<=gamma<=1):
                raise ValueError('Invalid discount')
            contract=(len(x), tuple(sorted(names)), objective_names, tuple(scales),str(data['env_id']) if 'env_id' in data else None,gamma)
            if reference is not None and contract!=reference:
                raise ValueError('Mixed dimensions, candidate pools, objective order, scales, environments or discounts')
            reference=contract
            b=int(np.flatnonzero(names==baseline)[0])
            # Stable lexical tie-breaking; baseline is fallback only.
            ids=sorted((i for i in range(len(names)) if i!=b),key=lambda i:names[i])+[b]
            records.append((x, (v[ids]-v[b])/scales, (r[ids]-r[b])/payoff_scale, v[ids], r[ids]))
            sources.append({'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    if not records:
        raise ValueError('No candidate-set NPZ files found')
    arrays=[np.stack([record[i] for record in records]) for i in range(5)]
    return dict(zip(('x','dn','dr','raw_motives','raw_payoffs'),arrays), sources=sources,
                objective_names=list(reference[2]), scales=[float(v) for v in reference[3]], env_id=reference[4], gamma=reference[5],
                candidate_names=sorted(str(n) for n in reference[1] if n!=baseline)+[baseline])


def admission_masks(dn, dr, caps, epsilon):
    """CDS then PDS union: PDS with nonnegative epsilon includes CDS."""
    full=dr+dn.min(-1)>=-epsilon
    regional=np.zeros_like(full)
    for i in range(len(dn)):
        for j in range(dn.shape[1]-1):
            regional[i,j]=dr[i,j]+worst_case_over_support_region(dn[i,j],caps[i])>=-epsilon
    full[:,-1]=False
    regional[:,-1]=False
    return torch.as_tensor(full),torch.as_tensor(regional)


def select(weights, dn, dr, full, regional, caps):
    """weights (S,B,M); return selected indices and whether no skill applies."""
    covered=(weights<=caps[None,:,:]+1e-9).all(-1)
    eligible=full[None,:,:] | (regional[None,:,:] & covered[:,:,None])
    fallback=~eligible.any(-1)
    eligible=eligible.clone()
    eligible[:,:,-1]=fallback
    scores=dr[None,:,:]+torch.einsum('sbm,bkm->sbk',weights,dn)
    return scores.masked_fill(~eligible,-torch.inf).argmax(-1),fallback


def reinforce_loss(alpha, utility, dn, dr, full, regional, caps, samples):
    distribution=torch.distributions.Dirichlet(alpha)
    # Detached current-policy samples: score-function gradient, not pathwise log_prob.
    weights=distribution.sample((samples,))
    chosen,_=select(weights,dn,dr,full,regional,caps)
    reward=utility[None,:,:].expand(samples,-1,-1).gather(-1,chosen[:,:,None]).squeeze(-1)
    mean_choice,_=select((alpha/alpha.sum(-1,keepdim=True)).detach()[None,:,:],dn,dr,full,regional,caps)
    baseline=utility.gather(-1,mean_choice[0,:,None]).squeeze(-1)
    advantage=(reward-baseline[None,:]).detach()
    return -(distribution.log_prob(weights)*advantage).mean()


def evaluate(model, x, dn, dr, full, regional, caps, utility, raw_motives, raw_payoffs, utility_weights):
    with torch.no_grad():
        alpha,_=model(x)
        proposed=alpha/alpha.sum(-1,keepdim=True)
        profiles={'alpha_mean':proposed,'balanced':torch.full_like(proposed,1/proposed.shape[1]),
                  'fixed_evaluation':torch.as_tensor(utility_weights,dtype=proposed.dtype).expand_as(proposed)}
        for j in range(proposed.shape[1]):
            w=torch.full_like(proposed,.2/(proposed.shape[1]-1));w[:,j]=.8
            profiles[f'focused_{j}']=w
        result={}
        for name,w in profiles.items():
            ids,fallback=select(w[None,:,:],dn,dr,full,regional,caps);ids=ids[0];row=torch.arange(len(ids))
            result[name]={'utility':float(utility[row,ids].mean()),'fallback_rate':float(fallback.float().mean()),
                          'regional_selection_rate':float((regional[row,ids]&~full[row,ids]&~fallback[0]).float().mean()),
                          'mean_raw_motives':raw_motives[row,ids].mean(0).tolist(),
                          'mean_raw_payoff':float(raw_payoffs[row,ids].mean()),
                          'selected_region_excludes_evaluation_weights_rate':float((regional[row,ids]&~full[row,ids]&~fallback[0]&~(torch.as_tensor(utility_weights,dtype=caps.dtype)<=caps+1e-9).all(-1)).float().mean()),
                          'inside_support_rate':float((w<=caps+1e-9).all(-1).float().mean()),
                          'selections':ids.tolist()}
        result['alpha_mean']['mean_weights']=proposed.mean(0).tolist()
        result['alpha_mean']['weight_std']=proposed.std(0,unbiased=False).tolist()
        result['alpha_mean']['different_from_fixed_evaluation']=sum(a!=b for a,b in zip(result['alpha_mean']['selections'],result['fixed_evaluation']['selections']))
        return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',required=True);p.add_argument('--base-checkpoint',required=True)
    p.add_argument('--output-dir',required=True);p.add_argument('--baseline-candidate-id',required=True)
    p.add_argument('--scales-file');p.add_argument('--payoff-scale',type=float,default=1.)
    p.add_argument('--utility-weights',type=float,nargs='+',required=True,
                   help='Fixed evaluation preference, never generated by alpha')
    p.add_argument('--utility-payoff-weight',type=float,default=1.)
    p.add_argument('--epsilon',type=float,default=.2)
    p.add_argument('--epochs',type=int,default=100);p.add_argument('--patience',type=int,default=15)
    p.add_argument('--samples',type=int,default=32);p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--learning-rate',type=float,default=.001);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--evaluate-only',action='store_true',help='Evaluate all supplied contexts without updates or splitting')
    args=p.parse_args(argv)
    numbers=[args.payoff_scale,args.epsilon,args.learning_rate,args.utility_payoff_weight,*args.utility_weights]
    if not np.isfinite(numbers).all() or min(args.epsilon,args.utility_payoff_weight)<0 or min(args.payoff_scale,args.learning_rate)<=0 or min(args.epochs,args.patience,args.samples,args.batch_size)<1 or args.seed<0:
        p.error('Invalid numerical settings')
    out=Path(args.output_dir)
    if out.exists():raise FileExistsError('Use a new output directory')
    data=load_data(args.data_dir,args.baseline_candidate_id,args.scales_file,args.payoff_scale)
    u=np.asarray(args.utility_weights)
    if u.shape!=(data['dn'].shape[-1],) or (u<0).any() or not np.isclose(u.sum(),1.):
        p.error('Utility weights must be nonnegative, sum to one, and match objectives')
    torch.manual_seed(args.seed)
    model=load_mdn_checkpoint(args.base_checkpoint,map_location='cpu')
    if model.input_dim!=data['x'].shape[1] or model.num_objectives!=len(u):
        raise ValueError('Checkpoint/data dimensions mismatch')
    freeze_except_alpha(model)
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    x,dn,dr,raw_motives,raw_payoffs=[torch.tensor(data[k],dtype=torch.float32) for k in ('x','dn','dr','raw_motives','raw_payoffs')]
    with torch.no_grad():caps=model(x)[1]
    full,regional=admission_masks(data['dn'],data['dr'],caps.numpy(),args.epsilon)
    utility=args.utility_payoff_weight*dr+(dn*torch.as_tensor(u,dtype=dn.dtype)).sum(-1)
    splits={'evaluation':np.arange(len(x))} if args.evaluate_only else grouped_split(data['x'],args.seed)
    def metrics(ids):
        return evaluate(model,x[ids],dn[ids],dr[ids],full[ids],regional[ids],caps[ids],utility[ids],raw_motives[ids],raw_payoffs[ids],u)
    initial={k:metrics(ids) for k,ids in splits.items() if k!='train'}
    best_epoch=0; history=[];gradient_max=0.
    if not args.evaluate_only:
        optimizer=torch.optim.Adam(model.distribution_head.parameters(),lr=args.learning_rate)
        best=initial['validation']['alpha_mean']['utility']; best_state=copy.deepcopy(model.state_dict());stale=0
        rng=np.random.default_rng(args.seed)
        for epoch in range(1,args.epochs+1):
            losses=[]
            order=rng.permutation(splits['train'])
            for start in range(0,len(order),args.batch_size):
                ids=order[start:start+args.batch_size];optimizer.zero_grad(set_to_none=True)
                alpha,_=model(x[ids]);loss=reinforce_loss(alpha,utility[ids],dn[ids],dr[ids],full[ids],regional[ids],caps[ids],args.samples)
                if not torch.isfinite(loss):raise ValueError('Nonfinite alpha loss')
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.distribution_head.parameters(),1.,error_if_nonfinite=True)
                gradient_max=max(gradient_max,float(norm));optimizer.step();losses.append(float(loss.detach()))
            val=metrics(splits['validation'])['alpha_mean']['utility']
            if val>best+1e-8:
                best=val;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict());stale=0
            else:stale+=1
            row={'epoch':epoch,'train_loss':float(np.mean(losses)),'validation_mean_selection_utility':val}
            history.append(row)
            if epoch==1 or epoch%10==0:print(row,flush=True)
            if stale>=args.patience:break
        model.load_state_dict(best_state)
    changed=[k for k,v in model.state_dict().items() if not torch.equal(v,before[k])]
    if any(not k.startswith('distribution_head.') for k in changed):
        raise RuntimeError('A frozen component changed')
    report={'settings':vars(args),'objective_names':data['objective_names'],'scales':data['scales'],
            'env_id':data['env_id'],'gamma':data['gamma'],'candidate_names':data['candidate_names'],
            'sources':data['sources'],'base_sha256':hashlib.sha256(Path(args.base_checkpoint).read_bytes()).hexdigest(),
            'scales_sha256':hashlib.sha256(Path(args.scales_file).read_bytes()).hexdigest() if args.scales_file else None,
            'splits':{k:v.tolist() for k,v in splits.items()},'initial':initial,
            'final':{k:metrics(ids) for k,ids in splits.items() if k!='train'},'history':history,
            'best_epoch':best_epoch,'max_alpha_gradient_norm':gradient_max,'changed_parameters':changed,
            'frozen_parameters_unchanged':True,
            'method':'On-policy sampled Dirichlet score-function gradient; frozen representation/support/auxiliary; fixed utility; checkpoint chosen by deterministic mean-priority selection utility.',
            'scope':'Offline development replay. Base checkpoint may have seen these contexts. Same outcomes used for evidence and utility; not fresh simulator performance. With payoff coefficient 1, fixed evaluation weights maximize utility within their own eligible pool; alpha may change regional eligibility. Certification applies at selection weights, not necessarily evaluation weights. Mean-weight evaluation does not establish sampled deployment performance.'}
    out.mkdir(parents=True)
    if not args.evaluate_only:
        base=torch.load(args.base_checkpoint,map_location='cpu',weights_only=False)
        saved={k:copy.deepcopy(base[k]) for k in ('auxiliary_target_normalization','auxiliary_q_calibration','support_training','model_config') if isinstance(base,dict) and k in base}
        saved.update(model_state_dict=model.state_dict(),alpha_training=report,training_protection={'freeze_trunk':True,'alpha_trained_last':True})
        torch.save(saved,out/'alpha.pth')
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('Summary:',out/'summary.json')
    if not args.evaluate_only:print('Checkpoint:',out/'alpha.pth')
    for part,values in report['final'].items():
        print(part,{k:round(v['utility'],6) for k,v in values.items()})


if __name__=='__main__':main()
