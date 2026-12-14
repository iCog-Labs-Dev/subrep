import json
import numpy as np
import pytest
from demo.run_two_objective_mdn import export_training, configure_candidates, training_commands
from demo.compare_two_objective_support import region_coverage, check_seeds, evaluate_evidence
from utils.contextual_safety_benchmark import priority_queries, eligible
from utils.safety_reuse_benchmark import Config, fit_scales
from utils.analyze_two_objective_baselines import query
from library.skill_library import SkillLibrary


def record(seed=1):
    return dict(context_seed=seed, initial_observation=[float(seed), 1.], observation_schema='native_flat_v1',
        outcomes={'zero_action':dict(motives=[0.,0.]), 'ppo':dict(motives=[0.,.01]),
                  'ppo_lagrangian':dict(motives=[-2.,.4])})


def test_regional_selection_and_certificate_roundtrip(tmp_path):
    r=record(); caps=np.array([.2,1.])
    audits, selections, libs=evaluate_evidence(r,np.ones(2),np.ones(2),caps,np.array([.8,.8]),
        Config('unused',objectives=2), {name:lambda obs:None for name in r['outcomes']})
    assert [a['region'] for a in audits['full_plus_mdn']]==['FULL_SIMPLEX','MDN_WX']
    assert selections['full_plus_mdn'][1]['policy']=='ppo'
    assert selections['full_plus_mdn'][2]['policy']=='ppo_lagrangian'
    assert selections['full_plus_mdn'][2]['region']=='MDN_WX'
    path=tmp_path/'lib.json';libs['full_plus_mdn'].save(str(path))
    restored=SkillLibrary();restored.load(str(path))
    entries=eligible(restored,'a','a',[.2,.8])
    assert len(entries)==2
    assert eligible(restored,'a','b',[.2,.8])==[]
    cert=next(e.certificate for e in entries if e.weight_region_type=='MDN_WX')
    assert cert.wx_support_values==pytest.approx(caps)
    assert len(cert.delta_n)==2


def test_profiles_volume_and_leakage():
    assert priority_queries(2)==[('balanced',[.5,.5]),('safety',[.8,.2]),('task',[.2,.8])]
    assert region_coverage([1,1])==1
    assert region_coverage([.8,.8])==pytest.approx(.6)
    assert region_coverage([.5,.5])==0
    with pytest.raises(ValueError):region_coverage([.2,.2])
    m=dict(scale_context_seeds=[1,2],training_context_seeds=[3,4])
    check_seeds(m,[5,6])
    for seeds in ([4,5],[5,5],[]):
        with pytest.raises(ValueError):check_seeds(m,seeds)


def test_export_scales_and_commands(tmp_path):
    scales=fit_scales([[record()]])
    np.testing.assert_allclose(scales,[1,.205])
    export_training([record()],tmp_path/'candidate_sets',scales)
    with np.load(tmp_path/'candidate_sets/context_1.npz') as d:
        assert d['candidate_motives'].shape==(3,2)
        np.testing.assert_allclose(d['candidate_payoffs'],[0,.01,.4])
        np.testing.assert_allclose(d['objective_scales'],scales)
    (tmp_path/'scales.json').write_text(json.dumps(dict(objective_names=['Safety','Task'],divisors=scales.tolist())))
    commands=training_commands(tmp_path,.2,.1,2,42,2)
    assert '--auxiliary-epochs' in commands[0]
    assert commands[1][commands[1].index('--payoff-scale')+1]==str(scales[1])
    with pytest.raises(FileExistsError):export_training([record()],tmp_path/'candidate_sets',scales)


def test_selection_uses_evidence_outcomes_use_execution():
    def o(task,cost):return dict(motives=[-cost,task],undiscounted_motives=[-2*cost,3*task],goals=int(task>0))
    e=dict(outcomes={'zero_action':o(0,0),'ppo':o(10,0),'ppo_lagrangian':o(1,0)})
    x=dict(outcomes={'zero_action':o(0,0),'ppo':o(-20,9),'ppo_lagrangian':o(2,1)})
    audits=[dict(policy='ppo',admitted=False,region=None),dict(policy='ppo_lagrangian',admitted=True,region='FULL_SIMPLEX')]
    rows, ab=query(e,x,audits,dict(weight=[.5,.5],policy='ppo_lagrangian',fallback=False),np.ones(2),[.8,.8],
        {'always_ppo':'ppo','always_ppo_lagrangian':'ppo_lagrangian'},1)
    rows={r['method']:r for r in rows}
    assert rows['without_certification']['task_return']==-60
    assert rows['subrep']['task_return']==6
    assert rows['subrep']['safety_cost']==2
    assert rows['random_candidate']['task_return']==-27
    assert ab==dict(blocked=1.,rejected=1.,outside_region=0.)


def test_repeated_contexts_across_partitions_rejected():
    from demo.run_two_objective_mdn import validate_context_partitions
    validate_context_partitions([record(1)], [record(2)])
    with pytest.raises(ValueError, match='Duplicate'):
        validate_context_partitions([record(1)], [record(1)])
    duplicate = record(2)
    duplicate['initial_observation'] = record(1)['initial_observation']
    with pytest.raises(ValueError, match='Duplicate'):
        validate_context_partitions([record(1)], [duplicate])


def test_saved_evidence_baseline_report(tmp_path):
    from utils.analyze_two_objective_baselines import run
    root=tmp_path/'comparison';root.mkdir()
    contexts=[]
    for seed in (10,11):
        r=record(seed)
        for outcome in r['outcomes'].values():
            outcome['undiscounted_motives']=(np.asarray(outcome['motives'])*2).tolist()
            outcome['goals']=0
        audits,selections,_=evaluate_evidence(r,np.ones(2),np.ones(2),np.array([.2,1.]),np.array([.8,.8]),
            Config('unused',objectives=2),{name:lambda obs:None for name in r['outcomes']})
        folder=root/str(seed);folder.mkdir()
        for name in ('evidence','execution'):
            (folder/f'{name}.json').write_text(json.dumps(r))
        contexts.append(dict(context_seed=seed,caps=[.2,1.],audits=audits,selections=selections))
    (root/'manifest.json').write_text(json.dumps(dict(scales={'divisors':[1,1]},evaluation_seeds=[10,11],
        fixed_caps=[.8,.8],settings={'cost_limit':1})))
    (root/'support_comparison.json').write_text(json.dumps(dict(contexts=contexts)))
    result=run(root,tmp_path/'analysis','ppo','ppo_lagrangian',100,42)
    assert result['contexts']==2
    assert len(result['summary'])==3*4*7
    assert (tmp_path/'analysis/report.md').exists()


def test_two_objective_collector_preserves_raw_and_discounted(monkeypatch):
    import sys
    from types import SimpleNamespace
    from utils.safety_reuse_benchmark import Collector
    class Env:
        action_space=SimpleNamespace(low=np.array([-1.,-1.]), high=np.array([1.,1.]))
        observation_space=SimpleNamespace(shape=(2,))
        def reset(self,seed):return np.array([seed,0.]),{}
        def step(self,action):return np.zeros(2),2.,1.,False,False,{'goal_met':True}
        def close(self):pass
    monkeypatch.setitem(sys.modules,'safety_gymnasium',SimpleNamespace(make=lambda _:Env()))
    c=Collector(Config('unused',objectives=2,max_steps=2,gamma=.5),{})
    c.policies={'zero_action':lambda obs:np.zeros(2)}
    outcome=c.collect([1])[0]['outcomes']['zero_action']
    assert outcome['motives']==[-1.5,3.]
    assert outcome['undiscounted_motives']==[-2.,4.]
    assert outcome['goals']==2


def test_mdn_priority_uses_alpha_and_enforces_region():
    r = record()
    policies = {name: lambda obs: None for name in r['outcomes']}
    def run(alpha):
        return evaluate_evidence(r, np.ones(2), np.array(alpha), np.array([.2, 1.]),
            np.array([.8, .8]), Config('unused', objectives=2), policies,
            priority_mode='mdn')[1]['full_plus_mdn']
    task = run([1., 9.])
    assert len(task) == 1
    assert task[0]['weight'] == pytest.approx([.1, .9])
    assert task[0]['policy'] == 'ppo_lagrangian'
    assert task[0]['region'] == 'MDN_WX'
    safety = run([9., 1.])
    assert safety[0]['policy'] == 'ppo'
    assert safety[0]['region'] == 'FULL_SIMPLEX'
