import json
import numpy as np
import pytest
import torch

from generator.mdn import MotiveDecompositionNetwork
from generator.train_mdn_alpha import (freeze_except_alpha, load_data, admission_masks,
                                      select, reinforce_loss, main)
from generator.train_mdn_margin_support import grouped_split, margin_loss
from utils.mdn_checkpoint_loader import load_mdn_checkpoint
from certification.pds_test import PDSGate


def fixture_data(tmp_path, m=2):
    root=tmp_path/'data';root.mkdir()
    for i in range(16):
        motives=np.zeros((3,m));motives[1,0]=1.;motives[2,1]=1.
        np.savez(root/f'{i:02}.npz', context=np.array([i/16,1.,0.],np.float32),
                 candidate_skill_ids=['idle','a','b'],candidate_payoffs=[0.,0.,0.],
                 candidate_motives=motives,values_are_raw=True, objective_scales=np.ones(m))
    torch.manual_seed(10)
    model=MotiveDecompositionNetwork(input_dim=3,num_objectives=m,hidden_dim=8,num_skills=4)
    base=tmp_path/'base.pth'
    torch.save({'model_state_dict':model.state_dict(),'auxiliary_target_normalization':{'mean':[1.]*m,'std':[2.]*m},
                'auxiliary_q_calibration':{'slope':[1.]*m},'support_training':{'original':True}},base)
    return root,base,model


@pytest.mark.parametrize('m',[2,3,4])
def test_exact_gates_and_fallback(m):
    rng=np.random.default_rng(5);dn=rng.normal(size=(4,5,m));dr=rng.normal(size=(4,5));caps=np.full((4,m),.8)
    full,regional=admission_masks(dn,dr,caps,.2)
    for i in range(4):
        for k in range(4):
            assert bool(full[i,k])==PDSGate(.2).admit(dr[i,k],dn[i,k])
            assert bool(regional[i,k])==PDSGate(.2).admit(dr[i,k],dn[i,k],support_values=caps[i])
    full[:]=False;regional[:]=False
    chosen,fall=select(torch.full((2,4,m),1/m),torch.tensor(dn,dtype=torch.float32),torch.tensor(dr,dtype=torch.float32),full,regional,torch.tensor(caps))
    assert (chosen==4).all() and fall.all()


def test_current_policy_gradient_updates_alpha_only_and_support_preserves_it():
    torch.manual_seed(3)
    model=MotiveDecompositionNetwork(input_dim=3,num_objectives=2,hidden_dim=8,num_skills=4)
    freeze_except_alpha(model)
    x=torch.ones(12,3);dn=torch.tensor([[[1.,0.],[0.,1.],[0.,0.]]]*12);dr=torch.zeros(12,3)
    full=torch.tensor([[True,True,False]]*12);caps=torch.ones(12,2)
    initial={k:v.clone() for k,v in model.state_dict().items()}
    opt=torch.optim.Adam(model.distribution_head.parameters(),lr=.03)
    with torch.no_grad():before=model(x)[0];before_mean=(before[:,0]/before.sum(-1)).mean()
    for _ in range(15):
        opt.zero_grad();alpha,_=model(x)
        loss=reinforce_loss(alpha,dn[:,:,0],dn,dr,full,full,caps,128)
        loss.backward();assert model.distribution_head.weight.grad.abs().sum()>0;opt.step()
    with torch.no_grad():after=model(x)[0];after_mean=(after[:,0]/after.sum(-1)).mean()
    assert after_mean>before_mean
    for k,v in model.state_dict().items():
        if not k.startswith('distribution_head.'):assert torch.equal(v,initial[k])
    # A real support optimization step must not perturb trained alpha.
    for n,p in model.named_parameters():p.requires_grad_(n.startswith('support_head.'));p.grad=None
    support_opt=torch.optim.Adam(model.support_head.parameters(),lr=.01)
    support_opt.zero_grad();loss,_=margin_loss(model(x)[1],dn,dr,.2,.1);loss.backward();support_opt.step()
    assert torch.equal(model(x)[0],after)


@pytest.mark.parametrize('m',[2,3,4])
def test_cli_roundtrip_and_evaluate(tmp_path,m):
    root,base,original=fixture_data(tmp_path,m)
    output=tmp_path/'train'
    args=['--data-dir',str(root),'--base-checkpoint',str(base),'--output-dir',str(output),
          '--baseline-candidate-id','idle','--utility-weights',*map(str,[1.]+[0.]*(m-1)),
          '--epochs','3','--samples','16','--batch-size','8']
    main(args)
    report=json.loads((output/'summary.json').read_text());assert report['frozen_parameters_unchanged']
    assert report['max_alpha_gradient_norm']>0
    assert report['final']['test']['alpha_mean']['utility']<=report['final']['test']['fixed_evaluation']['utility']+1e-6
    loaded=load_mdn_checkpoint(output/'alpha.pth')
    for k,v in original.state_dict().items():
        if not k.startswith('distribution_head.'):assert torch.equal(v,loaded.state_dict()[k])
    payload=torch.load(output/'alpha.pth',weights_only=False)
    assert payload['support_training']=={'original':True}
    assert payload['auxiliary_target_normalization']['std']==[2.]*m
    from generator.mdn_auxiliary_trainer import MDNAuxiliaryTrainer
    from generator.mdn_trainer import MDNTrainer
    with pytest.raises(ValueError,match='protected'):MDNAuxiliaryTrainer(loaded)
    with pytest.raises(ValueError,match='Protected'):MDNTrainer(loaded)
    evalargs=args.copy();evalargs[evalargs.index('--output-dir')+1]=str(tmp_path/'eval')
    evalargs[evalargs.index('--base-checkpoint')+1]=str(output/'alpha.pth')
    main(evalargs+['--evaluate-only'])
    e=json.loads((tmp_path/'eval/summary.json').read_text())
    assert e['changed_parameters']==[] and len(e['splits']['evaluation'])==16
    with pytest.raises(FileExistsError):main(args)


def test_scaling_and_group_splits(tmp_path):
    root,_,_=fixture_data(tmp_path)
    d=load_data(root,'idle');assert d['candidate_names']==['a','b','idle']
    contexts=np.repeat(d['x'],2,axis=0);splits=grouped_split(contexts,42)
    sets=[{tuple(contexts[i]) for i in ids} for ids in splits.values()]
    assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
    scale=tmp_path/'scale.json';scale.write_text(json.dumps({'divisors':[2,1]}))
    with pytest.raises(ValueError,match='disagree'):load_data(root,'idle',scale)
    with pytest.raises(ValueError,match='baseline'):load_data(root,'missing')
    with pytest.raises(ValueError):load_data(root,'idle',payoff_scale=float('nan'))


def test_support_cli_preserves_alpha_metadata(tmp_path,monkeypatch):
    import sys
    from generator.train_mdn_margin_support import main as support_main
    root,base,model=fixture_data(tmp_path)
    payload=torch.load(base,weights_only=False);payload.update(alpha_training={'test':True},training_protection={'freeze_trunk':True})
    torch.save(payload,base)
    monkeypatch.setattr(sys,'argv',['train','--data-dir',str(root),'--base-checkpoint',str(base),'--output-dir',str(tmp_path/'support'),'--baseline-candidate-id','idle','--epochs','2'])
    support_main()
    loaded=torch.load(tmp_path/'support/support.pth',weights_only=False)
    assert loaded['alpha_training']=={'test':True}
    assert loaded['training_protection']['freeze_trunk']
    x=torch.ones(3)
    assert torch.equal(model(x)[0],load_mdn_checkpoint(tmp_path/'support/support.pth')(x)[0])


def test_regional_selection_does_not_imply_evaluation_priority_coverage():
    from generator.train_mdn_alpha import evaluate
    model=MotiveDecompositionNetwork(input_dim=3,num_objectives=2,hidden_dim=8,num_skills=4)
    with torch.no_grad():
        model.distribution_head.weight.zero_()
        model.distribution_head.bias.copy_(torch.tensor([-1.,2.]))
    x=torch.ones(1,3);dn=torch.tensor([[[-1.,1.],[0.,0.]]]);dr=torch.zeros(1,2)
    full=torch.tensor([[False,False]]);regional=torch.tensor([[True,False]]);caps=torch.tensor([[.2,.9]])
    result=evaluate(model,x,dn,dr,full,regional,caps,torch.tensor([[1.,0.]]),dn,dr,[.5,.5])
    assert result['alpha_mean']['regional_selection_rate']==1
    assert result['alpha_mean']['selected_region_excludes_evaluation_weights_rate']==1
    assert result['fixed_evaluation']['fallback_rate']==1
