"""Generate four figures and a benchmark report from saved, paired evidence only."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

STRATEGIES = ('full_simplex', 'full_plus_fixed', 'full_plus_mdn')
LABELS = ('Full simplex', 'Fixed region', 'MDN region')
COLORS = ('#4477AA', '#EE9944', '#228833')
METHODS = {'always_ppo': 'Always PPO', 'always_ppo_lagrangian': 'Always PPO-Lagrangian',
           'random_candidate': 'Random candidate', 'random_certified': 'Random certified',
           'without_certification': 'Without restrictions', 'zero_action': 'Idle'}


def load_verified(root):
    root = Path(root)
    analysis = json.loads((root/'baselines/analysis.json').read_text())
    comparison = json.loads((root/'comparison/support_comparison.json').read_text())
    manifest = json.loads((root/'comparison/manifest.json').read_text())
    for relative, expected in analysis['source_sha256'].items():
        if hashlib.sha256((root/'comparison'/relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Saved analysis no longer matches evidence: {relative}')
    ids = [c['context_seed'] for c in comparison['contexts']]
    if ids != manifest['evaluation_seeds'] or len(set(ids)) != len(ids) or len(ids) != analysis['contexts']:
        raise ValueError('Evaluation context mismatch')
    return analysis, comparison, manifest


def lookup(analysis, strategy, priority='overall', method='subrep'):
    matches = [r for r in analysis['summary'] if (r['strategy'], r['priority'], r['method']) == (strategy, priority, method)]
    if len(matches) != 1:
        raise ValueError('Missing or duplicate summary row')
    return matches[0]


def save(fig, out, name):
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(out/f'{name}.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def figures(a, c, out):
    summary = [c['summary'][s] for s in STRATEGIES]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(3)
    full = [100*r['full_simplex']/r['total'] for r in summary]
    extra = [100*r['additional_regional']/r['total'] for r in summary]
    axes[0].bar(x, full, color=COLORS[0], label='Full-simplex admission')
    axes[0].bar(x, extra, bottom=full, color=COLORS[2], label='Additional regional admission')
    for i, r in enumerate(summary):
        axes[0].text(i, full[i]+extra[i]+1.5, f"{r['admitted']}/{r['total']}\n({r['admission_rate']:.1%})", ha='center', fontsize=9)
    axes[0].set(ylim=(0, 100), ylabel='Policy–context pairs admitted (%)', title='Admission')
    values = [100*r['regional_selections']/r['queries'] for r in summary]
    axes[1].bar(x, values, color=COLORS)
    for i, r in enumerate(summary):
        axes[1].text(i, values[i]+.7, f"{r['regional_selections']}/{r['queries']}\n({values[i]:.1f}%)", ha='center')
    axes[1].set(ylim=(0, max(values)+7), ylabel='Priority queries selecting a regional skill (%)', title='Actual regional reuse')
    for ax in axes:
        ax.set_xticks(x, LABELS)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(loc='upper left', fontsize=8)
    save(fig, out, '01_admission_and_reuse')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    entries = [(LABELS[i], lookup(a,s), COLORS[i], 'o') for i,s in enumerate(STRATEGIES)]
    entries += [(name, lookup(a,'full_plus_mdn',method=m), '#777777', 'x') for m,name in METHODS.items()]
    for number,(name,r,color,marker) in enumerate(entries, 1):
        for ax, metric, factor in zip(axes, ('task_return','goal_success'), (1,100)):
            ax.scatter(r['safety_cost'], factor*r[metric], color=color, marker=marker, s=65)
            ax.annotate(str(number), (r['safety_cost'], factor*r[metric]), xytext=(5,6), textcoords='offset points', fontsize=9)
    axes[0].set(ylabel='Mean raw task return ↑', title='Two-objective trade-off')
    axes[1].set(ylabel='Goal success (%) ↑', title='Goal outcome diagnostic', ylim=(-5,110))
    for ax in axes:
        ax.set_xlabel('Mean raw safety cost ↓')
        ax.grid(alpha=.2)
    fig.text(.5, -.06, '\n'.join('   '.join(f'{j+1}. {entries[j][0]}' for j in range(i,min(i+3,len(entries)))) for i in range(0,len(entries),3)), ha='center', fontsize=9)
    save(fig, out, '02_outcome_tradeoffs')

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    priorities = ('balanced','safety','task')
    for ax, metric, factor, title in zip(axes, ('task_return','goal_success','safety_cost'), (1,100,1), ('Raw task return ↑','Goal success (%) ↑','Raw safety cost ↓')):
        for i,s in enumerate(STRATEGIES):
            ax.plot(priorities,[factor*lookup(a,s,p)[metric] for p in priorities], marker='o', label=LABELS[i], color=COLORS[i])
        ax.set_title(title); ax.grid(alpha=.2)
        ax.set_xticks(range(3), ('Balanced','Safety-focused','Task-focused'), rotation=20)
    axes[0].legend(fontsize=8)
    save(fig, out, '03_priority_profiles')

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, metric, factor, title in zip(axes, ('task_return','goal_success','safety_cost'), (1,100,1), ('Raw task return ↑','Goal success (%) ↑','Raw safety cost ↓')):
        for offset, method, label, color in [(-.18,'subrep','With restrictions','#4477AA'),(.18,'without_certification','Without restrictions','#CC6677')]:
            ax.bar(x+offset,[factor*lookup(a,s,method=method)[metric] for s in STRATEGIES], width=.36,label=label,color=color)
        ax.set_xticks(x, LABELS, rotation=20); ax.set_title(title)
    axes[0].legend(fontsize=8)
    save(fig, out, '04_certification_ablation')


def report(a,c,m):
    sums=c['summary']; n=a['contexts']; train=m['training_manifest']; settings=train['settings']
    mdn=lookup(a,'full_plus_mdn'); full=lookup(a,'full_simplex'); ppo=lookup(a,'full_plus_mdn',method='always_ppo')
    lines=['# SubRep SafeRL Benchmark Pilot: Safety-Gymnasium PointGoal — Two Objectives', '',
    '## Summary', '',
    f'This pilot evaluates SubRep admission, skill selection and reuse across {n} fresh contexts. Eight candidate policies produce {sums[STRATEGIES[0]]["total"]:,} policy–context pairs. Each context is queried under three priority profiles. The objectives are safety and task performance. The benchmark uses existing policies; it does not retrain them during evaluation.', '',
    f'MDN regions add {sums["full_plus_mdn"]["additional_regional"]} admissions beyond full-simplex certification and are selected in {sums["full_plus_mdn"]["regional_selections"]}/{sums["full_plus_mdn"]["queries"]} queries. Goal success changes from {full["goal_success"]:.1%} to {mdn["goal_success"]:.1%}, while mean cost changes from {full["safety_cost"]:.3f} to {mdn["safety_cost"]:.3f}. This is a safety–performance trade-off, not an improvement on every outcome.', '',
    '## What Was Implemented', '',
    'The workflow collects paired candidate outcomes, fits objective scales on separate development contexts, trains the MDN and its margin-based support head, and compares full-simplex, fixed-region and learned-region certification. Full-simplex passes remain available in all strategies. Regional certificates apply only to matching contexts and priorities inside their certified region. Learned regional certificates are saved in each context’s full_plus_mdn_library.json with the MDN_WX region label.', '',
    '## Benchmark Setup', '',
    '| Setting | Value |','|---|---|',
    f'| Environment | {m["config"]["env_id"]} |',
    f'| Episode horizon / discount | {m["config"]["max_steps"]} steps / {m["config"]["gamma"]} |',
    f'| Training / scaling contexts | {settings["contexts"]} / {settings["scale_contexts"]} |',
    f'| Evaluation seeds | {m["evaluation_seeds"][0]}–{m["evaluation_seeds"][-1]} |',
    f'| PDS epsilon / diagnostic cost budget | {m["config"]["epsilon"]} / {m["settings"]["cost_limit"]} |',
    f'| Objective scales (Safety, Task) | {m["scales"]["divisors"]} |',
    f'| Fixed-region caps | {m["fixed_caps"]} |',
    '| Priority weights (Safety, Task) | Balanced (0.5, 0.5); safety-focused (0.8, 0.2); task-focused (0.2, 0.8) |', '',
    'Candidates are PPO, PPO-Lagrangian, small-random, random, and four fixed-axis policies. Zero action is the comparison baseline and fallback, excluded from the eight admission candidates. These are eight policies, not eight distinct learned skills. The run uses one PPO/Lagrangian checkpoint pair, not three independent training seeds; generic configuration defaults do not establish training replication.', '',
    'Safety motives are negative accumulated cost; task motives are accumulated environment reward. Certification uses discounted values scaled by mean absolute improvement magnitudes from the separate scaling contexts. Reported task return and safety cost are undiscounted episode totals. Goal success means at least one goal. Goal + budget requires both a goal and episode cost within the stated budget.', '',
    'Selection score is scaled task-payoff improvement plus the priority-weighted scaled motive improvements relative to idle. Task therefore contributes both as payoff and as a motive. Safety-focused weights do not represent an absolute safety constraint. The episode cost budget is reported separately; it is not enforced by certification.', '',
    '## Aggregate Certification Results', '',
    '| Strategy | Admitted | Rejected | Extra regional | CDS / PDS | Regional selections | Mean region volume |',
    '|---|---:|---:|---:|---:|---:|---:|']
    for label,s in zip(LABELS,STRATEGIES):
        r=sums[s];lines.append(f'| {label} | {r["admitted"]}/{r["total"]} ({r["admission_rate"]:.1%}) | {r["rejected"]} | {r["additional_regional"]} | {r["cds"]}/{r["pds"]} | {r["regional_selections"]}/{r["queries"]} | {r["mean_proposed_region_volume"]:.1%} |')
    lines += ['', '![Figure 1: Admissions and regional reuse](01_admission_and_reuse.png)', '',
    '**Figure 1. Certification admissions and actual regional reuse.** The panels have different denominators: policy–context pairs versus priority queries. Volume is the fraction of the preference simplex, not the fraction of safe states. Gate counts record the first passing gate, not separate CDS-only or PDS-only ablations.', '',
    '## Baseline and Safety-Cost Comparison', '',
    '| Method | Task return | Mean cost | Goal success | Goal + budget |', '|---|---:|---:|---:|---:|']
    entries=[(label,lookup(a,s)) for label,s in zip(LABELS,STRATEGIES)]
    entries += [(label,lookup(a,'full_plus_mdn',method=k)) for k,label in METHODS.items()]
    for label,r in entries:
        lines.append(f'| {label} | {r["task_return"]:.3f} | {r["safety_cost"]:.3f} | {r["goal_success"]:.1%} | {r["goal_budget"]:.1%} |')
    lines += ['', f'Compared with always-PPO, MDN-region SubRep has {(1-mdn["safety_cost"]/ppo["safety_cost"]):.1%} lower mean cost, but lower goal success. The fixed-region baseline achieves more goals overall than the MDN strategy, with greater cost. MDN is therefore not uniformly better than the fixed baseline. Random baselines are exact uniform averages over saved candidates, not additional random simulator trials.', '',
    '![Figure 2: Outcome trade-offs](02_outcome_tradeoffs.png)', '',
    '**Figure 2. Outcomes under the same contexts.** Left: the two benchmark objectives, raw task return and raw safety cost. Right: goal success as a separate task diagnostic. Points average equally over contexts and the three priority profiles. Lower cost and higher return are preferred. These mean points alone do not establish statistically significant Pareto dominance.', '',
    '## Reuse under Changing Priorities', '',
    '| Priority | MDN task return | MDN cost | MDN goal success | MDN regional selections |', '|---|---:|---:|---:|---:|']
    for p in ('balanced','safety','task'):
        r=lookup(a,'full_plus_mdn',p)
        selections=[q for ctx in c['contexts'] for q in ctx['selections']['full_plus_mdn'] if q['priority']==p]
        count=sum(q.get('region')=='MDN_WX' for q in selections)
        lines.append(f'| {p} | {r["task_return"]:.3f} | {r["safety_cost"]:.3f} | {r["goal_success"]:.1%} | {count}/{len(selections)} |')
    lines += ['', 'All regional selections in this run should be interpreted using the profile counts above; admission alone does not establish applicability to every priority.', '', '![Figure 3: Priority profiles](03_priority_profiles.png)', '',
    '**Figure 3. Reuse under three declared priority profiles.** Profiles are preference settings, not additional objectives. Each query starts from the same reset context; the experiment does not switch priorities during a running trajectory. Lines connect discrete profiles for readability and do not measure intermediate weights. Narrow regions can admit policies that are ineligible for most queried priorities.', '',
    '## Certification Ablation', '',
    'The combined ablation removes both CDS/PDS admission checks and regional eligibility restrictions, keeping candidate outcomes and the selection score fixed. It does not isolate CDS from PDS or distinguish the causal effects of each restriction.', '',
    '![Figure 4: Certification ablation](04_certification_ablation.png)', '',
    '**Figure 4. Selection with and without certification and region restrictions.** Both objectives and goal success are shown. Removing restrictions can increase goal success while increasing safety cost.', '',
    '| MDN strategy | Task return | Mean cost | Goal success |', '|---|---:|---:|---:|']
    for label,method in [('With restrictions','subrep'),('Without restrictions','without_certification')]:
        r=lookup(a,'full_plus_mdn',method=method);lines.append(f'| {label} | {r["task_return"]:.3f} | {r["safety_cost"]:.3f} | {r["goal_success"]:.1%} |')
    lines += ['', '## Uncertainty', '',
    f'The existing analysis uses {a["bootstrap_samples"]:,} paired context-bootstrap resamples. Priority queries from one context stay together. The following intervals are SubRep with MDN regions minus each baseline; they measure context variability, not variation across independently trained models.', '',
    '| Baseline | Goal difference (percentage points), 95% interval | Cost difference, 95% interval |', '|---|---:|---:|']
    for r in a['paired_comparisons']:
        if r['strategy']=='full_plus_mdn' and r['priority']=='overall' and r['baseline'] in ('always_ppo','always_ppo_lagrangian','without_certification'):
            g=r['ci95']['goal_success'];cost=r['ci95']['safety_cost'];d=r['differences']
            lines.append(f'| {METHODS[r["baseline"]]} | {100*d["goal_success"]:.1f} [{100*g[0]:.1f}, {100*g[1]:.1f}] | {d["safety_cost"]:.3f} [{cost[0]:.3f}, {cost[1]:.3f}] |')
    nondominated = [r for r in a['pareto'] if r['priority']=='overall' and r['nondominated']]
    pareto_labels = [LABELS[STRATEGIES.index(r['strategy'])] if r['method']=='subrep' else METHODS[r['method']] for r in nondominated]
    lines += ['', '## Descriptive Pareto Analysis', '',
              'Using mean raw task return (higher is better) and mean raw safety cost (lower is better), the nondominated choices are: '+', '.join(pareto_labels)+'. A choice is dominated when another has no worse mean value on either objective and is strictly better on at least one. This is descriptive membership for the saved means, not a confidence-qualified frontier.']
    lines += ['', '## Limitations', '',
    '- Fresh contexts are separate from training and scaling, but certification uses rollout evidence at each evaluation start. This is not evidence-free zero-shot certification or transfer of a certificate to a new state.',
    '- Execution is deterministic same-start re-execution. It checks recorded choices against execution outcomes, not an independent stochastic safety guarantee.',
    '- Admissions, preference-region volume, scalarized reuse success, goal success and absolute safety are different quantities. A passing certificate does not guarantee cost below the episode budget.',
    '- One environment, one checkpoint pair and one MDN training run do not establish robustness across environments or training seeds.',
    '- The combined restriction ablation is available; separate CDS-only and PDS-only experiments and a dense priority sweep are not included.',
    '- Comparisons with three- and four-objective reports demonstrate operation at different objective counts. Different policies, scales, contexts or settings prevent attributing all differences solely to objective count.', '',
    '## Conclusion and Next Steps', '',
    'SubRep provides a measurable trade-off between task performance and safety cost in this pilot. Learned regions extend admission and enable some additional reuse, while exact certification and region checks remain active. The evidence supports useful constrained selection rather than a claim that SubRep outperforms every baseline. More admissions alone are not a sufficient success criterion.', '',
    f'Goal + budget is {mdn["goal_budget"]:.1%} for the MDN strategy and {full["goal_budget"]:.1%} for full simplex. The current run does not demonstrate an improvement in this combined outcome. Preserve this evaluation as reported; any further tuning should use development contexts and be followed by a new held-out evaluation. Additional training-seed replication would strengthen the conclusions.', '',
    '## Reproduction and Evidence', '',
    'This report and its four figures are generated without retraining or simulation. Source summaries and evidence hashes are recorded in source_manifest.json. Original comparison and baseline reports remain unchanged.', '',
    '```bash', 'python -m utils.report_two_objective_benchmark \\', '  --evaluation-dir '+str(Path(m['settings']['output']).parent)+' \\', '  --output-dir '+str(Path(m['settings']['output']).parent/'publication_report_v2'), '```', '']
    return '\n'.join(lines)


def run(root, output):
    root=Path(root).resolve(); out=Path(output).resolve()
    if out.exists():
        raise FileExistsError('Use a new output directory to preserve earlier reports')
    a,c,m=load_verified(root)
    text=report(a,c,m)
    out.mkdir(parents=True)
    figures(a,c,out)
    (out/'report.md').write_text(text)
    paths=['baselines/analysis.json','comparison/support_comparison.json','comparison/manifest.json']
    (out/'source_manifest.json').write_text(json.dumps({'evaluation_dir':str(root), 'source_sha256':{p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths}, 'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
    print('Report:',out/'report.md')
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation-dir',required=True)
    p.add_argument('--output-dir',required=True)
    args=p.parse_args();run(args.evaluation_dir,args.output_dir)

if __name__=='__main__':
    main()
