"""Guard against publishing a stale or mismatched saved-evidence report."""
import hashlib
import json
import pytest
from utils.report_two_objective_benchmark import load_verified, lookup


def test_rejects_changed_evidence_and_context_mismatch(tmp_path):
    (tmp_path/'comparison').mkdir()
    (tmp_path/'baselines').mkdir()
    source=tmp_path/'comparison/evidence.json'
    source.write_text('{}')
    a={'contexts':2,'source_sha256':{'evidence.json':hashlib.sha256(source.read_bytes()).hexdigest()}}
    c={'contexts':[{'context_seed':1},{'context_seed':2}]}
    m={'evaluation_seeds':[1,2]}
    for path,data in [('baselines/analysis.json',a),('comparison/support_comparison.json',c),('comparison/manifest.json',m)]:
        (tmp_path/path).write_text(json.dumps(data))
    assert load_verified(tmp_path)[0]['contexts']==2
    source.write_text('{"changed":true}')
    with pytest.raises(ValueError,match='no longer matches'):
        load_verified(tmp_path)
    source.write_text('{}')
    m['evaluation_seeds']=[1,3]
    (tmp_path/'comparison/manifest.json').write_text(json.dumps(m))
    with pytest.raises(ValueError,match='context mismatch'):
        load_verified(tmp_path)


def test_summary_lookup_never_silently_selects_duplicate():
    row={'strategy':'full_plus_mdn','priority':'overall','method':'subrep','goal_success':.5}
    assert lookup({'summary':[row]},'full_plus_mdn')['goal_success']==.5
    for rows in ([],[row,row]):
        with pytest.raises(ValueError,match='Missing or duplicate'):
            lookup({'summary':rows},'full_plus_mdn')
