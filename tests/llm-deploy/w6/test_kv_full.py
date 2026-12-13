"""Exercise full-model report recovery without loading model weights."""
import json
import sys

import pytest

from probes.w6_kv_cache import full


def stage_report(stage):
    steps = []
    for case, index in full.STAGE_STEPS[stage]:
        row = dict(step=index)
        if stage != 'qemu':
            row['case'] = case
        if stage in ('torch', 'qemu'):
            row['mode'] = 'decode' if index else 'prefill'
        comparison = dict(max_abs=0.0, passed=True)
        if stage == 'baseline':
            row.update(comparison)
        else:
            row['comparison'] = comparison
        steps.append(row)
    return dict(stage=stage, status='PASS', passed=True, steps=steps)


@pytest.mark.parametrize('status', ['RUNNING', 'FAIL', 'PASS'])
def test_decode_rejects_incomplete_torch_before_opening_onnx(tmp_path, monkeypatch, status):
    torch = stage_report('torch')
    torch.update(status=status, passed=status == 'PASS', steps=torch['steps'][:1])
    full.save_json(tmp_path / 'torch.json', torch)
    monkeypatch.setattr(sys, 'argv', ['full.py', '--output-dir', str(tmp_path), '--stage', 'ort-decode'])
    monkeypatch.setattr(full, 'ort_session', lambda *a: pytest.fail('opened ONNX before checking inputs'))
    with pytest.raises(ValueError, match='complete torch'):
        full.main()
    summary = json.loads((tmp_path / 'report.json').read_text())
    assert summary['status'] == summary['stages']['ort-decode']['status'] == 'FAIL'


def test_stage_requires_upstream_results(tmp_path):
    full.save_json(tmp_path / 'torch.json', stage_report('torch'))
    with pytest.raises(ValueError, match='ort-prefill'):
        full.reference_steps(tmp_path, 'ort-decode')
    full.save_json(tmp_path / 'ort-prefill.json', stage_report('ort-prefill'))
    assert len(full.reference_steps(tmp_path, 'ort-decode')) == 10
    for stage in ('host', 'qemu'):
        with pytest.raises(ValueError, match='ort-decode'):
            full.reference_steps(tmp_path, stage)


def test_incomplete_stage_cannot_pass_or_block_a_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['full.py', '--output-dir', str(tmp_path), '--stage', 'ort-decode'])
    for stage in full.STAGE_STEPS:
        full.save_json(tmp_path / f'{stage}.json', stage_report(stage))
    full.save_json(tmp_path / 'ort-decode.json', dict(status='PASS', passed=True, steps=[]))
    full.publish_summary(tmp_path)
    summary = json.loads((tmp_path / 'report.json').read_text())
    assert summary['status'] == summary['stages']['ort-decode']['status'] == 'INCOMPLETE'
    assert not summary['passed'] and not summary['stages']['ort-decode']['passed']

    rows = stage_report('ort-decode')['steps']
    monkeypatch.setattr(full, 'ort_stage', lambda args, report, mode: report.update(steps=rows))
    # Same number of rows, but a duplicated step hides a missing case.
    last = rows[-1]
    rows[-1] = rows[0]
    with pytest.raises(ValueError, match='6 expected checks'):
        full.main()
    assert json.loads((tmp_path / 'ort-decode.json').read_text())['status'] == 'FAIL'
    rows[-1] = last
    full.main()
    summary = json.loads((tmp_path / 'report.json').read_text())
    assert summary['passed'] and summary['status'] == 'PASS'
    assert {k: v['checked_steps'] for k, v in summary['stages'].items()} == {
        'torch': 10, 'ort-prefill': 4, 'ort-decode': 6, 'baseline': 10, 'build': 0, 'qemu': 4, 'host': 6,
    }
    with pytest.raises(FileExistsError):
        full.main()
