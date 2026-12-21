"""Reviewer identities come from one configuration shared by every receipt check."""
from pathlib import Path

import pytest

from ml.agrivision_ml import review
from ml.agrivision_ml.teacher_features import require_approval as teacher_approval
from scripts.classification_ladder import require_approval as ladder_approval


ENV = review.REVIEWER_IDS_ENV
LEGACY = 'independent_gpt_6_1_sol'
NEW = ('independent_gpt_6_3astra', 'independent_gemini_neon')
UNCONFIGURED = ('gemini-neon', 'gpt-6.3astra', 'gpt_6_1_sol', 'someone-else')


def configure(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)


def test_default_configuration_accepts_only_the_original_reviewer(monkeypatch):
    configure(monkeypatch, None)
    assert review.accepted_reviewer_ids() == (LEGACY,)
    assert review.has_accepted_reviewer({'reviewer': LEGACY})
    assert all(not review.has_accepted_reviewer({'reviewer': other}) for other in (*NEW, *UNCONFIGURED))


def test_legacy_reviewer_remains_accepted_under_the_default_configuration(monkeypatch):
    configure(monkeypatch, None)
    assert review.accepted_reviewer_ids() == ('independent_gpt_6_1_sol',)
    assert review.has_accepted_reviewer({'reviewer': 'independent_gpt_6_1_sol'})


@pytest.mark.parametrize('configured', ['independent_gpt_6_3astra', ' independent_gemini_neon,independent_gpt_6_3astra ,'])
def test_configured_reviewer_is_accepted_only_after_explicit_configuration(monkeypatch, configured):
    configure(monkeypatch, None)
    assert not review.has_accepted_reviewer({'reviewer': 'independent_gpt_6_3astra'})
    configure(monkeypatch, configured)
    ids = review.accepted_reviewer_ids()
    assert 'independent_gpt_6_3astra' in ids
    assert review.has_accepted_reviewer({'reviewer': 'independent_gpt_6_3astra'})
    assert not review.has_accepted_reviewer({'reviewer': LEGACY})
    assert not review.has_accepted_reviewer({'reviewer': 'gemini-neon'})


@pytest.mark.parametrize('padded', [' independent_gpt_6_1_sol ', 'independent_gpt_6_1_sol\t', 'Independent_gpt_6_1_sol'])
def test_reviewer_identifier_is_matched_exactly_without_trimming_the_record(monkeypatch, padded):
    configure(monkeypatch, None)
    assert not review.has_accepted_reviewer({'reviewer': padded})


def test_configured_list_drops_blanks_and_duplicates_and_keeps_order():
    assert review.parse_reviewer_ids('a, b, a') == ('a', 'b')
    assert review.parse_reviewer_ids(' , ') == ()


@pytest.mark.parametrize('value', [None, '', '  ', ',,', 'independent_gpt_6_3astra', 'independent_gpt_6_1_sol,independent_gemini_neon'])
def test_unconfigured_reviewer_is_rejected(monkeypatch, value):
    configure(monkeypatch, value)
    for reviewer in UNCONFIGURED:
        assert not review.has_accepted_reviewer({'reviewer': reviewer})
    # A blank setting falls back to the default; otherwise the legacy reviewer is accepted only when listed.
    assert review.has_accepted_reviewer({'reviewer': LEGACY}) is (
        not (value or '').replace(',', '').strip()
        or any(item.strip() == LEGACY for item in value.split(',')))


@pytest.mark.parametrize('value', ['', '  ', ',,'])
def test_blank_configuration_keeps_the_default_reviewer(monkeypatch, value):
    configure(monkeypatch, value)
    assert review.accepted_reviewer_ids() == (LEGACY,)


@pytest.mark.parametrize('invalid', [
    None, LEGACY, [], {}, {'id': LEGACY}, {'reviewer': None}, {'reviewer': ''},
    {'reviewer': [LEGACY]}, {'reviewer': (LEGACY,)}, {'reviewer': {'id': LEGACY}},
    {'reviewer': True}, {'reviewer': 1}, {'reviewer': 0},
])
def test_records_without_a_single_accepted_reviewer_are_rejected(monkeypatch, invalid):
    configure(monkeypatch, None)
    assert not review.has_accepted_reviewer(invalid)


@pytest.mark.parametrize('check', [ladder_approval, teacher_approval], ids=['classification_ladder', 'teacher_features'])
@pytest.mark.parametrize('reviewer, configured', [
    (LEGACY, None), ('independent_gpt_6_3astra', 'independent_gpt_6_3astra'),
])
def test_receipt_checks_follow_the_configured_reviewers(monkeypatch, check, reviewer, configured):
    identity = {'phase': 'prepare', 'code': 'exact'}
    receipt = {'decision': 'approved', 'conditions_satisfied': True, 'identity': identity, 'reviewer': reviewer}
    configure(monkeypatch, None)
    if configured is None:
        check(receipt, identity)
    else:
        with pytest.raises(PermissionError):
            check(receipt, identity)
    configure(monkeypatch, configured)
    check(receipt, identity)
    for other in (*UNCONFIGURED, *(() if configured is None else (LEGACY,))):
        with pytest.raises(PermissionError):
            check({**receipt, 'reviewer': other}, identity)


def test_only_the_shared_module_names_a_reviewer_identifier():
    root = Path(__file__).resolve().parents[2]
    naming = []
    for folder in ('ml/agrivision_ml', 'scripts', 'services/api/app'):
        for path in (root / folder).rglob('*.py'):
            if 'crop_expansion_round2' in path.parts:
                continue
            if LEGACY in path.read_text(encoding='utf-8'):
                naming.append(path.relative_to(root).as_posix())
    assert naming == ['ml/agrivision_ml/review.py']
