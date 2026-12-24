"""The mutation harness itself: its oracle, and what it says about the matcher."""

import pytest

from trialguard.eval.verifier_mutations import MUTATIONS, genuine_elsewhere, load_notes, run


@pytest.fixture(scope="module")
def result():
    return run()


def test_every_mutation_class_is_exercised_and_caught(result):
    for name, row in result["mutations"].items():
        assert row["n"] > 0, name
        assert row["accepted"] == 0, name


def test_no_genuine_span_is_rejected(result):
    assert result["span_false_rejection_rate"] == 0


def test_the_previous_matcher_fails_this_test(monkeypatch):
    """Without this the harness could be passing because it cannot fail."""
    monkeypatch.setenv("TG_GROUND_TOKENS", "0")
    old = run(dict(list(load_notes().items())[:60]))
    assert old["mutation_catch_rate"] < 1


def test_oracle_knows_a_genuine_span_from_a_cut_one():
    note = "Dose 2.5 mg, later 5 mg daily; platelets 150,000."
    assert genuine_elsewhere("5 mg daily", note)
    assert not genuine_elsewhere("5 mg, later", note)
    assert not genuine_elsewhere("platelets 150", note)


def test_mutations_change_the_text():
    quote = "creatinine 1.8 mg, HER2+, left arm, with no fever at 38.5"
    for name, mutate in MUTATIONS.items():
        edits = list(mutate(quote))
        assert edits, name
        assert quote not in edits, name
