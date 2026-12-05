import pytest

from jev_bah.evaluation.paired_analysis import holm, paired_bootstrap
from jev_bah.evaluation.statistical_tests import exact_paired_test


def test_paired_bootstrap_is_deterministic():
    a, b = [1, 1, 0, 1], [0, 1, 0, 0]
    assert paired_bootstrap(a, b, samples=100, seed=7) == paired_bootstrap(a, b, samples=100, seed=7)


def test_family_bootstrap_reports_unit():
    result = paired_bootstrap([1, 0, 1], [0, 0, 0], samples=50, families=["a", "a", "b"])
    assert result["resampling_unit"] == "family_cluster"


def test_holm_is_monotone_in_sorted_order():
    adjusted = holm([0.03, 0.001, 0.02])
    assert adjusted[1] <= adjusted[2] <= adjusted[0]


def test_exact_paired_test_counts_directions():
    result = exact_paired_test([1, 0, 1], [0, 1, 1])
    assert result["gains"] == result["losses"] == 1 and result["p_two_sided"] == pytest.approx(1)

