"""Tests for calibration, shift-detection, statistics and cross-domain scoring."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import softmax

from src.cv_summary import holm, mcnemar
from src.eval_cross import restricted_argmax, score
from src.reliability import brier, ece, fit_temperature, fpr_at_95tpr, nll


def test_ece_is_zero_for_confident_correct_predictions() -> None:
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert ece(probs, np.array([0, 1])) == pytest.approx(0.0)


def test_ece_measures_the_confidence_accuracy_gap() -> None:
    probs = np.tile([0.9, 0.1], (10, 1))
    y = np.array([0] * 5 + [1] * 5)
    assert ece(probs, y) == pytest.approx(0.4)


def test_brier_and_nll_for_perfect_predictions() -> None:
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert brier(probs, np.array([0, 1])) == pytest.approx(0.0)
    logits = np.array([[20.0, -20.0], [-20.0, 20.0]])
    assert nll(logits, np.array([0, 1])) == pytest.approx(0.0, abs=1e-6)


def test_fit_temperature_recovers_known_scale() -> None:
    rng = np.random.default_rng(0)
    true_logits = rng.normal(0, 2, (20000, 4))
    y = np.array([rng.choice(4, p=p) for p in softmax(true_logits, axis=1)])
    assert fit_temperature(true_logits * 2.5, y) == pytest.approx(2.5, rel=0.05)


def test_fpr_at_95tpr_is_zero_for_separated_scores() -> None:
    assert fpr_at_95tpr(np.linspace(1, 2, 100), np.linspace(-2, -1, 100)) == pytest.approx(0.0)


def test_holm_adjustment_matches_hand_calculation() -> None:
    adjusted = holm(np.array([0.01, 0.04, 0.03]))
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])


def test_holm_never_exceeds_one() -> None:
    assert holm(np.array([0.9, 0.8])).max() <= 1.0


def test_mcnemar_counts_discordant_pairs() -> None:
    a = np.array([True, True, True, False, True])
    b = np.array([True, False, False, True, True])
    only_a, only_b, p = mcnemar(a, b)
    assert (only_a, only_b) == (2, 1)
    assert p == pytest.approx(1.0)


def test_mcnemar_without_disagreement_returns_one() -> None:
    same = np.array([True, False])
    assert mcnemar(same, same) == (0, 0, 1.0)


def test_restricted_argmax_ignores_excluded_classes() -> None:
    logits = np.array([[9.0, 1.0, 2.0], [0.0, 5.0, 1.0]])
    assert restricted_argmax(logits, np.array([1, 2])).tolist() == [2, 1]


def test_score_counts_absent_prediction_as_error() -> None:
    result = score(np.array([0, 1]), np.array([0, 5]), np.array([0, 1]))
    assert result["acc"] == pytest.approx(0.5)
    assert result["macro_f1"] == pytest.approx(0.5, abs=1e-6)
