import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from stage2_validation import (validate_window, compute_window_width,
                               match_heel_strike_marks)

HS    = np.array([0, 100, 200, 300, 400])
TOTAL = 500
WIDTH = 100


def test_exact_strike_correct():
    valid, msg = validate_window(0, WIDTH, HS, TOTAL)
    assert valid is True
    assert msg == ''


def test_within_tolerance_correct():
    valid, msg = validate_window(4, WIDTH, HS, TOTAL)
    assert valid is True


def test_too_far_from_strike_incorrect():
    valid, msg = validate_window(50, WIDTH, HS, TOTAL)
    assert valid is False
    assert len(msg) > 0


def test_end_must_align_with_next_strike():
    valid, msg = validate_window(100, 50, HS, TOTAL)
    assert valid is False


def test_hint_close_gives_encouragement():
    valid, msg = validate_window(128, WIDTH, HS, TOTAL)
    assert valid is False
    assert 'close' in msg.lower() or 'heel strike' in msg.lower()


def test_hint_far_gives_directional_hint():
    valid, msg = validate_window(50, WIDTH, HS, TOTAL)
    assert valid is False
    assert len(msg) > 10


def test_compute_window_width_median():
    width = compute_window_width(HS)
    assert width == 100


def test_compute_window_width_uneven():
    hs    = np.array([0, 95, 205, 300])
    width = compute_window_width(hs)
    assert width == 95


def test_heel_strike_marks_match_within_buffer():
    correct, incorrect = match_heel_strike_marks(
        [1.04, 2.12, 3.08], np.array([1.0, 2.0, 3.0]), tolerance_seconds=0.12)
    assert correct == [1.0, 2.0, 3.0]
    assert incorrect == []


def test_heel_strike_marks_return_partial_credit():
    correct, incorrect = match_heel_strike_marks(
        [0.95, 1.5, 3.04], np.array([1.0, 2.0, 3.0]), tolerance_seconds=0.1)
    assert correct == [1.0, 3.0]
    assert incorrect == [1.5]


def test_one_strike_cannot_match_twice():
    correct, incorrect = match_heel_strike_marks(
        [1.0, 1.03], np.array([1.0, 2.0]), tolerance_seconds=0.1)
    assert correct == [1.0]
    assert incorrect == [1.03]
