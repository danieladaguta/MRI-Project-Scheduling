"""Tests for execution.run_day, with small hand-calculated examples.
Reads: nothing. Writes: nothing. Run: python -m pytest tests -v (from the project folder).
"""
import os   # paths
import sys  # import path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))   # so the project modules can be imported

import pytest

from execution import Patient, run_day


def test_worked_example():
    """Three type 1 patients: early start, a busy machine and the 08:00 opening time."""
    patients = [Patient(1, 8.0, 0.6), Patient(1, 8.5, 0.2), Patient(1, 9.0, 0.2)]
    records, day = run_day(patients)

    assert records[0]["start"] == pytest.approx(8.0)    # cannot start at 7.75: the machine opens at 8.0
    assert records[0]["end"] == pytest.approx(8.6)
    assert records[0]["waiting"] == pytest.approx(0.0)

    assert records[1]["start"] == pytest.approx(8.6)    # the machine is busy until 8.6
    assert records[1]["end"] == pytest.approx(8.8)
    assert records[1]["waiting"] == pytest.approx(0.1)  # 8.6 - 8.5

    assert records[2]["start"] == pytest.approx(8.8)    # starts before its 9.0 slot
    assert records[2]["end"] == pytest.approx(9.0)
    assert records[2]["waiting"] == pytest.approx(0.0)  # starting early counts as 0 waiting

    assert day["overtime"] == pytest.approx(0.0)
    assert day["idle"] == pytest.approx(0.0)
    assert day["utilisation"] == pytest.approx(1.0 / 9)   # 1.0 h of scanning out of 9 h
    assert day["n_patients"] == 3


def test_overtime():
    """A scan that runs past 17:00 is finished; the time after 17:00 is overtime."""
    records, day = run_day([Patient(1, 16.5, 1.0)])
    assert records[0]["start"] == pytest.approx(16.25)  # arrives 15 minutes early and the machine is free
    assert records[0]["end"] == pytest.approx(17.25)
    assert day["overtime"] == pytest.approx(0.25)


def test_idle_gap():
    """Empty time between two scans counts as idle time."""
    records, day = run_day([Patient(1, 8.0, 0.5), Patient(2, 10.0, 0.5)])
    assert records[1]["start"] == pytest.approx(9.75)  # the second patient starts on arrival
    assert day["idle"] == pytest.approx(9.75 - 8.5)


def test_empty_day():
    """A day without patients gives an empty list and zeros."""
    records, day = run_day([])
    assert records == []
    assert day["overtime"] == 0
    assert day["idle"] == 0
    assert day["utilisation"] == 0
    assert day["n_patients"] == 0


def test_unsorted_input_same_as_sorted():
    """run_day sorts the patients itself, so the input order does not matter."""
    sorted_patients = [Patient(1, 8.0, 0.6), Patient(2, 8.5, 0.7), Patient(1, 10.0, 0.3)]
    unsorted_patients = [sorted_patients[2], sorted_patients[0], sorted_patients[1]]
    assert run_day(unsorted_patients) == run_day(sorted_patients)


def test_zero_duration_is_refused():
    """A scan of 0 hours is not a real scan: run_day stops with an error."""
    with pytest.raises(AssertionError):
        run_day([Patient(1, 8.0, 0.0)])
