"""Tests for booking.BookingSystem.
Reads: nothing. Writes: nothing. Run: python -m pytest tests -v (from the project folder).
"""
import os   # paths
import sys  # import path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))   # so the project modules can be imported

import pytest

from booking import BookingSystem
from execution import Patient, run_day

SLOTS = {1: 0.5, 2: 0.75}   # slot lengths in hours used in most tests


def test_first_booking_is_next_day_at_8():
    """The first booking is on the next working day at 08:00, with the call details stored."""
    bs = BookingSystem("old", SLOTS)
    b = bs.book(1, 0.4, call_day=3, call_time=10.0)
    assert b["day"] == 4                    # never on the day of the call
    assert b["slot_start"] == pytest.approx(8.0)
    assert b["machine"] == 1
    assert b["access_days"] == 1            # 4 - 3
    assert b["call_time"] == 10.0
    assert b["duration"] == 0.4


def test_pointer_moves_by_slot_length():
    """The next booking on a machine-day starts right after the previous slot."""
    bs = BookingSystem("old", SLOTS)
    b1 = bs.book(2, 0.6, 0, 9.0)
    b2 = bs.book(2, 0.7, 0, 9.5)
    assert b1["slot_start"] == pytest.approx(8.0)
    assert b2["slot_start"] == pytest.approx(8.75)      # 8.0 + one 0.75 h slot
    assert bs.next_free[(2, 1)] == pytest.approx(9.5)   # after two slots
    assert bs.schedule[(2, 1)] == [Patient(2, 8.0, 0.6), Patient(2, 8.75, 0.7)]
    assert len(bs.bookings) == 2


def test_full_day_rolls_over_to_next_day():
    """When a day is full, the next booking goes to the next working day."""
    bs = BookingSystem("old", SLOTS)
    for _ in range(18):                     # 18 slots of 0.5 h fill 08:00-17:00 exactly
        b = bs.book(1, 0.5, 0, 9.0)
    assert b["day"] == 1
    assert b["slot_start"] == pytest.approx(16.5)   # ends exactly at 17:00, so it still fits
    b = bs.book(1, 0.5, 0, 9.0)             # the 19th no longer fits on day 1
    assert b["day"] == 2
    assert b["slot_start"] == pytest.approx(8.0)
    assert b["access_days"] == 2


def test_slot_must_end_by_17():
    """A slot that would end after 17:00 does not fit that day."""
    bs = BookingSystem("old", SLOTS)
    for _ in range(11):                     # 11 slots of 0.75 h: next free time 16.25
        bs.book(2, 0.5, 0, 9.0)
    assert bs.book(2, 0.5, 0, 9.0)["day"] == 1      # 16.25-17.00 still fits
    bs2 = BookingSystem("old", {1: 0.5, 2: 0.8})
    for _ in range(11):                     # 11 slots of 0.8 h: next free time 16.8
        bs2.book(2, 0.5, 0, 9.0)
    assert bs2.book(2, 0.5, 0, 9.0)["day"] == 2     # 16.8 + 0.8 > 17, so the next day


def test_earliest_slot_does_not_book():
    """earliest_slot only looks; it does not change the schedules."""
    bs = BookingSystem("old", SLOTS)
    assert bs.earliest_slot(1, 1, 5) == (6, 8.0)
    assert bs.next_free == {}
    assert bs.bookings == []


def test_old_policy_only_own_machine():
    """Under the old policy a patient waits for their own machine, even if the other one is empty."""
    bs = BookingSystem("old", SLOTS)
    for _ in range(18):                     # fill machine 1 on day 1
        bs.book(1, 0.5, 0, 9.0)
    b = bs.book(1, 0.5, 0, 9.0)
    assert b["machine"] == 1
    assert b["day"] == 2


def test_new_policy_uses_other_machine_when_earlier_day():
    """Under the new policy an earlier day wins, even with a later start time."""
    bs = BookingSystem("new", SLOTS)
    bs.next_free[(1, 1)] = 17.0             # machine 1 is full on day 1
    bs.next_free[(2, 1)] = 16.0             # machine 2 has one late slot left on day 1
    b = bs.book(1, 0.5, 0, 9.0)
    assert b["machine"] == 2                # day 1 at 16:00 beats day 2 at 08:00
    assert b["day"] == 1
    assert b["slot_start"] == pytest.approx(16.0)


def test_new_policy_earlier_start_time_wins():
    """Under the new policy, on the same day the earlier start time wins."""
    bs = BookingSystem("new", SLOTS)
    bs.book(1, 0.5, 0, 9.0)                 # machine 1 is now free from 8.5, machine 2 from 8.0
    b = bs.book(1, 0.5, 0, 9.0)
    assert b["machine"] == 2
    assert b["slot_start"] == pytest.approx(8.0)


def test_new_policy_tie_goes_to_own_machine():
    """Under the new policy an exact tie goes to the patient's own machine."""
    bs = BookingSystem("new", SLOTS)
    b = bs.book(2, 0.5, 0, 9.0)             # both machines free at 8.0: a tie
    assert b["machine"] == 2
    b = bs.book(1, 0.5, 0, 9.0)             # machine 1 free at 8.0, machine 2 only at 8.75
    assert b["machine"] == 1


def test_access_days_from_call_day():
    """access_days counts working days from the call day to the scan day."""
    bs = BookingSystem("old", SLOTS)
    b = bs.book(1, 0.5, call_day=7, call_time=16.9)
    assert b["day"] == 8
    assert b["access_days"] == 1


@pytest.mark.parametrize("policy", ["mixed", "", "OLD"])   # run once per wrong policy name
def test_unknown_policy_raises(policy):
    """Only "old" and "new" are accepted."""
    with pytest.raises(ValueError):
        BookingSystem(policy, SLOTS)


@pytest.mark.parametrize("length", [0, -0.5, 9.01])   # run once per wrong slot length
def test_invalid_slot_length_raises(length):
    """A slot of 0 h or less, or longer than the 9-hour day, is refused (it could never be placed)."""
    with pytest.raises(ValueError):
        BookingSystem("old", {1: 0.5, 2: length})


def test_slot_of_exactly_9_hours_is_allowed():
    """A 9-hour slot fills a whole day, so one per day."""
    bs = BookingSystem("old", {1: 9.0, 2: 0.75})
    assert bs.book(1, 8.0, 0, 9.0)["day"] == 1
    assert bs.book(1, 8.0, 0, 9.0)["day"] == 2


def test_shorter_slot_uses_end_of_day_leftover():
    """A short slot can use the leftover at the end of a day; a longer one goes to the next day."""
    bs = BookingSystem("new", SLOTS)
    bs.next_free[(1, 1)] = 16.5             # both machines have 0.5 h left on day 1
    bs.next_free[(2, 1)] = 16.5
    b1 = bs.book(1, 0.4, 0, 9.0)            # needs a 0.5 h slot
    assert b1["day"] == 1                   # 16.5 + 0.5 = 17.0 still fits
    assert b1["slot_start"] == pytest.approx(16.5)
    assert b1["machine"] == 1               # a tie at 16.5, so the own machine
    b2 = bs.book(2, 0.6, 0, 9.0)            # needs a 0.75 h slot
    assert b2["day"] == 2                   # machine 1 is full and 16.5 + 0.75 > 17 on machine 2
    assert b2["slot_start"] == pytest.approx(8.0)
    assert b2["machine"] == 2               # a tie at 08:00 on day 2, so the own machine


def test_booking_output_works_with_run_day():
    """A booked schedule can be passed straight to run_day (the worked example of test_execution)."""
    bs = BookingSystem("old", SLOTS)
    for duration in [0.6, 0.2, 0.2]:        # booked in slots 8.0, 8.5 and 9.0 on day 1
        bs.book(1, duration, 0, 9.0)
    records, day = run_day(bs.schedule[(1, 1)])

    starts = []
    waits = []
    for r in records:
        starts.append(r["start"])
        waits.append(r["waiting"])
    assert starts == pytest.approx([8.0, 8.6, 8.8])
    assert waits == pytest.approx([0.0, 0.1, 0.0])
    assert day["overtime"] == pytest.approx(0.0)
    assert day["idle"] == pytest.approx(0.0)
    assert day["utilisation"] == pytest.approx(1.0 / 9)   # 1.0 h of scanning out of 9 h
    assert day["n_patients"] == 3
