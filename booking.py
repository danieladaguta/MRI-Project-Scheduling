"""Booking of MRI patients into slots on the two machines.

A patient who calls on working day d gets the earliest slot from day d + 1 on.
Slots on a machine-day are placed back to back from 08:00 and must end by 17:00.
  "old" policy: a patient can only use their own machine (type 1 -> 1, type 2 -> 2).
  "new" policy: either machine; the earliest slot wins (first by day, then by
                start time), and an exact tie goes to the own machine.
Times are decimal hours (8.5 = 08:30).
Reads: nothing. Writes: nothing. Run: not run directly; used by simulate.py.
"""
from config import CLOSE_HOUR, HOURS_PER_DAY, MACHINES, OPEN_HOUR
from execution import Patient

POLICIES = ["old", "new"]
# Float sums such as 8.0 + 18 * 0.5 can land a hair above 17.0; this margin keeps a
# slot that ends exactly at 17:00. It is far below one second, so it changes nothing else.
END_TOLERANCE_HOURS = 1e-9


class BookingSystem:
    """Books calls into slots and keeps the schedule of both machines."""

    def __init__(self, policy, slot_hours):
        """policy: "old" or "new"; slot_hours: {patient type: slot length in hours}."""
        if policy not in POLICIES:
            raise ValueError(f"unknown policy: {policy!r}")
        for ptype in slot_hours:
            length = slot_hours[ptype]
            # a slot of 0 h or longer than a working day could never be placed (endless search)
            if length <= 0 or length > HOURS_PER_DAY:
                raise ValueError(f"invalid slot length for type {ptype}: {length} h")

        self.policy = policy
        self.slot_hours = slot_hours
        self.next_free = {}   # (machine, day) -> next free time; a missing key means 08:00
        self.schedule = {}    # (machine, day) -> list of Patient objects booked there
        self.bookings = []    # one dict per booked patient

    def earliest_slot(self, machine, ptype, call_day):
        """(day, start hour) of the earliest slot on this machine, from call_day + 1 on. Books nothing."""
        length = self.slot_hours[ptype]
        day = call_day + 1                     # never on the day of the call
        while True:                            # ends: every slot fits in an empty day (checked in __init__)
            start = self.next_free.get((machine, day), OPEN_HOUR)
            if start + length <= CLOSE_HOUR + END_TOLERANCE_HOURS:
                return day, start
            day = day + 1                      # day full: try the next working day

    def book(self, ptype, duration, call_day, call_time):
        """Book one patient in the earliest allowed slot; return the booking record.

        duration: actual scan duration in hours (stored, not used for booking);
        call_day: working day of the call; call_time: clock time of the call (hours).
        """
        own_machine = ptype                    # type 1 -> machine 1, type 2 -> machine 2
        allowed = [own_machine]
        if self.policy == "new":
            for machine in MACHINES:           # add the other machine after the own one,
                if machine != own_machine:     # so an exact tie keeps the own machine
                    allowed.append(machine)

        best_machine = None
        best_day = None
        best_start = None
        for machine in allowed:
            day, start = self.earliest_slot(machine, ptype, call_day)
            better = False
            if best_machine is None:
                better = True
            elif day < best_day:               # an earlier day always wins
                better = True
            elif day == best_day and start < best_start:  # same day: earlier start wins
                better = True
            if better:
                best_machine = machine
                best_day = day
                best_start = start

        key = (best_machine, best_day)
        self.next_free[key] = best_start + self.slot_hours[ptype]
        if key not in self.schedule:
            self.schedule[key] = []
        self.schedule[key].append(Patient(ptype, best_start, duration))

        booking = {
            "ptype": ptype,
            "call_day": call_day,
            "call_time": call_time,
            "machine": best_machine,
            "day": best_day,
            "slot_start": best_start,
            "duration": duration,
            "access_days": best_day - call_day,  # working days from call to scan (always >= 1)
        }
        self.bookings.append(booking)
        return booking
