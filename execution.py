"""Execution of one working day on one MRI machine.

Given the patients booked on one machine for one day, with their actual scan
durations already known, work out when each scan starts and ends, how long
each patient waits, and the day totals (overtime, idle time, utilisation).
Times are decimal hours (8.5 = 08:30). No random numbers are drawn here.
Reads: nothing. Writes: nothing. Run: not run directly; used by simulate.py.
"""
from dataclasses import dataclass  # a simple record type for one booked patient

from config import CLOSE_HOUR, EARLY_ARRIVAL_HOURS, HOURS_PER_DAY, OPEN_HOUR


@dataclass
class Patient:
    """One booked patient."""
    ptype: int              # patient type, 1 or 2
    slot_start: float       # booked slot start, in hours (8.5 = 08:30)
    duration: float         # actual scan duration, in hours (sampled elsewhere)


def slot_start_of(patient):
    """Sort key: the patient's booked slot start."""
    return patient.slot_start


def run_day(patients):
    """Simulate one machine for one day.

    Input: list of Patient objects booked on this machine-day (any order).
    Output: (records, day)
      records: one dict per patient with ptype, slot_start, start, end, waiting (hours)
      day: dict with overtime (hours), idle (hours), utilisation (fraction of 9 h), n_patients
    """
    ordered = sorted(patients, key=slot_start_of)   # patients are scanned in slot order

    records = []
    previous_end = OPEN_HOUR    # before the first scan the machine is free from 08:00
    idle_hours = 0.0            # empty machine time between 08:00 and the end of the last scan
    scan_hours = 0.0            # total scanning time, for utilisation

    for patient in ordered:
        assert patient.duration > 0, f"scan duration must be positive, got {patient.duration}"
        arrival = patient.slot_start - EARLY_ARRIVAL_HOURS
        # a scan starts when the patient is there, the previous scan is done and the machine is open.
        # Case: "the facilities finish as soon as all patients of that day had their scans; using the
        # facility after 17:00 is overtime" -> every booked patient is scanned, even if that ends late.
        start = max(arrival, previous_end, OPEN_HOUR)
        end = start + patient.duration
        waiting_hours = max(0.0, start - patient.slot_start)  # measured from the slot start; early = 0

        idle_hours = idle_hours + (start - previous_end)
        scan_hours = scan_hours + patient.duration
        previous_end = end

        records.append({
            "ptype": patient.ptype,
            "slot_start": patient.slot_start,
            "start": start,
            "end": end,
            "waiting": waiting_hours,
        })

    if len(ordered) > 0:
        overtime_hours = max(0.0, previous_end - CLOSE_HOUR)  # previous_end = end of the last scan
    else:
        overtime_hours = 0.0

    day = {
        "overtime": overtime_hours,
        "idle": idle_hours,
        "utilisation": scan_hours / HOURS_PER_DAY,  # can exceed 1 on very busy days
        "n_patients": len(ordered),
    }
    return records, day
