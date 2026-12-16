"""One replication of the MRI scheduling simulation.

Steps: generate all calls over the horizon -> book them one by one under the
chosen policy -> execute every machine-day -> return two pandas DataFrames
(one row per patient, one row per machine-day).

Clock: t counts working hours; t = 0 is 08:00 on day 0 and every working day
has 9 hours, so call_day = t // 9 and call_time = 8 + (t mod 9).
Calls are generated on days 0..H-1 and machine-days 1..H are executed: day 0
is always empty (nobody is booked on the day they call) and days 1..H are
complete (every call that could book them has been generated).
Reads: nothing itself (the Part I values are passed in). Writes: nothing.
Run: not run directly; used by the study scripts.
"""
import numpy as np   # random generators (SeedSequence, default_rng)
import pandas as pd  # building and merging the output tables

import inputs
from booking import BookingSystem
from config import HOURS_PER_DAY, MACHINES, OPEN_HOUR, PATIENT_TYPES
from execution import run_day

# One random stream per job, always in this order (design decision). Separate streams mean
# that changing one input (e.g. lam1 in study 4) does not shift the random numbers of the others.
STREAM_NAMES = ["arr1", "arr2", "dur1", "dur2"]   # type 1 gaps, type 2 gaps, type 1 durations, type 2 durations


def make_streams(seed):
    """Four independent random generators from one seed: {stream name: generator}."""
    children = np.random.SeedSequence(seed).spawn(len(STREAM_NAMES))
    streams = {}
    for i in range(len(STREAM_NAMES)):
        streams[STREAM_NAMES[i]] = np.random.default_rng(children[i])
    return streams


def generate_calls(params, samples, horizon_days, seed):
    """All calls on days 0..H-1, sorted by time.

    Inputs: params (Part I values, hours), samples (type 2 observations, hours),
    horizon_days (H), seed. The calls depend only on these, never on the policy,
    which gives common random numbers between policies.
    Output: DataFrame with patient_id, t (working hours), call_day, call_time (hours),
    ptype, duration (hours).
    """
    streams = make_streams(seed)
    samplers = {}
    for name in STREAM_NAMES:              # each sampler is used for one job only
        samplers[name] = inputs.Sampler(params, samples, streams[name])

    end_of_horizon = horizon_days * HOURS_PER_DAY   # in working hours
    rows = []
    for ptype in PATIENT_TYPES:
        gap_sampler = samplers[f"arr{ptype}"]
        duration_sampler = samplers[f"dur{ptype}"]
        t = 0.0                            # the system starts empty at 08:00 on day 0
        while True:
            t = t + gap_sampler.interarrival(ptype)
            if t >= end_of_horizon:
                break
            rows.append({
                "t": t,
                "call_day": int(t // HOURS_PER_DAY),
                "call_time": OPEN_HOUR + (t % HOURS_PER_DAY),
                "ptype": ptype,
                "duration": duration_sampler.duration(ptype),   # drawn at the moment of the call
            })

    calls = pd.DataFrame(rows, columns=["t", "call_day", "call_time", "ptype", "duration"])
    # time order; on an equal call time type 1 comes first (design decision)
    calls = calls.sort_values(["t", "ptype"], kind="stable")
    calls = calls.reset_index(drop=True)
    calls.insert(0, "patient_id", range(len(calls)))
    return calls


def simulate(policy, params, samples, slot_hours, horizon_days, seed):
    """Run one replication.

    Inputs: policy ("old"/"new"), params and samples (Part I), slot_hours
    ({type: slot length in hours}), horizon_days (H), seed.
    Output: (patients, days)
      patients: one row per patient with booking info, access_days, and start, end,
                waiting (hours) if scanned on days 1..H, NaN if scanned later.
      days: one row per machine-day (machines 1, 2; days 1..H) with overtime, idle (hours),
            utilisation and n_patients.
    No warm-up is removed here.
    """
    calls = generate_calls(params, samples, horizon_days, seed)

    # --- booking, in call order ---
    bs = BookingSystem(policy, slot_hours)
    patient_rows = []
    for call in calls.itertuples():
        booking = bs.book(call.ptype, call.duration, call.call_day, call.call_time)
        row = dict(booking)                     # a copy, so bs.bookings is not changed
        row["patient_id"] = call.patient_id
        patient_rows.append(row)

    booking_columns = ["patient_id", "ptype", "call_day", "call_time", "machine",
                       "day", "slot_start", "duration", "access_days"]
    patients = pd.DataFrame(patient_rows, columns=booking_columns)
    patients.insert(1, "policy", policy)
    patients.insert(2, "seed", seed)

    # --- execution of every machine-day 1..H, also the empty ones ---
    executed_rows = []
    day_rows = []
    for machine in MACHINES:
        for day in range(1, horizon_days + 1):
            booked = bs.schedule.get((machine, day), [])
            records, summary = run_day(booked)
            for record in records:
                executed_rows.append({
                    "machine": machine,
                    "day": day,
                    "slot_start": record["slot_start"],
                    "start": record["start"],
                    "end": record["end"],
                    "waiting": record["waiting"],
                })
            day_rows.append({
                "machine": machine,
                "day": day,
                "overtime": summary["overtime"],
                "idle": summary["idle"],
                "utilisation": summary["utilisation"],
                "n_patients": summary["n_patients"],
                "policy": policy,
                "seed": seed,
            })

    executed = pd.DataFrame(executed_rows, columns=["machine", "day", "slot_start", "start", "end", "waiting"])
    key = ["machine", "day", "slot_start"]      # one slot = one patient
    assert not executed.duplicated(key).any(), "two scans share the same slot"
    assert not patients.duplicated(key).any(), "two bookings share the same slot"

    # left merge: patients scanned after day H keep NaN for start, end and waiting
    patients = patients.merge(executed, on=key, how="left", validate="one_to_one")
    assert patients["start"].notna().sum() == len(executed), "a scan did not match a booking"

    days = pd.DataFrame(day_rows)
    return patients, days
