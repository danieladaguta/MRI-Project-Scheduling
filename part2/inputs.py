"""Interface between Part I (estimation) and Part II (simulation).

Part I delivers two CSV files:
  partI_inputs.csv        one row per replicate; replicate 0 = point estimates,
                          1..B = bootstrap replicates. Columns (all in hours):
                            lam1       type 1 calls per working hour
                            mu1, sd1   type 1 scan duration (normal)
                            mean_ia2   type 2 mean time between calls
                            mean_dur2  type 2 mean scan duration
  partI_type2_samples.csv observed type 2 values (kind = interarrival | duration),
                          resampled and rescaled to mean_ia2 / mean_dur2.
Reads: the two Part I CSV files in ../output/ (paths in config.py, passed to load()). Writes: nothing.
Run: not run directly; used by simulate.py and the study scripts.
"""
import pandas as pd  # reading the CSV files

INPUTS = ["lam1", "mu1", "sd1", "mean_ia2", "mean_dur2"]   # the five estimated inputs
SAMPLE_KINDS = ["interarrival", "duration"]                 # the two kinds of type 2 observations

# Type 1 durations are normal, so a negative draw is possible in theory. Floor (from the Part I
# handover): never shorter than 0.01 h. With mu1 = 0.43 h and sd1 = 0.10 h a draw below it is
# about 4.3 sd away, so it should practically never happen; the studies count how often it does.
MIN_SCAN_HOURS = 0.01


def load(params_csv, samples_csv):
    """Read the two Part I files.

    Output: (p, samples) with p = parameter table indexed by replicate (0 = point
    estimates) and samples = {"interarrival": array, "duration": array} in hours.
    """
    p = pd.read_csv(params_csv)
    for column in ["replicate"] + INPUTS:
        assert column in p.columns, f"{params_csv}: column {column!r} is missing"
    p = p.set_index("replicate")
    assert 0 in p.index, f"{params_csv}: replicate 0 (the point estimates) is missing"
    assert (p[INPUTS] > 0).all().all(), f"{params_csv}: every input must be positive"

    s = pd.read_csv(samples_csv)
    for column in ["kind", "value"]:
        assert column in s.columns, f"{samples_csv}: column {column!r} is missing"
    samples = {}
    for kind in SAMPLE_KINDS:
        values = s[s["kind"] == kind]["value"].to_numpy()
        assert len(values) > 0, f"{samples_csv}: no rows of kind {kind!r}"
        assert (values > 0).all(), f"{samples_csv}: every {kind} must be positive"
        samples[kind] = values
    return p, samples


def central(p):
    """The point estimates (replicate 0) as {input name: value}."""
    values = {}
    for name in INPUTS:
        values[name] = p.loc[0, name]
    return values


def bounds(p, low_quantile, high_quantile):
    """Low and high value per input for the sensitivity analysis: {input: (low, high)}.

    The quantiles are taken over the bootstrap replicates only (replicate 0 left out),
    with pandas' default linear interpolation between replicates.
    """
    boot = p.drop(index=0)
    result = {}
    for name in INPUTS:
        result[name] = (boot[name].quantile(low_quantile), boot[name].quantile(high_quantile))
    return result


class Sampler:
    """Draws inter-arrival times and scan durations (hours) for one parameter set."""

    def __init__(self, params, samples, rng):
        """params: Part I values; samples: type 2 observations; rng: numpy random generator."""
        self.p = params
        self.rng = rng
        # rescale the observed type 2 values so their mean equals the scenario value (multiplicative)
        self.ia2 = samples["interarrival"] * params["mean_ia2"] / samples["interarrival"].mean()
        self.dur2 = samples["duration"] * params["mean_dur2"] / samples["duration"].mean()

    def interarrival(self, ptype):
        """Time to the next call of this type, in working hours."""
        if ptype == 1:
            return self.rng.exponential(1 / self.p["lam1"])   # Poisson calls: exponential gaps
        return self.rng.choice(self.ia2)                      # type 2: one of the observed gaps

    def duration(self, ptype):
        """Scan duration of one patient of this type, in hours."""
        if ptype == 1:
            return max(MIN_SCAN_HOURS, self.rng.normal(self.p["mu1"], self.p["sd1"]))
        return self.rng.choice(self.dur2)                     # type 2: one of the observed durations
