"""Create a deliberately biased copy of the experiment.

Clients are kept with a probability that depends ONLY on their treatment flag and on one
pre-SMS feature (spend). The outcome is never an input to anything in this file.
"""
import numpy as np

CLIP = 3.0
# keep probability = expit(intercept + slope * z), one pair per arm
TREATED = (0.5, 1.2)       # treated high spenders are kept more often
CONTROL = (-1.0, -0.6)     # control low spenders are kept more often


def expit(x):
    return 1 / (1 + np.exp(-x))


def confounder_score(monetary):
    """Standardised log(monetary), clipped to [-CLIP, CLIP]. Mean and sd come from the array passed in."""
    log_m = np.log(np.asarray(monetary, dtype=float))
    return np.clip((log_m - log_m.mean()) / log_m.std(), -CLIP, CLIP)


def keep_probabilities(treated, z):
    """Probability that each client is kept, given treatment flag (0/1) and score z."""
    treated, z = np.asarray(treated), np.asarray(z)
    return np.where(treated == 1, expit(TREATED[0] + TREATED[1] * z), expit(CONTROL[0] + CONTROL[1] * z))


def draw_sample(treated, z, seed):
    """Boolean mask of kept clients. Only the treatment flag, the score and a seed go in."""
    rng = np.random.default_rng(seed)
    return rng.random(len(z)) < keep_probabilities(treated, z)


def selection_probability(z):
    """P(kept | z) for a randomly assigned client: the average of the two arms' keep probabilities.

    Used only to build the benchmark. The analyst does not have this.
    """
    z = np.asarray(z)
    return (expit(TREATED[0] + TREATED[1] * z) + expit(CONTROL[0] + CONTROL[1] * z)) / 2


def true_propensity(z):
    """P(treated | z, kept). For scoring and diagnostics only; never used to fit or weight."""
    pt, pc = expit(TREATED[0] + TREATED[1] * np.asarray(z)), expit(CONTROL[0] + CONTROL[1] * np.asarray(z))
    return pt / (pt + pc)
