"""Small, tested helpers for checking that treatment and control look alike.

None of these functions look at the outcome column. Pass only the columns you want to compare.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, chisquare


def smd(values_treated, values_control):
    """Standardised mean difference: (mean_t - mean_c) / sqrt((var_t + var_c) / 2).

    Missing values are ignored. Returns NaN when both groups have zero spread
    (a constant column), because the ratio is then undefined.
    """
    t = pd.Series(values_treated).dropna()
    c = pd.Series(values_control).dropna()
    pooled_sd = np.sqrt((t.var() + c.var()) / 2)
    if not pooled_sd > 0:
        return np.nan
    return (t.mean() - c.mean()) / pooled_sd


def smd_table(df, columns, group="treatment_flg"):
    """SMD (treatment minus control) for each numeric column."""
    rows = {col: smd(df.loc[df[group] == 1, col], df.loc[df[group] == 0, col]) for col in columns}
    return pd.Series(rows, name="smd")


def srm_test(n_treated, n_control, expected_treated_share=0.5):
    """Sample ratio mismatch: chi-square test of the group sizes against the planned split.

    A tiny p-value means the split is not what was planned. A large one means
    "no evidence of a problem", not proof the assignment was random.
    """
    total = n_treated + n_control
    expected = [total * expected_treated_share, total * (1 - expected_treated_share)]
    stat, p = chisquare([n_treated, n_control], f_exp=expected)
    return {"treated": n_treated, "control": n_control, "expected_treated_share": expected_treated_share,
            "observed_treated_share": n_treated / total, "chi2": stat, "p_value": p}


def missing_rate_by_group(df, column, group="treatment_flg"):
    """Share of missing values in `column` for each group, and a chi-square p-value for the difference."""
    missing = df[column].isna()
    table = pd.crosstab(df[group], missing).reindex(columns=[False, True], fill_value=0)
    rates = missing.groupby(df[group]).mean()
    if (table.sum(axis=0) == 0).any():      # nothing missing (or all missing): no difference to test
        return rates, np.nan
    _, p, _, _ = chi2_contingency(table, correction=False)
    return rates, p


def category_share_by_group(df, column, group="treatment_flg"):
    """Share of each category within each group, and a chi-square p-value for 'same mix in both groups'."""
    counts = pd.crosstab(df[group], df[column])
    _, p, _, _ = chi2_contingency(counts, correction=False)
    return counts.div(counts.sum(axis=1), axis=0), p
