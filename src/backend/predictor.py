"""M5 prediction rule: M4, plus a step that lets some ESI 3 patients become ESI 4."""
import numpy as np


def predict_m5(bundle, df):
    """(ESI level 1-4, probability per level) for each row of df.

    bundle is the dict saved by CSE4109final.ipynb. M4 decides first, and only
    patients M4 calls ESI 3 can be moved to ESI 4. M4's ESI 1 and 2 never change.
    """
    proba = np.asarray(bundle["base"].predict_proba(df), dtype=float)
    pred = proba.argmax(axis=1) + 1

    # Last column is ESI 4 for every kind of score.
    score = np.asarray(bundle["esi4"].predict_proba(df), dtype=float)[:, -1]
    flag = (pred == 3) & (score >= bundle["cutoff"])
    pred[flag] = 4

    # An ESI 4 call is as likely to be right as it was in cross-validation.
    # The rest is shared over ESI 1-3 in M4's proportions.
    rest = proba[flag, :3] / proba[flag, :3].sum(axis=1, keepdims=True)
    proba[flag, :3] = rest * (1 - bundle["hit_rate"])
    proba[flag, 3] = bundle["hit_rate"]
    return pred, proba
