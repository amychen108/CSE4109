"""M5 prediction rule: M4 with class weights, plus a step that lets some ESI 3 patients become ESI 4."""
import numpy as np


def predict_m5(bundle, df):
    """(ESI level 1-4, probability per level) for each row of df.

    bundle is the dict saved by CSE4109final.ipynb. The base model (M4 with class
    weights) decides between ESI 1-3, and only patients it calls ESI 3 can be moved
    to ESI 4. Its own ESI 4 answers are not used, so the cutoff covers every ESI 4.
    In the final m5.pkl the cutoff is infinite (step turned off), so nobody is moved.
    """
    proba = np.asarray(bundle["base"].predict_proba(df), dtype=float)
    proba[:, 3] = 0
    proba /= proba.sum(axis=1, keepdims=True)
    pred = proba.argmax(axis=1) + 1

    # Last column is ESI 4 for every kind of score.
    score = np.asarray(bundle["esi4"].predict_proba(df), dtype=float)[:, -1]
    flag = (pred == 3) & (score >= bundle["cutoff"])
    pred[flag] = 4

    # An ESI 4 call is as likely to be right as it was in cross-validation.
    # The rest is shared over ESI 1-3 in the base model's proportions.
    proba[flag] *= 1 - bundle["hit_rate"]
    proba[flag, 3] = bundle["hit_rate"]
    return pred, proba
