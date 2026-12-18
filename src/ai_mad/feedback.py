"""Incorporate measured SDI into the next steel design round."""

import numpy as np
import pandas as pd

from .optimization import COMPOSITION_DECIMALS, ELEMENTS, feasible


def _keys(frame: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(frame[ELEMENTS].round(COMPOSITION_DECIMALS))


def add_feedback(
    train_df: pd.DataFrame, test_df: pd.DataFrame | None, feedback_df: pd.DataFrame
) -> pd.DataFrame:
    """Update the training set with the mean experimental SDI for each composition.

    Average repeated measurements of a composition in the new data.
    For a composition already in the training set, supply the updated mean
    across all measurements. The training table does not store test counts.
    Applying the same data again leaves the result unchanged.
    """
    columns = [*ELEMENTS, "SDI"]
    if list(train_df.columns) != columns or (test_df is not None and list(test_df.columns) != columns):
        raise ValueError("Feedback requires steel datasets with columns C, Mn, Al, Si, Fe, SDI.")
    if feedback_df.empty or not set(columns).issubset(feedback_df.columns):
        raise ValueError("Provide the nominal C, Mn, Al, Si and Fe contents (wt.%) and the mean experimental SDI for at least one alloy.")
    measured = feedback_df[columns].astype(float)
    if not feasible(measured[ELEMENTS].to_numpy()).all():
        raise ValueError("Feedback must be within the steel search bounds and sum to 100 wt.%.")
    if not np.isfinite(measured["SDI"]).all() or (measured["SDI"] <= 0).any():
        raise ValueError("Measured SDI must be finite and positive.")

    train_keys, incoming = _keys(train_df), _keys(measured)
    if train_keys.has_duplicates:
        raise ValueError("Training data must have one SDI per composition.")
    if test_df is not None:
        test_keys = _keys(test_df)
        if train_keys.isin(test_keys).any() or incoming.isin(test_keys).any():
            raise ValueError("Training and feedback compositions must be disjoint from the test set.")

    measured.index = incoming
    updated_means = measured["SDI"].groupby(level=list(range(len(ELEMENTS))), sort=False).mean()
    updated = train_df.copy()
    updated.index = train_keys
    updated["SDI"] = updated_means.reindex(train_keys).fillna(updated["SDI"])
    new = measured.loc[~incoming.duplicated() & ~incoming.isin(train_keys)].copy()
    new["SDI"] = updated_means.reindex(new.index)
    return pd.concat([updated, new], ignore_index=True)
