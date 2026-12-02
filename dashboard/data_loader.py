"""Load published evidence and prepare display-safe cohorts."""
import json

import pandas as pd
import streamlit as st

from quick_start import ROOT, load_release, validation_sample

REPORTS = ROOT / "reports"
PREVIEW = ["filing_year", "industry", "entity_type", "offering_amount",
           "amount_sold", "investor_count", "previous_round_count", "target_24m"]


@st.cache_resource(show_spinner=False)
def release():
    return load_release()


@st.cache_data(show_spinner=False)
def table(stage, name):
    folder = REPORTS / stage
    path = folder / "tables" / f"{name}.csv"
    return pd.read_csv(path if path.is_file() else folder / f"{name}.csv")


@st.cache_data(show_spinner=False)
def slides():
    return json.loads((REPORTS / "presentation/contenu_slides.json").read_text(encoding="utf-8-sig"))


def filter_filings(frame, years, industries, types, history):
    mask = frame.filing_year.between(*years)
    if industries:
        mask &= frame.industry.isin(industries)
    if types:
        mask &= frame.entity_type.isin(types)
    if history is not None:
        mask &= frame.previous_round_count.gt(0) if history else frame.previous_round_count.eq(0)
    return frame.loc[mask]


def validation_cohort(frame):
    return frame.loc[frame.filing_date.between("2020-01-01", "2022-01-01", inclusive="left")]


def validation_row(frame, position=None):
    if position is None:
        return validation_sample(frame, size=1)
    cohort = validation_cohort(frame)
    if not 0 <= position < len(cohort):
        raise IndexError("Cette observation se trouve hors de la validation.")
    return cohort.iloc[[position]]


def display_sample(frame, limit=15):
    return frame.loc[:, PREVIEW].head(limit).reset_index(drop=True)

