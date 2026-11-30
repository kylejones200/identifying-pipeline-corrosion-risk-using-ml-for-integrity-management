"""Loading, population and features."""

from __future__ import annotations

import pandas as pd
import pytest

from corrosion_risk.config import (
    AGE,
    CARBON_STEEL,
    CAUSE,
    DIAMETER,
    HOOP,
    ITEM,
    MATERIAL,
    PIPE,
    PRESSURE,
    READ_COLUMNS,
    SMYS,
    TARGET,
    WALL,
)
from corrosion_risk.phmsa import (
    build_features,
    load_incidents,
    measure_fill_rates,
    select_pipe_incidents,
)

CONTACT_WORDS = (
    "EMAIL",
    "PHONE",
    "FAX",
    "PREPARE",
    "AUTHORIZER",
    "CONTACT",
    "ADDRESS",
    "NARRATIVE",
)


def test_only_listed_columns_are_read_and_none_holds_contacts(export):
    frame = load_incidents(export)
    assert set(frame.columns) == set(READ_COLUMNS)
    assert not [c for c in frame.columns if any(word in c for word in CONTACT_WORDS)]


def test_population_is_carbon_steel_pipe(export):
    pipe = select_pipe_incidents(load_incidents(export))
    assert set(pipe[ITEM]) == {PIPE}
    assert set(pipe[MATERIAL]) == {CARBON_STEEL}
    assert pipe[CAUSE].nunique() > 1


def test_fields_are_filled_for_every_cause_in_the_population(export):
    # A field filled only for corrosion reports would leak the label through its gaps.
    rates = measure_fill_rates(select_pipe_incidents(load_incidents(export)))
    known = [DIAMETER, WALL, SMYS, PRESSURE, "CLASS_LOCATION_TYPE", "COULD_BE_HCA", "ON_OFF_SHORE"]
    gap = (rates["corrosion"] - rates["other"]).abs()
    assert (gap[known] < 0.15).all()


def test_hoop_stress_age_and_target_known_values():
    row = dict.fromkeys(READ_COLUMNS, "X")
    row |= {"IYEAR": "2020", "INSTALLATION_YEAR": "1960", CAUSE: "CORROSION FAILURE"}
    row |= {DIAMETER: "20", WALL: "0.25", SMYS: "52000", PRESSURE: "650"}
    features = build_features(pd.DataFrame([row])).iloc[0]
    assert features[AGE] == 60
    assert features[TARGET] == 1
    # P D / (2 t) = 650 * 20 / 0.5 = 26,000 psi = 50% of 52,000 psi
    assert features[HOOP] == pytest.approx(50.0)
