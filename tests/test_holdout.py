"""The expert page's held-out data against the registry it is scored under."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from serve.study import SCENARIO

PAGE_DATA = Path(__file__).resolve().parents[1] / "frontend" / "src" / "expert" / "holdout.json"


@pytest.fixture(scope="module")
def study():
    return json.loads(PAGE_DATA.read_text(encoding="utf-8"))


def test_every_scenario_names_contexts_and_stakeholders_the_registry_offers(study, registry):
    for scenario in study["scenarios"]:
        assert SCENARIO.match(scenario["id"]), scenario["id"]
        category = registry.category(scenario["category"])
        assert set(scenario["contexts"]) <= category.available_contexts, scenario["id"]
        assert scenario["stakeholders"] and set(scenario["stakeholders"]) <= set(registry.stakeholders), scenario["id"]


def test_every_situation_line_describes_a_context_of_its_category(study, registry):
    for category_key, lines in study["situations"].items():
        assert set(lines) <= registry.category(category_key).available_contexts, category_key


def test_every_product_value_is_a_registry_value_of_its_category(study, registry):
    shown = {product for scenario in study["scenarios"] for product in scenario["products"]}
    assert shown <= set(study["products"])
    for scenario in study["scenarios"]:
        category = registry.category(scenario["category"])
        for key in scenario["products"]:
            for indicator_key, value in study["products"][key]["values"].items():
                assert indicator_key in category.members, (key, indicator_key)
                indicator = registry.indicator(indicator_key)
                if indicator.is_scale:
                    indicator.level(value)
                else:
                    assert isinstance(value, (int, float)), (key, indicator_key)
