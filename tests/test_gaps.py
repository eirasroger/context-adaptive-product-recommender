import json
import random
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from core import registry as registry_module
from db.models import ComparisonSet, DataSource, DatasetSplit
from db.seed import seed
from db.session import create_all, create_db_engine, session_factory
from eval.metrics import strata_of
from ingest import gaps
from ingest.partition import label
from ingest.split import assign

CATEGORY = "indoor_partition"


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    engine = create_db_engine(tmp_path_factory.mktemp("gaps") / "registry.db")
    create_all(engine)
    session = session_factory(engine)()
    seed(session)
    session.commit()
    return session


@pytest.fixture(scope="module")
def registry(session):
    return registry_module.from_session(session, version="seeded")


def _product(registry, key: str) -> dict:
    product = {"id_prod": key, "typology": "framed"}
    for indicator_key in gaps.hideable(registry, CATEGORY):
        indicator = registry.indicator(indicator_key)
        product[indicator_key] = indicator.levels[1].key if indicator.is_scale else 10.0
    return product


def _scenario(registry, external_id: str = "partition_000001", size: int = 4) -> dict:
    return {"id": external_id, "shortlist": "across", "contexts": ["heavy_use"], "stakeholders": ["cost_conscious_developer"],
            "alternatives": [_product(registry, f"p{i}") for i in range(size)]}


def _hidden(scenario: dict) -> list[tuple[str, str]]:
    return [(a["id_prod"], k) for a in scenario["alternatives"] for k, v in a.items() if v is None]


@pytest.mark.parametrize("strategy", gaps.STRATEGIES)
def test_every_scenario_with_gaps_hides_at_least_one_known_value(registry, strategy):
    rng = random.Random(0)
    for _ in range(300):
        gapped = gaps.hide(registry, CATEGORY, _scenario(registry, size=rng.randint(2, 5)), rng, strategy)
        assert _hidden(gapped)
        assert gapped["shortlist"] == "gaps:across"


def test_a_hidden_value_is_blank_in_the_scenario_and_recorded_with_what_it_was(registry):
    complete = _scenario(registry)
    gapped = gaps.hide(registry, CATEGORY, complete, random.Random(1), gaps.RANDOM)
    recorded = [(product, key) for product, keys in gapped["gaps"]["hidden"].items() for key in keys]
    assert sorted(recorded) == sorted(_hidden(gapped))
    originals = {a["id_prod"]: a for a in complete["alternatives"]}
    for product, keys in gapped["gaps"]["hidden"].items():
        for key, value in keys.items():
            assert originals[product][key] == value


def test_targeted_gaps_hide_only_what_the_situation_or_a_stakeholder_cares_about(registry):
    scenario = _scenario(registry)
    allowed = gaps.targeted(registry, CATEGORY, scenario["contexts"], scenario["stakeholders"])
    assert "impact_resistance" in allowed and "cost_product" in allowed
    rng = random.Random(2)
    for _ in range(200):
        assert {key for _, key in _hidden(gaps.hide(registry, CATEGORY, scenario, rng, gaps.TARGETED))} <= allowed


def test_the_same_for_all_pattern_hides_one_indicator_in_every_product(registry):
    gapped = gaps.hide(registry, CATEGORY, _scenario(registry), random.Random(3), gaps.RANDOM, gaps.SAME_FOR_ALL)
    hidden = _hidden(gapped)
    assert {product for product, _ in hidden} == {f"p{i}" for i in range(4)}
    assert len({key for _, key in hidden}) == 1


def test_a_named_pattern_the_scenario_cannot_carry_is_refused(registry):
    scenario = _scenario(registry, size=2)
    scenario["alternatives"][1] = {"id_prod": "p1", "typology": "framed"}
    with pytest.raises(ValueError, match="cannot be applied"):
        gaps.hide(registry, CATEGORY, scenario, random.Random(4), gaps.RANDOM, gaps.ONE_EACH)


def test_the_labeller_sees_a_hidden_value_as_null_and_never_what_it_was(registry):
    complete = _scenario(registry)
    complete["alternatives"][0]["gwp"] = 123.456
    gapped = gaps.hide(registry, CATEGORY, complete, random.Random(5), gaps.RANDOM, gaps.SAME_FOR_ALL)
    (key,) = {k for _, k in _hidden(gapped)}
    shown, _ = label.ROUND.payload(registry, gapped)
    assert all(row[key] is None for row in shown["alternatives"])
    if key == "gwp":
        assert "123" not in json.dumps(shown)


def test_appended_twins_copy_labelled_sets_without_gaps_and_keep_their_situation(registry):
    existing = [_scenario(registry, f"partition_{i:06d}") for i in range(1, 11)]
    labelled = {s["id"] for s in existing[:6]}

    def draw(rng, external_id):
        return _scenario(registry, external_id)

    added = gaps.append(registry, CATEGORY, existing, labelled, draw, "partition", 10, 0, gaps.MIXED, twin_share=0.4)
    twins = [s for s in added if "twin_of" in s]
    assert len(twins) == 4 and len({t["twin_of"] for t in twins}) == 4
    originals = {s["id"]: s for s in existing}
    for twin in twins:
        original = originals[twin["twin_of"]]
        assert twin["twin_of"] in labelled
        assert (twin["contexts"], twin["stakeholders"]) == (original["contexts"], original["stakeholders"])
        assert [a["id_prod"] for a in twin["alternatives"]] == [a["id_prod"] for a in original["alternatives"]]
    assert [s["id"] for s in added] == [f"partition_{i:06d}" for i in range(11, 21)]
    assert all(_hidden(s) for s in added)


def test_more_twins_than_labelled_sets_is_refused(registry):
    existing = [_scenario(registry, "partition_000001")]
    with pytest.raises(ValueError, match="twins"):
        gaps.append(registry, CATEGORY, existing, {"partition_000001"}, lambda rng, i: _scenario(registry, i),
                    "partition", 4, 0, gaps.RANDOM, twin_share=0.5)


def test_a_twin_and_its_original_always_share_a_fold(session):
    session.add(DataSource(key="gaps_test", display_name="t", citation="t", ingested_at="now",
                           adapter_version="t", content_hash="t"))
    session.flush()
    rows = []
    for i in range(200):
        rows.append(ComparisonSet(category_key=CATEGORY, source_key="gaps_test", provenance_key="llm",
                                  external_id=f"s{i}", created_at="now"))
        rows.append(ComparisonSet(category_key=CATEGORY, source_key="gaps_test", provenance_key="llm",
                                  external_id=f"s{i}_twin", twin_of=f"s{i}", created_at="now"))
    session.add_all(rows)
    session.flush()
    assign(session, "twins")
    folds = {external_id: fold for external_id, fold in session.execute(
        select(ComparisonSet.external_id, DatasetSplit.fold)
        .join(DatasetSplit, DatasetSplit.comparison_set_id == ComparisonSet.id)
        .where(DatasetSplit.split_key == "twins")
    )}
    assert all(folds[f"s{i}"] == folds[f"s{i}_twin"] for i in range(200))
    assert set(folds.values()) == {"train", "val", "test"}
    session.rollback()


def test_a_set_with_gaps_counts_as_gaps_and_under_the_kind_it_was_drawn_as():
    def strata(generator):
        return strata_of(SimpleNamespace(set_generator=[generator]), 0, "shortlist")

    assert strata("gaps:within:framed") == ("gaps", "within", "within:framed")
    assert strata("gaps:across") == ("gaps", "across")
    assert strata("across") == ("across",)


def test_a_freshly_drawn_scenario_with_a_blank_is_refused(registry):
    def draw(rng, external_id):
        scenario = _scenario(registry, external_id)
        scenario["alternatives"][0]["gwp"] = None
        return scenario

    with pytest.raises(ValueError, match="values unknown"):
        gaps.append(registry, CATEGORY, [_scenario(registry)], set(), draw, "partition", 1, 0, gaps.RANDOM)


def test_a_complete_library_borrows_what_an_epd_leaves_undeclared_and_the_default_library_does_not():
    from ingest.epd.layers import Layer, health_status
    from ingest.facade.compose import Library

    declared = Layer("cladding", "metal", "a", "a", {"gwp": 1.0, "wdp": 2.0}, 1.0)
    undeclared = Layer("cladding", "metal", "b", "b", {"gwp": 1.0, "wdp": None}, 1.0)
    complete, default = Library([declared, undeclared], complete=True), Library([declared, undeclared])
    assert all(complete.pick(random.Random(seed), "cladding").values["wdp"] == 2.0 for seed in range(20))
    assert any(default.pick(random.Random(seed), "cladding").values["wdp"] is None for seed in range(20))
    rng = random.Random(0)
    assert all(health_status(rng, 0.0) is not None for _ in range(1000))
