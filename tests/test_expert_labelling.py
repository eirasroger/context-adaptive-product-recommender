import json

from ingest import expert_answers
from ingest.expert_labelling import PRODUCTS, scenario_id
from serve.study import SCENARIO


def test_labelling_ids_are_accepted_by_the_study_api():
    for category_key in PRODUCTS:
        for number in (1, 252, 9999):
            assert SCENARIO.match(scenario_id(category_key, number))


def test_only_labelling_answers_become_training_labels(tmp_path, monkeypatch):
    scenario = {"id": "labelling_facade_system_0001", "alternatives": [{"id_prod": "p1"}, {"id_prod": "p2"}]}
    scenarios = tmp_path / "scenarios.json"
    scenarios.write_text(json.dumps([scenario]), encoding="utf-8")
    answers = tmp_path / "answers"
    answers.mkdir()
    answer = {"scores": {"A": 80, "B": 30}, "confidence": 70, "note": ""}
    (answers / "expert_1.json").write_text(json.dumps({
        "labelling_facade_system_0001": answer, "validation_facade_system_01": answer,
    }), encoding="utf-8")
    monkeypatch.setattr(expert_answers, "SCENARIOS", scenarios)
    monkeypatch.setattr(expert_answers, "ANSWERS", answers)

    labels = expert_answers.labelling_labels("facade_system")

    assert [entry["id"] for entry in labels] == ["labelling_facade_system_0001"]
    assert [(a["id_prod"], a["pref"], a["conf"]) for a in labels[0]["labelled_alternatives"]] == [
        ("p1", 0.8, 0.7), ("p2", 0.3, 0.7)]
