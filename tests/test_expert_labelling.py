from ingest.expert_labelling import PRODUCTS, scenario_id
from serve.study import SCENARIO


def test_labelling_ids_are_accepted_by_the_study_api():
    for category_key in PRODUCTS:
        for number in (1, 252, 9999):
            assert SCENARIO.match(scenario_id(category_key, number))
