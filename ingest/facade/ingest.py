"""Read the working facade dataset into the corpus, keyed by registry keys throughout."""

from __future__ import annotations

from sqlalchemy.orm import Session

from core.registry import Registry
from ingest.corpus import ComposedSource, Labeller, add_labelled_scenarios
from ingest.facade.synthesise import CATEGORY_KEY

SOURCE = ComposedSource(
    key="facade_composed",
    category_key=CATEGORY_KEY,
    display_name="Facade systems composed from EPD layers",
    citation="Composed from European EN 15804+A2 EPDs by ingest.facade.synthesise.",
    adapter_version="facade_v1",
    metadata_fields=frozenset({"id_prod", "typology", "sources", "derived_from", "levers"}),
)
LABELLERS = {
    "rule": Labeller("synthetic", "rule:facade_v1", "Declared rule over registry directions and stakeholder priorities."),
    "llm": Labeller("llm", "llm:claude", "Language model, scenario by scenario, following ingest/facade/labelling_brief.md."),
}


def add_dataset(
    session: Session, registry: Registry, labeller: str, sets: int, seed: int, resynthesise: bool
) -> dict[str, int]:
    """The facade sets for the joint build, synthesising the working dataset first if it is missing."""
    from ingest.facade import compose, synthesise

    scenarios = synthesise.DATASET_DIR / synthesise.SCENARIOS_FILE
    labels = synthesise.DATASET_DIR / (synthesise.LLM_LABELS_FILE if labeller == "llm" else synthesise.LABELS_FILE)
    if resynthesise or not scenarios.exists():
        library = compose.Library.load()
        print(f"EPD layers: {library.summary()}")
        print(f"values set aside as unit errors: {len(compose.set_aside)}")
        synthesise.write(registry, library, synthesise.DATASET_DIR, sets, seed)
        print(f"wrote the working dataset to {synthesise.DATASET_DIR}")
    return add_labelled_scenarios(session, registry, SOURCE, scenarios, labels, LABELLERS[labeller])
