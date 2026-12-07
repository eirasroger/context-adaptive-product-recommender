"""Read the labelled partition scenarios into the corpus, keyed by registry keys throughout."""

from __future__ import annotations

from sqlalchemy.orm import Session

from core.registry import Registry
from ingest.corpus import ComposedSource, Labeller, add_labelled_scenarios
from ingest.partition.synthesise import CATEGORY_KEY, DATASET_DIR, LLM_LABELS_FILE, SCENARIOS_FILE

SOURCE = ComposedSource(
    key="partition_composed",
    category_key=CATEGORY_KEY,
    display_name="Indoor partitions composed from EPD layers",
    citation="Composed from European EN 15804+A2 EPDs by ingest.partition.compose.",
    adapter_version="partition_v1",
    metadata_fields=frozenset({"id_prod", "typology", "sources"}),
)
LABELLER = Labeller("llm", "llm:claude", "Language model, scenario by scenario, following ingest/partition/labelling_brief.md.")


def add_dataset(session: Session, registry: Registry) -> dict[str, int]:
    """The labelled partition scenarios; none until a labelling round has been collected."""
    labels = DATASET_DIR / LLM_LABELS_FILE
    if not labels.exists():
        return {}
    return add_labelled_scenarios(session, registry, SOURCE, DATASET_DIR / SCENARIOS_FILE, labels, LABELLER)
