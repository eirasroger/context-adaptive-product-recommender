from __future__ import annotations

import pytest

from core import registry as registry_module
from db.seed import SEED_DIR, seed
from db.session import create_all, create_db_engine, session_factory


@pytest.fixture(scope="session")
def engine(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "test.db"
    engine = create_db_engine(path)
    create_all(engine)
    return engine


@pytest.fixture(scope="session")
def seeded(engine):
    session = session_factory(engine)()
    seed(session)
    session.commit()
    return session


@pytest.fixture(scope="session")
def fresh_seeded(tmp_path_factory):
    """A seeded database of a test's own, for a test that writes to it."""

    def make(seed_dir=SEED_DIR):
        engine = create_db_engine(tmp_path_factory.mktemp("fresh") / "registry.db")
        create_all(engine)
        session = session_factory(engine)()
        seed(session, seed_dir)
        session.commit()
        return session

    return make


@pytest.fixture(scope="session")
def registry(seeded):
    return registry_module.from_session(seeded, version="test")


@pytest.fixture(scope="session")
def category_key(registry):
    return sorted(registry.categories)[0]


@pytest.fixture(scope="session")
def checkpoint(registry, seeded, tmp_path_factory):
    """A small untrained model saved with the seeded registry."""
    import torch

    from db import release as release_module
    from model import checkpoint as checkpoint_module
    from model.recommender import ModelConfig, Recommender

    blob = release_module.canonical_yaml(release_module.export(seeded))
    torch.manual_seed(0)
    model = Recommender(
        ModelConfig.for_registry(registry, dim=32, encoder_blocks=1, comparator_blocks=1)
    )
    path = tmp_path_factory.mktemp("checkpoint") / "model.pt"
    checkpoint_module.save(
        path,
        model,
        registry,
        blob,
        checkpoint_module.CheckpointMeta(
            registry_version="test",
            registry_content_hash=registry.content_hash,
            snapshot_hash="deadbeef",
            split_key="default",
            created_at=checkpoint_module.now(),
            metrics={},
            max_contexts={key: 2 for key in registry.categories},
            max_stakeholders={key: 3 for key in registry.categories},
        ),
    )
    return path


@pytest.fixture(scope="session")
def served(checkpoint):
    """That model exported to the ONNX file the service runs."""
    from model.export import export

    return export(checkpoint, checkpoint.with_name("model.onnx"))
