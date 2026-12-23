import os
import shutil

import pytest

from integraldb.config import Settings
from integraldb.demo import make_demo_docs
from integraldb.ingest import sync
from integraldb.providers import FakeProvider
from integraldb.sources import FolderSource
from integraldb.store import Store


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch, tmp_path):
    """The developer's own settings (and .env, read from the working directory) must not reach a test."""
    for name in list(os.environ):
        if name.startswith(("OLLAMA_", "INTEGRALDB_")):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


@pytest.fixture(scope="session")
def demo_docs_master(tmp_path_factory):
    return make_demo_docs(tmp_path_factory.mktemp("demo") / "docs")


@pytest.fixture
def docs(tmp_path, demo_docs_master):
    """A private copy each test may edit."""
    dst = tmp_path / "docs"
    shutil.copytree(demo_docs_master, dst)
    return dst


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, INTEGRALDB_DATA_DIR=tmp_path / "data", INTEGRALDB_PROVIDER="fake")


@pytest.fixture
def store(settings):
    s = Store(settings.db_path)
    yield s
    s.close()


@pytest.fixture
def provider():
    return FakeProvider()


@pytest.fixture
def indexed(store, provider, docs, settings):
    sync(store, provider, FolderSource(docs), settings)
    return store
