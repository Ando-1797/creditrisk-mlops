import pytest

from src.api import main


class FakeModel:
    """Faux modèle utilisé uniquement pendant les tests."""

    def predict(self, data):
        return [0]

    def predict_proba(self, data):
        return [[0.90, 0.10]]


@pytest.fixture(autouse=True)
def mock_model(monkeypatch):
    """Remplace le chargement réel du modèle par le faux modèle."""

    monkeypatch.setattr(
        main,
        "get_model",
        lambda: FakeModel()
    )
