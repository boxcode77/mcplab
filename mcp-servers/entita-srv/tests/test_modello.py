"""Test con il modello vero: si saltano se non è stato convertito (vedi README)."""

import pytest

TEXT = (
    "Il Tribunale di Verona, con sentenza n. 412/2025 del 18 novembre 2025, condanna Alfa Costruzioni S.r.l., "
    "in persona di Giorgio Ferraris, al pagamento di € 42.300,00 ai sensi dell'art. 1453 c.c."
)


@pytest.fixture(scope="module")
def real_model(srv):
    import modello

    if not (modello.model_dir(modello.model_name()) / modello.CONFIG_FILE).is_file():
        pytest.skip("modello non convertito")


def test_entities_of_a_judgment(srv, real_model):
    found = {kind: [s.text for s in spans] for kind, spans in srv.find_spans(TEXT, srv.ALL_TYPES).items()}
    assert found["ente"] == ["Tribunale di Verona"]
    assert found["societa"] == ["Alfa Costruzioni S.r.l."]
    assert found["persona"] == ["Giorgio Ferraris"]
    assert found["data"] == ["18 novembre 2025"]
    assert found["importo"] == ["€ 42.300,00"]
    assert found["numero_atto"] == ["412/2025"]


def test_library_errors_are_raised_not_printed(srv, real_model, monkeypatch, capsys):
    model = srv._worker.submit(srv.load_model).result()
    monkeypatch.setattr(model, "_extract_sample", lambda **_: 1 / 0)
    with pytest.raises(srv.EntityError, match="non riuscita.*division by zero"):
        srv.predict(["testo"], ["data"])
    assert capsys.readouterr().out == ""
