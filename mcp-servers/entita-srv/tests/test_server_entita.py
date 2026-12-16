"""Test del server entita con un modello finto: codici, finestre, unione, tool via MCPServer."""

import json
import zipfile

import pytest
from mcp import Client

CF_OK = "RSSMRA80A01H501U"
VAT_OK = "01234567897"
IBAN_OK = "IT60X0542811101000000123456"


@pytest.fixture
def fake_model(srv, monkeypatch):
    """Al posto del modello: ogni etichetta trova le parole date, dove compaiono."""
    words: dict[str, list[str]] = {}
    calls: list[list[str]] = []

    def predict(texts, labels):
        calls.append(labels)
        results = []
        for text in texts:
            found = {}
            for label in labels:
                kind = next(k for k, names in srv.LABELS.items() if label in names)
                found[label] = [
                    {"text": w, "confidence": 0.9, "start": i, "end": i + len(w)}
                    for w in words.get(kind, [])
                    for i in range(len(text))
                    if text.startswith(w, i)
                ]
            results.append(found)
        return results

    monkeypatch.setattr(srv, "predict", predict)
    predict.words, predict.calls = words, calls
    return predict


@pytest.fixture
def root(tmp_path, monkeypatch, srv):
    base = tmp_path / "permessa"
    base.mkdir()
    (tmp_path / "fuori.txt").write_text("Mario Rossi")
    monkeypatch.setenv(srv.ROOTS_VAR, str(base))
    return base


# ----------------------------------------------------------------- percorsi e lettura


def test_paths_outside_roots_refused(srv, root):
    (root / "link.txt").symlink_to(root.parent / "fuori.txt")
    for value in (str(root.parent / "fuori.txt"), "../fuori.txt", "link.txt"):
        with pytest.raises(srv.EntityError, match="fuori dalle cartelle permesse"):
            srv.resolve_file(value)


def test_no_roots_configured(srv, monkeypatch):
    monkeypatch.delenv(srv.ROOTS_VAR, raising=False)
    with pytest.raises(srv.EntityError, match="FILE_ROOTS"):
        srv.resolve_file("x.txt")


def test_folder_missing_binary_and_empty_refused(srv, root):
    (root / "foto.png").write_bytes(b"\x89PNG\x00\x00")
    (root / "vuoto.txt").write_text("  \n")
    with pytest.raises(srv.EntityError, match="non è un file"):
        srv.resolve_file(str(root))
    with pytest.raises(srv.EntityError, match="non esiste"):
        srv.resolve_file("manca.txt")
    with pytest.raises(srv.EntityError, match="formato non supportato"):
        srv.read_document(root / "foto.png")
    with pytest.raises(srv.EntityError, match="è vuoto"):
        srv.read_document(root / "vuoto.txt")


def test_scanned_pdf_is_reported(srv, root):
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument.new()
    document.new_page(200, 200)
    document.save(root / "scansione.pdf")
    with pytest.raises(srv.EntityError, match="scansione"):
        srv.read_document(root / "scansione.pdf")


def test_read_docx(srv, root):
    xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        "<w:p><w:r><w:t>Mario </w:t></w:r><w:r><w:t>Rossi</w:t></w:r></w:p><w:p><w:r><w:t>Roma</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    with zipfile.ZipFile(root / "atto.docx", "w") as archive:
        archive.writestr("word/document.xml", xml)
    assert srv.read_document(root / "atto.docx") == "Mario Rossi\nRoma"


# ----------------------------------------------------------------- codici


def test_check_digits(srv):
    assert srv.valid_tax_code(CF_OK) and not srv.valid_tax_code(CF_OK[:-1] + "A")
    assert srv.valid_vat(VAT_OK) and not srv.valid_vat("01234567890") and not srv.valid_vat("0" * 11)
    assert srv.valid_iban(IBAN_OK) and not srv.valid_iban(IBAN_OK[:-1] + "7")


def test_wrong_tax_code_is_kept_and_flagged(srv):
    spans = list(srv.find_tax_codes(f"C.F. {CF_OK.lower()} e RSSMRA80A01H501A"))
    assert [(s.text, s.valid) for s in spans] == [(CF_OK, True), ("RSSMRA80A01H501A", False)]


def test_iban_with_spaces(srv):
    [span] = srv.find_ibans("IBAN IT60 X054 2811 1010 0000 0123 456 intestato")
    assert (span.text, span.valid) == (IBAN_OK, True)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"numero {VAT_OK}", [(VAT_OK, True)]),
        (f"IT{VAT_OK}", [(VAT_OK, True)]),
        ("numero 01234567890", []),  # 11 cifre qualsiasi
        ("P.IVA 01234567890", [("01234567890", False)]),
        ("Partita IVA n. 01234567890", [("01234567890", False)]),
        (f"{VAT_OK}5", []),
        (IBAN_OK, []),
    ],
)
def test_vat_numbers(srv, text, expected):
    assert [(s.text, s.valid) for s in srv.find_vat_numbers(text)] == expected


def test_email_without_final_dot(srv):
    assert [s.text for s in srv.find_emails("scrivere a a.moretti@pec.example.it.")] == ["a.moretti@pec.example.it"]


@pytest.mark.parametrize(
    ("kind", "text", "expected"),
    [
        ("data", "il 22.11.1990, il 1/2/25 e 12-03-2026.", ["22.11.1990", "1/2/25", "12-03-2026"]),
        ("data", "n. 412/2025, tel. 35/40/1234, 12/03-2026, 99.10.2020", []),
        ("importo", "€ 48.500,00, 3.450,75 euro, euro 15.000. EUR 2,00", ["€ 48.500,00", "3.450,75 euro", "euro 15.000", "EUR 2,00"]),
        ("importo", "foglio 38, 1.200 metri", []),
        ("persona", "Mario Rossi", []),
    ],
)  # fmt: skip
def test_support_patterns(srv, kind, text, expected):
    assert [s.text for s in srv.find_support(text, kind)] == expected


# ----------------------------------------------------------------- finestre


def test_windows_own_every_character_once(srv):
    text = " ".join(f"parola{i}" for i in range(800))
    windows = srv.split_windows(text)
    assert len(windows) > 5
    assert windows[0].own_start == 0 and windows[-1].own_end == len(text)
    for window, following in zip(windows, windows[1:], strict=False):
        assert window.own_end == following.own_start
    for window in windows:
        assert len(window.text) <= srv.WINDOW_CHARS
        assert text[window.start : window.start + len(window.text)] == window.text
        assert window.start <= window.own_start < window.own_end <= window.start + len(window.text)


def test_windows_without_spaces_and_short_text(srv):
    assert sum(w.own_end - w.own_start for w in srv.split_windows("x" * 5000)) == 5000
    assert [w.text for w in srv.split_windows("breve")] == ["breve"]


def test_every_occurrence_counted_once_across_windows(srv, fake_model):
    fake_model.words["persona"] = ["Mario Rossi"]
    text = "\n".join(f"riga {i} Mario Rossi firma" for i in range(300))
    assert len(srv.find_spans(text, ["persona"])["persona"]) == 300


# ----------------------------------------------------------------- insieme


def test_codes_win_over_the_model(srv, fake_model):
    fake_model.words["telefono"] = [VAT_OK, "347 1234567"]
    found = srv.find_spans(f"P.IVA {VAT_OK}, cell. 347 1234567", srv.ALL_TYPES)
    assert [s.text for s in found["partita_iva"]] == [VAT_OK]
    assert [s.text for s in found["telefono"]] == ["347 1234567"]


def test_longest_span_wins(srv, fake_model):
    fake_model.words["persona"] = ["Rossi", "Mario Rossi", "Mario"]
    assert [s.text for s in srv.find_spans("Il sig. Mario Rossi", ["persona"])["persona"]] == ["Mario Rossi"]


def test_merge_ignores_case_spaces_and_punctuation(srv):
    spans = [srv.Span("societa", t, 0, 1) for t in ("Alfa S.r.l.", "ALFA\nSRL", "Beta S.p.A.", "—")]
    assert srv.merge_values(spans) == [{"valore": "Alfa S.r.l.", "volte": 2}, {"valore": "Beta S.p.A.", "volte": 1}]


def test_only_codes_do_not_call_the_model(srv, fake_model):
    assert srv.find_spans(CF_OK, ["codice_fiscale"])["codice_fiscale"][0].text == CF_OK
    assert fake_model.calls == []


def test_limits_are_declared(srv, root, fake_model, monkeypatch):
    monkeypatch.setattr(srv, "MAX_PER_TYPE", 2)
    (root / "tante.txt").write_text(" ".join(f"a{i}@example.it" for i in range(5)))
    result = srv._extract(root / "tante.txt", ["email"])
    assert len(result["entita"]["email"]) == 2 and result["troncato"]
    assert "2 valori su 5" in result["nota"]
    monkeypatch.setattr(srv, "MAX_CHARS", 20)
    assert "primi 20 caratteri" in srv._extract(root / "tante.txt", ["email"])["nota"]


# ----------------------------------------------------------------- tool


async def test_tool_result(srv, root, fake_model):
    fake_model.words["persona"] = ["Mario Rossi"]
    (root / "atto.txt").write_text(f"Mario Rossi, C.F. {CF_OK}. Firmato: MARIO ROSSI, Mario Rossi")
    async with Client(srv.mcp) as client:
        answer = await client.call_tool("estrai_entita", {"file": "atto.txt", "tipi": ["persona", "codice_fiscale", "iban"]})
    data = json.loads(answer.content[0].text)
    assert data["entita"] == {
        "persona": [{"valore": "Mario Rossi", "volte": 2}],
        "codice_fiscale": [{"valore": CF_OK, "volte": 1, "valido": True}],
    }
    assert data["non_trovati"] == ["iban"] and not data["troncato"]


async def test_tool_errors_reach_the_model(srv, root, monkeypatch, tmp_path):
    (root / "atto.txt").write_text("Mario Rossi")
    monkeypatch.setenv("GLINER_DIR", str(tmp_path / "vuota"))
    srv.load_model.cache_clear()
    async with Client(srv.mcp) as client:
        missing = await client.call_tool("estrai_entita", {"file": "manca.txt"})
        no_model = await client.call_tool("estrai_entita", {"file": "atto.txt"})
        bad_type = await client.call_tool("estrai_entita", {"file": "atto.txt", "tipi": ["pianeta"]})
    assert missing.is_error and "non esiste" in missing.content[0].text
    assert no_model.is_error and "modello non trovato" in no_model.content[0].text
    assert bad_type.is_error
