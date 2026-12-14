# Verso la 1.0 — gate di qualità

Con SemVer la 1.0.0 non vuol dire «finito»: vuol dire che l'**interfaccia pubblica è dichiarata** e
da lì in poi non si rompe senza alzare la versione maggiore (2.0). Con le 0.x può cambiare tutto.

Le versioni sono **per componente** (host, engine, ogni server): ciascuno arriva alla 1.0 quando
supera i gate. Il progetto va a `v1.0.0` quando sono 1.0 l'host, l'engine e i server del set di base.

Stato al 2026-12-14 (progetto `v0.2.0`, tutti i componenti 0.1.0).

## Interfaccia pubblica (cosa si impegna a restare stabile)

- **Tool dei server**: nome, parametri (nomi, tipi, obbligatori) e forma dei risultati.
- **Configurazione**: formato di `servers.json` (`command`, `args`, `env`, `cwd`, `enabled`,
  `tools`, `output`, `actions`), `engine/models.yaml`, convenzioni di `prompts/`
  (`<modello>.md`, `default.md`, `<prompt>.guard.yaml`).
- **Variabili d'ambiente**: `LLM_*`, `HOST_*`, `MLX_*`, quelle dei server (`FILE_ROOTS`,
  `TOKENIZER_MODEL`, `CONTEXT_TOKENS`, `MEMORIA_DB`, ...).
- **Comandi**: `start.sh`, `stop.sh`, `env.sh`, `engine.sh`, comandi `/…` del terminale, API web `/api/...`.

Tutto il resto (moduli interni, nomi di funzioni, struttura delle cartelle dei sorgenti) resta libero.
Cambiare il testo delle descrizioni dei tool non rompe il contratto; cambiarne il significato sì.

## Gate obbligatori

### 1. Contratto scritto
- [ ] Sezione del README che elenca l'interfaccia pubblica (sopra) e dice che il resto è interno.
- [ ] Per ogni server: tabella dei tool con parametri e campi del risultato.

### 2. Periodo di stabilità
- [ ] Uso reale per almeno 3–4 settimane senza rinominare o togliere tool, parametri, campi,
      variabili o comandi. Ogni cambiamento incompatibile fa ripartire il periodo.
- [ ] Una versione candidata (`X.Y.Z-rc.1`) usata per l'ultima settimana prima della 1.0.

### 3. Test
- [ ] Ogni componente ha test e sono verdi (`.venv/bin/python -m pytest -q`).
      Oggi: `meteo-srv` non ha test.
- [ ] Ogni tool ha almeno un test del caso normale e uno d'errore via `Client` in memoria
      (l'errore deve arrivare con il suo messaggio, come `ToolError`).
- [ ] Almeno un test d'integrazione host ↔ server **via stdio vero** (avvio dal `servers.json`,
      percorsi relativi, venv del server). Oggi l'host ha solo test unitari.

### 4. Lint e tipi
- [ ] `ruff check` e `ruff format --check` puliti in ogni componente. Oggi: configurazione presente
      solo nell'host e ruff non installato in nessun venv.
- [ ] `mypy` (strict dove possibile) pulito sulle interfacce pubbliche. Oggi: non configurato.
- [ ] `ruff` e `mypy` in ogni `requirements-dev.txt`, configurazione in ogni `pyproject.toml`.

### 5. Installazione riproducibile
- [ ] Da un clone pulito, seguendo solo il README, partono engine, host e ogni server del set di base.
- [ ] Dipendenze dirette con limiti di versione sensati (`mcp>=2,<3` già fatto,
      `mlx-openai-server==1.8.1` fissato); niente dipendenze usate e non dichiarate.
- [ ] Server di terzi (`mcp-legal-it`, `markitdown`) documentati come facoltativi: assenti o
      disattivati, l'host parte lo stesso.

### 6. Sicurezza e robustezza
- [ ] I tool che scrivono o leggono il disco lavorano solo dentro le cartelle permesse
      (`FILE_ROOTS`), symlink compresi; quelli che scrivono hanno l'anteprima di default.
- [ ] Nessun dato personale né segreto nel repo (prompt personali, DB della memoria, `.env`).
- [ ] Messaggi chiari quando l'engine è spento, un server non parte o cade, `servers.json` è sbagliato.

### 7. Prova con il modello
- [ ] Per ogni server un insieme fisso di domande (sul modello di `misura_guardia.py`) che misura se
      il modello di default sceglie il tool giusto con argomenti validi.
- [ ] Soglia di successo decisa prima (es. ≥ 90% con Qwen3-8B, ≥ 80% con Qwen3-4B) e rispettata.
- [ ] Peso nel contesto delle definizioni dei tool misurato e scritto (oggi in `CLAUDE.md`).

## Gate consigliati

### 8. Storia delle versioni
- [ ] `CHANGELOG.md` (per componente o unico con sezioni) a partire dalla prima 1.0.
- [ ] Regola di deprecazione: un nome vecchio resta accettato per almeno una versione minore, con
      un avviso nel log, prima di sparire nella maggiore successiva.

### 9. CI
- [ ] GitHub Actions che a ogni PR verso `main` esegue test e lint di ogni componente toccato.
      Oggi: nessuna CI (`main` però accetta già solo PR).

### 10. Licenza
- [ ] `LICENSE` nella root, se il repo è o diventerà condiviso. Oggi assente.

## Ordine proposto

| Componente | Quando | Gate mancanti principali |
|---|---|---|
| `datetime-srv` | per primo | lint/tipi, prova con il modello |
| `meteo-srv` | per primo | test, lint/tipi, prova con il modello |
| `memoria-srv` | presto | lint/tipi, prova con il modello |
| `filescan-srv`, `filemanager-srv` | dopo qualche settimana d'uso | periodo di stabilità, lint/tipi |
| `engine` | quando il set di modelli è deciso | installazione riproducibile |
| host | per ultimo | contratto scritto, integrazione stdio, lint/tipi |
| progetto `v1.0.0` | host + engine + server di base a 1.0 | CHANGELOG, CI, LICENSE |

## Prima di ogni 1.0

1. Tutti i gate obbligatori del componente spuntati.
2. `__version__` / `__about__.py` / `engine/VERSION` a `1.0.0` in un commit dedicato.
3. Tag `<componente>-v1.0.0` (ed eventualmente `v1.0.0` di progetto) sull'ultimo commit del branch,
   push del branch con `--follow-tags`, PR verso `main` unita con «Create a merge commit»
   (squash e rebase lascerebbero i tag fuori dalla storia di `main`).
