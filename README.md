# MCPLab

![versione](https://img.shields.io/github/v/tag/boxcode77/mcplab?sort=semver&filter=v*&label=versione&color=brightgreen)

![host](https://img.shields.io/github/v/tag/boxcode77/mcplab?sort=semver&filter=host-v*&label=&color=informational)
![engine](https://img.shields.io/github/v/tag/boxcode77/mcplab?sort=semver&filter=engine-v*&label=&color=informational)
![datetime-srv](https://img.shields.io/github/v/tag/boxcode77/mcplab?sort=semver&filter=datetime-srv-v*&label=&color=informational)
![meteo-srv](https://img.shields.io/github/v/tag/boxcode77/mcplab?sort=semver&filter=meteo-srv-v*&label=&color=informational)
![memoria-srv](https://img.shields.io/github/v/tag/boxcode77/mcplab?sort=semver&filter=memoria-srv-v*&label=&color=informational)
![filescan-srv](https://img.shields.io/github/v/tag/boxcode77/mcplab?sort=semver&filter=filescan-srv-v*&label=&color=informational)
![filemanager-srv](https://img.shields.io/github/v/tag/boxcode77/mcplab?sort=semver&filter=filemanager-srv-v*&label=&color=informational)
![entita-srv](https://img.shields.io/github/v/tag/boxcode77/mcplab?sort=semver&filter=entita-srv-v*&label=&color=informational)

![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-000000?logo=apple)
![MLX](https://img.shields.io/badge/MLX-local%20inference-blue)
![mlx-openai-server](https://img.shields.io/badge/mlx--openai--server-1.8.1-green)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-models-yellow?logo=huggingface)
![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-SDK%20v2-purple)

Laboratorio per creare e provare **server MCP** con **modelli locali**: un motore d'inferenza,
un host MCP leggero fatto in casa e una cartella di server.

Lo scopo è tenere nel contesto del modello **solo ciò che serve**. I modelli locali hanno contesti
piccoli, e host generici li riempiono in fretta con system prompt lunghi e decine di tool.

I server MCP possono essere scritti in **qualsiasi linguaggio**. L'unico requisito è il trasporto
**stdio**: l'host avvia il server come processo e comunica con lui su stdin/stdout.

Il progetto è pensato per **macOS su Apple Silicon** e usa il motore d'inferenza **MLX**.

## Caratteristiche principali

### Engine (`engine/`)
- **mlx-openai-server** (1.8.1) espone un'API compatibile con OpenAI sulla **porta 8000** e fa
  girare i modelli MLX in locale.
- I modelli sono elencati in `models.yaml` (oggi famiglia Qwen3, quantizzati a 4 bit).
- I modelli vengono caricati **alla prima richiesta**, uno alla volta in memoria, e scaricati
  dalla cache di Hugging Face.
- `fix_chat_template.py` e `templates/` correggono i chat template perché accettino messaggi
  dell'assistente senza `content` (solo chiamate a tool). Per ogni modello c'è l'originale
  (`.original.jinja`) e la versione corretta (`.fixed.jinja`).

### Host (`hosts/python/`)
- **Due interfacce**:
  - un **terminale**, interattivo o per una sola domanda;
  - un **server web** sulla **porta 8001** con due schede: **Tool**, per provare i tool a mano, e
    **Chat**, per dialogare con il modello in streaming.
- **Ciclo agente**: modello → tool → modello, con più passi per domanda.
- **Gestione dei tool**:
  - si sceglie quali tool sono **attivi**, cioè visibili al modello;
  - per ogni tool si sceglie il modo d'uscita: `modello`, `video` (solo a schermo) o `estratto`
    (al modello solo l'inizio del risultato);
  - un tool spento per il modello resta comunque utilizzabile dall'utente.
- **System prompt** da file nella cartella `prompts/`: uno per modello, oppure `default.md`.
- **Guardrail** configurabile (`prompts/<prompt>.guard.yaml`) e attivabile o disattivabile:
  - un messaggio **offensivo** blocca la chat;
  - **troppe domande fuori tema** o **troppi messaggi** fanno rispondere con un testo fisso, senza
    chiamare il modello;
  - lo sblocco è un pulsante o un comando.
- **Contesto sotto controllo**:
  - una barra mostra i token usati rispetto al massimo del modello;
  - il **riassunto** della conversazione si fa a mano oppure parte da solo al 90%;
  - data e ora vanno in coda al messaggio, per non invalidare la cache del prefisso.
- **Memoria**: «Memorizza» salva risultati, risposte e note; «Cerca» allega i passaggi trovati alla
  domanda successiva.
- **Ragionamento** (*thinking mode*) attivabile o disattivabile, per i modelli che lo supportano.
- **Salvataggio della configurazione**: tool attivi e modi d'uscita vengono scritti in
  `servers.json`.

### Server MCP (`mcp-servers/`)
- Una cartella per server, ognuna con il proprio ambiente.
- Quali server sono collegati e quali tool sono attivi lo decide `servers.json` dell'host.
- I server scritti da altri possono essere clonati qui dentro: restano fuori dal repository
  (`.gitignore`) e si aggiornano con il loro git.
- **File** (lavorano solo nelle cartelle di `FILE_ROOTS`, separate da `:`, impostate in `servers.json`):
  - `filescan-srv` legge senza modificare: `leggi_documento` (testo, PDF e Word; se è
    lungo, un pezzo per volta), `grep` (righe che contengono un testo, anche nelle
    sottocartelle), `regex` (corrispondenze e gruppi di un'espressione regolare), `token_info`
    (righe, parole e token contati con il tokenizer del modello, preso dalla cache di Hugging Face);
  - `filemanager-srv` può scrivere: `inventario_per_tipo` (file di una cartella contati per tipo) e
    `copia_per_tipo` (copia i file di un tipo, cercati anche nelle sottocartelle, in un'unica
    cartella; nomi uguali prendono il nome della cartella, niente viene sovrascritto; senza
    `esegui=true` mostra solo cosa farebbe);
  - `entita-srv` estrae le entità da un documento (testo, PDF e Word) con `estrai_entita`: persone,
    società, enti, indirizzi, luoghi, date, importi, norme, numeri di atti e telefoni con un modello
    [GLiNER2 per l'italiano](https://huggingface.co/19Peppe95/gliner2-base-ita-v2) in MLX; codici
    fiscali, partite IVA, IBAN ed email con espressioni regolari e verifica delle cifre di controllo.
    Non legge le scansioni. Va preparato una volta (vedi [Installazione](#installazione)).

## Requisiti

- Mac con Apple Silicon (provato su M1, 16 GB).
- Python 3.12 o successivo.
- Spazio su disco per i modelli, scaricati nella cache di Hugging Face (`~/.cache/huggingface`).

## Installazione

Ogni progetto ha il **proprio `.venv`**: nella root non ce n'è nessuno.

```bash
# engine
cd engine
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd ..

# host
cd hosts/python
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/pip install -r requirements-dev.txt   # facoltativo: test
cd ../..

# ogni server MCP (esempio)
cd mcp-servers/meteo-srv
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd ../..
```

`entita-srv` usa un modello suo, da scaricare (1,2 GB) e convertire in MLX a 16 bit (600 MB, in
`mcp-servers/entita-srv/models/`). Poi lavora senza rete:

```bash
cd mcp-servers/entita-srv
.venv/bin/hf download 19Peppe95/gliner2-base-ita-v2 config.json encoder_config/config.json \
  model.safetensors tokenizer.json tokenizer_config.json
.venv/bin/python modello.py
cd ../..
```

I server elencati in `hosts/python/servers.json` che non sono presenti nella cartella (per esempio
i cloni di terzi) vanno installati a parte, oppure disattivati con `"enabled": false`.

## Avvio

```bash
./start.sh                    # engine (se spento) + host interattivo nel terminale
./start.sh "Che ore sono?"    # una sola domanda
./start.sh --web              # engine + interfaccia web su http://127.0.0.1:8001
NO_ENGINE=1 ./start.sh --web  # solo la prova dei tool, senza engine
./stop.sh                     # ferma l'engine (l'host si chiude con Ctrl-C)
engine/engine.sh version      # versione dell'engine e di mlx-openai-server
```

All'avvio il terminale mostra i comandi disponibili (`/tools`, `/attiva`, `/call`, `/riassumi`,
`/guardia`, `/reset`, `/esci`, …).

## Configurazione

| Cosa | Dove |
|---|---|
| Modelli, contesto, parser | `engine/models.yaml` |
| Modello predefinito, porte, URL | `env.sh` |
| Server, tool attivi, modi d'uscita, azioni | `hosts/python/servers.json` |
| System prompt | `hosts/python/prompts/<nome-modello>.md` oppure `default.md` |
| Regole del guardrail | `hosts/python/prompts/<prompt>.guard.yaml` (senza file, nessun controllo) |

Variabili d'ambiente principali dell'host:

| Variabile | Uso |
|---|---|
| `LLM_BASE_URL` | URL dell'engine |
| `LLM_MODEL` | modello predefinito |
| `HOST_SERVERS` | percorso di `servers.json` |
| `HOST_WEB_PORT` | porta dell'interfaccia web (default 8001) |
| `HOST_PROMPTS_DIR` | cartella dei prompt |
| `LLM_MODELS_FILE` | percorso di `models.yaml` |
| `HOST_GUARD=0` | spegne il guardrail ovunque |
| `HOST_SHOW_REASONING=1` | nel terminale, ragionamento attivo e mostrato a video |

## Aggiungere un server MCP

1. Crea `mcp-servers/<nome>/` con il server e il suo `.venv`. Il server deve parlare via **stdio**
   e scrivere i log solo su stderr, perché stdout è riservato al protocollo.
   Dichiara la versione: `__version__ = "0.1.0"` e `MCPServer("nome", version=__version__)`.
2. Aggiungilo in `hosts/python/servers.json`:

   ```json
   "nome": {
     "command": "../../mcp-servers/nome/.venv/bin/python",
     "args": ["../../mcp-servers/nome/server.py"],
     "enabled": true
   }
   ```

   I percorsi relativi valgono rispetto a `servers.json`. Il campo facoltativo `"tools"` è l'elenco
   dei tool attivi (se manca, sono attivi tutti); `"output"` imposta il modo d'uscita per tool;
   `"descriptions"` sostituisce la descrizione di un tool (utile per i server di terzi).
3. Ricarica con `/ricarica` (terminale) o con «Ricarica servers.json» (scheda Tool), poi prova i tool a mano prima di darli
   al modello.

> Ogni tool attivo aggiunge al contesto del modello la propria definizione (~300–1200 token).
> Conviene tenere attivi solo i tool che servono.

Il modello sceglie un tool solo dalla sua descrizione: dev'essere chiara su **quando** usarlo e su quale
usare negli altri casi. Per misurare l'effetto di una modifica (engine acceso, dalla cartella
`hosts/python`): `.venv/bin/python scripts/misura_scelta_tool.py scripts/prova-scelta-tool.yaml`.

## Versioni

Ogni componente ha una versione propria e indipendente ([SemVer](https://semver.org/lang/it/):
MAGGIORE.MINORE.CORREZIONE). Sotto la 1.0 il progetto è un prototipo e le modifiche incompatibili
sono ammesse.

| Componente | Dove sta la versione | Dove si vede |
|---|---|---|
| host | `hosts/python/src/mcp_host/__about__.py` (`__version__`, letta anche da `pyproject.toml`) | all'avvio (`[host] mcp-host 0.1.0`) e nell'intestazione della pagina web |
| server MCP | `__version__` in testa allo script, passata a `MCPServer(nome, version=__version__)` | accanto al nome del server, all'avvio e nella scheda Tool (la dichiara il server nella stretta di mano MCP) |
| engine | `engine/VERSION` (script, `models.yaml`, template) | `engine/engine.sh version`, con la versione di mlx-openai-server |

- Si alza la versione **solo del componente cambiato**. Per un server, cambiare nomi o parametri
  dei tool è una modifica incompatibile.
- Tag git per componente: `host-v0.1.0`, `engine-v0.1.0`, `meteo-srv-v0.1.0`, …
- Tag del progetto: `vX.Y.Z` (senza prefisso), sul commit di un insieme di componenti che funziona;
  il messaggio elenca le versioni dei componenti. Si alza del livello più alto fra le modifiche
  dei componenti inclusi.
- I badge in cima a questa pagina leggono da GitHub l'ultimo tag di ogni serie: dopo una nuova
  versione serve il tag e il push con `--follow-tags`.

## Test

```bash
cd hosts/python && .venv/bin/python -m pytest -q
cd mcp-servers/<server> && .venv/bin/python -m pytest -q   # per i server che hanno test
```

## Struttura del progetto

```
.
├── start.sh, stop.sh, env.sh    avvio, arresto, variabili e comandi engine/host
├── engine/
│   ├── engine.sh                start | stop | status | logs | version
│   ├── VERSION                  versione dell'engine
│   ├── models.yaml              modelli serviti dall'engine
│   ├── fix_chat_template.py
│   └── templates/               chat template originali e corretti
├── hosts/
│   └── python/
│       ├── servers.json         server MCP, tool attivi, modi d'uscita, azioni
│       ├── prompts/             system prompt e regole del guardrail
│       ├── scripts/             misure (es. guardrail)
│       ├── src/mcp_host/        pacchetto dell'host (terminale, agente, guardrail, web/)
│       └── tests/
└── mcp-servers/
    └── <nome>-srv/              un server per cartella, ognuno con il proprio .venv
```
