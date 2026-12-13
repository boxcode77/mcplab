"""Interfaccia da terminale: domanda singola o sessione interattiva con comandi."""

import asyncio
import json
from dataclasses import dataclass, field
from enum import Enum

from openai import AsyncOpenAI

from mcp_host.agent import (
    ChatOptions,
    DoneEvent,
    DoneReason,
    Event,
    EventKind,
    TextEvent,
    ToolEndEvent,
    ToolStartEvent,
    UsageEvent,
    agent_loop,
    baseline_tokens,
    new_conversation,
    size_label,
)
from mcp_host.actions import ActionStatus, check_actions, looks_empty, run_action, search_attachment
from mcp_host.clock import user_message
from mcp_host.compact import compact, needs_compaction
from mcp_host.guard import BanState, GuardState, LlmClassifier, Review, gate, load_policy, review, status
from mcp_host.config import (
    BASE_URL,
    COMPACT_KEEP_TURNS,
    CONTEXT_ALERT,
    CONTEXT_WARN,
    MODEL,
    PREVIEW_CHARS,
    SERVERS_FILE,
    SHOW_REASONING,
    TOOLS_ALL,
    ActionField,
    ActionName,
    ConfigError,
    OutputMode,
    load_context_limits,
    load_system_prompt,
)
from mcp_host.persist import save_servers
from mcp_host.registry import ServerPool, ToolInfo, ToolRegistry, call_tool


class Cmd(str, Enum):
    EXIT = "/esci"
    RESET = "/reset"
    TOOLS = "/tools"
    ON = "/attiva"
    OFF = "/disattiva"
    OUTPUT = "/output"
    INFO = "/info"
    CALL = "/call"
    SAVE = "/salva"
    RELOAD = "/ricarica"
    COMPACT = "/riassumi"
    MEMORIZE = "/memorizza"
    SEARCH = "/ricerca"
    DISCARD = "/scarta"
    GUARD = "/guardia"
    UNBAN = "/sblocca"


HELP = (
    f"[host] pronto. Comandi: {Cmd.TOOLS.value} [testo | {TOOLS_ALL}] (elenco tool), "
    f"{Cmd.ON.value} / {Cmd.OFF.value} nome (accende/spegne un tool), "
    f"{Cmd.OUTPUT.value} [nome modo] (dove va il risultato: modello, video, estratto), "
    f"{Cmd.INFO.value} nome (parametri), {Cmd.CALL.value} nome {{json}} (chiama senza modello), "
    f"{Cmd.SAVE.value} (scrive attivi e uscite in servers.json), "
    f"{Cmd.RELOAD.value} (rilegge servers.json e ricollega i server), "
    f"{Cmd.COMPACT.value} (riassume la conversazione tenendo intere le ultime {COMPACT_KEEP_TURNS} richieste; "
    f"parte da solo quando il contesto è quasi pieno), "
    f"{Cmd.MEMORIZE.value} [testo] (salva in memoria il testo, o l'ultimo risultato di un tool / l'ultima risposta), "
    f"{Cmd.SEARCH.value} testo (cerca in memoria e allega i risultati alla prossima domanda; "
    f"{Cmd.DISCARD.value} li toglie), "
    f"{Cmd.GUARD.value} [on | off] (controllo sull'input: stato, accende, spegne), "
    f"{Cmd.UNBAN.value} (toglie ban e limiti del controllo), "
    f"{Cmd.RESET.value} (nuova conversazione), {Cmd.EXIT.value} (o Ctrl+D)."
)


@dataclass(frozen=True)
class Memorable:
    """Testo che /memorizza senza argomenti salverebbe, con i suoi dati."""

    text: str
    source: str


NOTE_SOURCE = "nota"
ANSWER_SOURCE = "risposta del modello"


def active_summary(registry: ToolRegistry) -> str:
    return (
        f"attivi {len(registry.active_tools())}/{len(registry.tools)} "
        f"(~{registry.active_tokens()} token nel prompt)"
    )


def unique_tool(registry: ToolRegistry, ref: str) -> ToolInfo | None:
    """Un solo tool (attivo o no) per nome o nome qualificato; altrimenti stampa perché."""
    matches = registry.lookup(ref)
    if len(matches) == 1:
        return matches[0]
    if not matches:
        print(f"[host] {ref}: tool inesistente (cercalo con {Cmd.TOOLS.value} <testo>).")
    else:
        names = ", ".join(t.qualified for t in matches)
        print(f"[host] {ref}: nome ambiguo, specifica il server ({names}).")
    return None


def print_tools(registry: ToolRegistry, query: str) -> None:
    """/tools            tool attivi (quelli passati al modello)
    /tools <testo>     cerca fra tutti i tool, per nome o descrizione
    /tools *           tutti i tool di tutti i server"""
    if not query:
        shown = registry.active_tools()
    elif query == TOOLS_ALL:
        shown = registry.tools
    else:
        q = query.lower()
        shown = [t for t in registry.tools if q in t.name.lower() or q in t.summary.lower()]
    for t in shown:
        mark = "✓" if t.active else " "
        mode = "" if t.output is OutputMode.MODELLO else f"  [{t.output.value}]"
        print(f" {mark} {t.qualified}  (~{t.tokens} tok){mode}\n      {t.summary[:110]}")
    print(f"[host] mostrati {len(shown)}; {active_summary(registry)}. ✓ = attivo")


def toggle_tools(registry: ToolRegistry, refs: list[str], active: bool) -> None:
    """/attiva nome [nome ...]      /disattiva nome [nome ...]   (/disattiva * = tutti)
    Il nome può essere qualificato con il server: legal-it/cite_law."""
    verb = Cmd.ON if active else Cmd.OFF
    if not refs:
        print(f"[host] uso: {verb.value} nome [nome ...]   (nomi da {Cmd.TOOLS.value} <testo>)")
        return
    if not active and refs == [TOOLS_ALL]:
        refs = [t.qualified for t in registry.active_tools()]
    for ref in refs:
        if (tool := unique_tool(registry, ref)) is not None:
            print(f"[host] {_toggle_one(registry, tool, active)}")
    print(f"[host] {active_summary(registry)}")


def _toggle_one(registry: ToolRegistry, tool: ToolInfo, active: bool) -> str:
    if tool.active == active:
        return f"{tool.qualified}: già {'attivo' if active else 'disattivato'}."
    if error := registry.set_active(tool, active):
        return f"{tool.qualified}: {error}."
    return f"{tool.qualified}: {'attivato' if active else 'disattivato'} (~{tool.tokens} tok)."


def set_output(registry: ToolRegistry, args: list[str]) -> None:
    """/output                 modo di uscita dei tool attivi
    /output nome modo        modello | video | estratto"""
    modes = " | ".join(m.value for m in OutputMode)
    if not args:
        for t in registry.active_tools():
            print(f"   {t.qualified}: {t.output.value}")
        return
    if len(args) != 2:
        print(f"[host] uso: {Cmd.OUTPUT.value} nome {modes}")
        return
    ref, value = args
    if (tool := unique_tool(registry, ref)) is None:
        return
    try:
        tool.output = OutputMode(value)
    except ValueError:
        print(f"[host] modo '{value}' non valido: {modes}")
        return
    print(f"[host] {tool.qualified}: uscita {value}.")


def print_info(registry: ToolRegistry, args: list[str]) -> None:
    """/info nome   descrizione completa e parametri, cioè quello che vede il modello."""
    if len(args) != 1:
        print(f"[host] uso: {Cmd.INFO.value} nome")
        return
    if (tool := unique_tool(registry, args[0])) is None:
        return
    state = "attivo" if tool.active else "non attivo"
    print(f"\n{tool.qualified}  ({state}, uscita {tool.output.value}, ~{tool.tokens} tok)\n")
    print(tool.description.strip())
    schema = tool.parameters
    required = set(schema.get("required", []))
    print("\nParametri (* = obbligatorio):" if schema.get("properties") else "\nNessun parametro.")
    for name, prop in schema.get("properties", {}).items():
        print(f"  {name}{'*' if name in required else ''}  {_describe_type(prop)}")
        if desc := " ".join(prop.get("description", "").split()):
            print(f"      {desc}")


def _describe_type(prop: dict) -> str:
    """Tipo leggibile di una proprietà JSON Schema: tipo, valori ammessi, default."""
    if "enum" in prop:
        kind = " | ".join(json.dumps(v, ensure_ascii=False) for v in prop["enum"])
    elif "anyOf" in prop:
        kind = " | ".join(p.get("type", "?") for p in prop["anyOf"])
    else:
        kind = prop.get("type", "?")
    default = f", default {json.dumps(prop['default'], ensure_ascii=False)}" if "default" in prop else ""
    return f"({kind}{default})"


async def call_tool_directly(registry: ToolRegistry, line: str) -> Memorable | None:
    """/call nome {"param": valore, ...}
    Chiama il tool senza passare dal modello: risultato a video, niente in cronologia.
    Funziona anche con i tool non attivi. Restituisce il risultato per /memorizza."""
    _, _, rest = line.partition(" ")
    ref, _, raw_args = rest.strip().partition(" ")
    if not ref:
        print(f'[host] uso: {Cmd.CALL.value} nome {{"param": valore}}   (parametri da {Cmd.INFO.value} nome)')
        return
    if (tool := unique_tool(registry, ref)) is None:
        return
    try:
        args = json.loads(raw_args) if raw_args.strip() else {}
    except json.JSONDecodeError as e:
        print(f"[host] argomenti non validi, serve un oggetto JSON: {e}")
        return
    if not isinstance(args, dict):
        print('[host] argomenti non validi, serve un oggetto JSON: {"param": valore}')
        return
    result = await call_tool(tool, args)
    print(f"\n[risultato {tool.name} — {len(result.text)} caratteri, {result.elapsed_s:.1f} s]")
    print(f"{result.text}\n[fine risultato]")
    if result.is_error:
        return None
    return Memorable(result.text, f"{tool.qualified} {json.dumps(args, ensure_ascii=False)}")


def save(registry: ToolRegistry) -> None:
    """/salva   scrive in servers.json i tool attivi e i modi di uscita correnti."""
    report = save_servers(registry)
    if report.changed:
        print(f"[host] salvato in {report.path} (copia precedente: {report.backup.name}).")
    else:
        print(f"[host] {report.path.name} è già aggiornato, niente da salvare.")


async def reload(pool: ServerPool) -> None:
    """/ricarica   rilegge servers.json e ricollega i server (le modifiche non salvate si perdono)."""
    print("[host] ricarico servers.json…")
    try:
        await pool.reload()
    except ConfigError as e:
        print(f"[host] ricarica annullata, server invariati: {e}")
        return
    print(f"[host] ricaricato: {active_summary(pool.registry)}")
    report_actions(pool)


def report_actions(pool: ServerPool) -> None:
    """Avvisa delle azioni di servers.json che non si possono usare, e perché."""
    for status in check_actions(pool.actions, pool.registry).values():
        if not status.ready:
            print(f"[host] azione {status.config.name.value} non disponibile: {status.problem}")


async def handle_tool_command(pool: ServerPool, line: str) -> bool:
    """Esegue i comandi sui tool; False se la riga non è uno di questi."""
    command, *rest = line.split()
    registry = pool.registry
    if command == Cmd.INFO:  # /call è gestito con la sessione: il risultato si può memorizzare
        print_info(registry, rest)
    elif command == Cmd.TOOLS:
        print_tools(registry, " ".join(rest))
    elif command in (Cmd.ON, Cmd.OFF):
        toggle_tools(registry, rest, active=command == Cmd.ON)
    elif command == Cmd.OUTPUT:
        set_output(registry, rest)
    elif command == Cmd.SAVE:
        save(registry)
    elif command == Cmd.RELOAD:
        await reload(pool)
    else:
        return False
    return True
CONTEXT_BAR_WIDTH = 20


def context_bar(used: int, limit: int, width: int = CONTEXT_BAR_WIDTH) -> str:
    """Es. «[██████░░░░░░░░░░░░░░] 4.915/16.384 token (30%)», con ⚠ oltre le soglie."""
    fraction = used / limit
    filled = min(width, round(fraction * width))
    alert = " ⚠ quasi pieno, /reset per ripartire" if fraction >= CONTEXT_ALERT else (
        " ⚠" if fraction >= CONTEXT_WARN else "")
    numbers = f"{used:,}/{limit:,}".replace(",", ".")
    return f"[{'█' * filled}{'░' * (width - filled)}] {numbers} token ({fraction:.0%}){alert}"


class TerminalPrinter:
    """Mostra gli eventi dell'agente: risposta in streaming, tool e statistiche."""

    def __init__(self, context_limit: int) -> None:
        self.section: EventKind | None = None  # che cosa si sta stampando in streaming
        self.context_limit = context_limit
        self.last_context: int | None = None  # contesto dopo l'ultimo passo, per il riassunto automatico
        self.answer = ""  # risposta del passo corrente
        self.tool_args: dict[str, object] = {}  # argomenti per call_id, per la fonte di /memorizza
        self.last_tool: Memorable | None = None  # ultimo risultato completo di un tool riuscito

    @property
    def memorable(self) -> Memorable | None:
        """Per /memorizza: l'ultimo risultato di un tool, altrimenti la risposta."""
        if self.last_tool:
            return self.last_tool
        return Memorable(self.answer.strip(), ANSWER_SOURCE) if self.answer.strip() else None

    def __call__(self, event: Event) -> None:
        if isinstance(event, TextEvent):
            if event.kind is EventKind.CONTENT:
                self.answer += event.text
            self._text(event)
            return
        self._close_section()
        if event.kind is EventKind.STEP:
            self.answer = ""
        if isinstance(event, ToolStartEvent):
            self.tool_args[event.call_id] = event.arguments
            print(f"[host] tools/call {event.name}({event.arguments})")
        elif isinstance(event, ToolEndEvent):
            if not event.is_error:
                args = json.dumps(self.tool_args.get(event.call_id, {}), ensure_ascii=False)
                self.last_tool = Memorable(event.text, f"{event.name} {args}")
            self._tool_result(event)
        elif isinstance(event, UsageEvent):
            self._usage(event)
        elif isinstance(event, DoneEvent) and event.reason is DoneReason.STEP_LIMIT:
            print("[host] limite di passi raggiunto senza risposta finale.")

    def _text(self, event: TextEvent) -> None:
        if event.kind is EventKind.REASONING and not SHOW_REASONING:
            return
        if self.section is not event.kind:
            self._close_section()
            label = "ragionamento" if event.kind is EventKind.REASONING else "risposta"
            print(f"[{label}]")
            self.section = event.kind
            text = event.text.lstrip()
        else:
            text = event.text
        print(text, end="", flush=True)

    def _close_section(self) -> None:
        if self.section is not None:
            print()
            self.section = None

    @staticmethod
    def _tool_result(event: ToolEndEvent) -> None:
        text = event.text
        if event.mode is OutputMode.MODELLO:
            preview = text if len(text) <= PREVIEW_CHARS else f"{text[:PREVIEW_CHARS]}… [{size_label(text)}]"
            print(f"[host] risultato: {preview}")
        else:
            print(f"\n[risultato {event.name} — {size_label(text)}]\n{text}\n[fine risultato]")

    def _usage(self, event: UsageEvent) -> None:
        self.last_context = event.context_tokens
        speed = f", {event.tokens_per_s:.1f} tok/s" if event.tokens_per_s else ""
        used = "n.d." if event.context_tokens is None else context_bar(event.context_tokens, self.context_limit)
        print(f"[host] contesto {used} · generati {event.completion_tokens}{speed}")

    def finish(self) -> None:
        self._close_section()


async def answer(
    llm: AsyncOpenAI, messages: list[dict], registry: ToolRegistry, context_limit: int
) -> TerminalPrinter:
    """Risponde all'ultima domanda; il printer tiene contesto occupato e ultimo testo utile."""
    printer = TerminalPrinter(context_limit)
    try:
        async for event in agent_loop(llm, messages, registry, ChatOptions(thinking=SHOW_REASONING)):
            printer(event)
    finally:
        printer.finish()
    return printer


def ready_action(pool: ServerPool, name: ActionName) -> ActionStatus | None:
    """L'azione se si può usare; altrimenti stampa il motivo e restituisce None."""
    status = check_actions(pool.actions, pool.registry).get(name)
    if status is not None and status.ready:
        return status
    reason = status.problem if status else f'manca la voce "{name.value}" in "actions" di servers.json'
    print(f"[host] azione {name.value} non disponibile: {reason}")
    return None


async def memorize(pool: ServerPool, line: str, last: Memorable | None, question: str) -> None:
    """/memorizza testo (nota) oppure /memorizza (ultimo risultato di un tool o ultima risposta)."""
    if (status := ready_action(pool, ActionName.MEMORIZE)) is None:
        return
    note = line.removeprefix(Cmd.MEMORIZE.value).strip()
    item = Memorable(note, NOTE_SOURCE) if note else last
    if item is None:
        print("[host] niente da memorizzare: scrivi il testo dopo il comando, o fai prima una domanda.")
        return
    fields = {ActionField.SOURCE: item.source, ActionField.QUESTION: "" if note else question}
    result = await run_action(status, item.text, fields)
    print(f"[host] memorizza ({len(item.text)} caratteri, fonte: {item.source[:80]}): {result.text}")


async def search_memory(pool: ServerPool, line: str) -> str | None:
    """/ricerca testo: mostra i risultati e li restituisce come allegato (None se non ce ne sono)."""
    query = line.removeprefix(Cmd.SEARCH.value).strip()
    if not query:
        print(f"[host] uso: {Cmd.SEARCH.value} testo da cercare")
        return None
    if (status := ready_action(pool, ActionName.SEARCH)) is None:
        return None
    result = await run_action(status, query, {})
    print(f"\n[ricerca «{query}» — {size_label(result.text)}, {result.elapsed_s:.1f} s]\n{result.text}\n[fine ricerca]")
    if result.is_error or looks_empty(result.text):
        print("[host] nessun risultato da allegare.")
        return None
    attachment = search_attachment(query, result.text)
    print(f"[host] risultati allegati alla prossima domanda ({size_label(attachment)}); {Cmd.DISCARD.value} per toglierli.")
    return attachment


async def summarize_conversation(
    llm: AsyncOpenAI, messages: list[dict], registry: ToolRegistry, context_limit: int
) -> None:
    """/riassumi (o automatico): la cronologia resta com'era se qualcosa va storto."""
    print("[host] riassumo la conversazione…")
    try:
        result = await compact(llm, messages, registry, ChatOptions(thinking=False))
    except Exception as e:  # CompactError, ma anche engine spento o errore di rete
        print(f"[host] riassunto non riuscito, conversazione invariata: {e}")
        return
    if result is None:
        print(f"[host] niente da riassumere: la conversazione ha al massimo {COMPACT_KEEP_TURNS} richieste.")
        return
    print(f"[riassunto]\n{result.summary}\n[fine riassunto]")
    bar = context_bar(result.estimated_tokens, context_limit)
    print(
        f"[host] richieste riassunte: {result.summarized_turns}, tenute intere: {result.kept_turns} "
        f"({result.elapsed_s:.1f} s) · contesto ~{bar} (stima)"
    )
    if needs_compaction(result.estimated_tokens, context_limit):
        print("[host] le ultime richieste da sole riempiono quasi il contesto: valuta /reset.")


async def read_question() -> str | None:
    """Legge una domanda senza bloccare l'event loop (i server MCP restano attivi).
    Restituisce None su Ctrl+D."""
    try:
        return (await asyncio.to_thread(input, "\n> ")).strip()
    except EOFError:
        return None


def start_conversation(registry: ToolRegistry, context_limit: int, guard_on: bool = True) -> tuple[list[dict], GuardState]:
    """Rilegge system prompt e regole del controllo (le modifiche ai file valgono da qui)
    e mostra la stima iniziale."""
    prompt = load_system_prompt(MODEL)
    state = GuardState(load_policy(prompt.file), enabled=guard_on)
    bar = context_bar(baseline_tokens(registry, prompt), context_limit)
    print(f"[host] system prompt: {prompt.file} · contesto iniziale (stima: prompt + tool attivi) ~{bar}")
    if state.policy is not None:
        print(f"[guardia] regole caricate · {guard_summary(state, None)}")
    return new_conversation(prompt), state


def guard_summary(state: GuardState, ban: BanState | None) -> str:
    """Es. "attiva · fuori tema 1/2 · messaggi 3/20" (+ ban e modalità solo telefono)."""
    info = status(state, ban or BanState())
    if not info.policy:
        return "nessuna regola per questo prompt (file <prompt>.guard.yaml assente)"
    parts = ["attiva" if info.active else "spenta" if info.available else "spenta (HOST_GUARD=0)",
             f"fuori tema {info.off_topic}/{info.limits['fuori_tema']}",
             f"messaggi {info.messages}/{info.limits['messaggi']}"]  # fmt: skip
    if info.phone_only:
        parts.append("solo telefono")
    if info.banned:
        parts.append(f"BANNATO (per «{info.ban_message[:60]}»)")
    return " · ".join(parts)


@dataclass
class Session:
    """Stato della conversazione da terminale."""

    llm: AsyncOpenAI
    pool: ServerPool
    context_limit: int
    messages: list[dict]
    last: Memorable | None = None  # per /memorizza senza testo
    last_question: str = ""
    attachment: str | None = None  # risultati di /ricerca per la prossima domanda
    guard: GuardState = field(default_factory=GuardState)
    ban: BanState = field(default_factory=BanState)  # uno per tutto l'host: /reset non lo toglie

    def reset(self) -> None:
        print("[host] conversazione azzerata.")
        try:
            self.messages, self.guard = start_conversation(self.pool.registry, self.context_limit,
                                                           self.guard.enabled)  # fmt: skip
            self.attachment = None
        except ConfigError as e:  # file del prompt o delle regole non valido: si resta dove si era
            print(f"[host] {e}")


def guard_command(s: Session, line: str) -> None:
    """/guardia [on | off]   stato del controllo sull'input, o lo accende / spegne."""
    arg = line.removeprefix(Cmd.GUARD.value).strip()
    if arg in ("on", "off"):
        s.guard.enabled = arg == "on"
    elif arg:
        print(f"[host] uso: {Cmd.GUARD.value} [on | off]")
        return
    print(f"[guardia] {guard_summary(s.guard, s.ban)}")


def unban(s: Session) -> None:
    """/sblocca   toglie il ban e azzera i limiti della conversazione (per le prove)."""
    s.ban.unban()
    s.guard.reset()
    print(f"[guardia] sbloccato · {guard_summary(s.guard, s.ban)}")


def print_review(result: Review) -> None:
    line = (f"[guardia] {result.verdict.value} ({result.elapsed_s:.1f} s) · fuori tema "
            f"{result.off_topic}/{result.max_off_topic} · messaggi {result.messages}/{result.max_messages}")  # fmt: skip
    if result.error:
        line += f" · classificazione non riuscita, nessuna sanzione: {result.error}"
    print(line)
    if result.banned:
        print(f"[guardia] utente bannato: i prossimi messaggi non arrivano al modello ({Cmd.UNBAN.value} per sbloccare).")
    elif result.phone_only:
        print(f"[guardia] solo telefono: i prossimi messaggi ricevono il testo fisso ({Cmd.UNBAN.value} per sbloccare).")


def is_command(line: str, cmd: Cmd) -> bool:
    return line == cmd or line.startswith(f"{cmd.value} ")


async def handle_session_command(s: Session, line: str) -> bool:
    """Comandi che riguardano la conversazione; False se la riga non è uno di questi."""
    if line == Cmd.RESET:
        s.reset()
    elif line == Cmd.COMPACT:
        await summarize_conversation(s.llm, s.messages, s.pool.registry, s.context_limit)
    elif is_command(line, Cmd.MEMORIZE):
        await memorize(s.pool, line, s.last, s.last_question)
    elif is_command(line, Cmd.SEARCH):
        s.attachment = await search_memory(s.pool, line) or s.attachment
    elif line == Cmd.DISCARD:
        print("[host] allegato tolto." if s.attachment else "[host] nessun allegato da togliere.")
        s.attachment = None
    elif is_command(line, Cmd.GUARD):
        guard_command(s, line)
    elif line == Cmd.UNBAN:
        unban(s)
    elif is_command(line, Cmd.CALL):  # il risultato si può poi memorizzare
        s.last, s.last_question = await call_tool_directly(s.pool.registry, line) or s.last, ""
    else:
        return False
    return True


async def ask(s: Session, question: str) -> None:
    if (blocked := gate(s.guard, s.ban)).block:  # il messaggio non arriva al modello né in cronologia
        print(f"[guardia] {blocked.block.value}: messaggio non inviato al modello.\n{blocked.text}")
        return
    checkpoint = len(s.messages)
    s.messages.append(user_message(question, attachment=s.attachment))
    try:
        printer = await answer(s.llm, s.messages, s.pool.registry, s.context_limit)
    except Exception as e:  # engine spento, contesto pieno, ...
        del s.messages[checkpoint:]  # la domanda senza risposta non resta in cronologia (l'allegato sì)
        print(f"[host] errore dal modello: {e}")
        return
    s.last, s.last_question, s.attachment = printer.memorable, question, None
    if result := await review(s.guard, s.ban, LlmClassifier(s.llm, MODEL), question):
        print_review(result)
    if needs_compaction(printer.last_context, s.context_limit):
        print("[host] contesto quasi pieno: riassunto automatico.")
        await summarize_conversation(s.llm, s.messages, s.pool.registry, s.context_limit)


async def interactive(llm: AsyncOpenAI, pool: ServerPool, context_limit: int) -> None:
    print(HELP)
    report_actions(pool)
    messages, guard = start_conversation(pool.registry, context_limit)
    session = Session(llm, pool, context_limit, messages, guard=guard)
    while (line := await read_question()) is not None:
        if not line:
            continue
        if line == Cmd.EXIT:
            break
        if await handle_session_command(session, line) or await handle_tool_command(pool, line):
            continue
        await ask(session, line)


async def run(question: str | None) -> None:
    llm = AsyncOpenAI(base_url=BASE_URL, api_key="local")  # la key non serve in locale
    pool = ServerPool(SERVERS_FILE)
    try:
        await pool.start()
    except ConfigError as e:
        raise SystemExit(f"[host] {e}") from e
    limits = load_context_limits()
    if note := limits.missing_note(MODEL):
        print(f"[host] {note}")
    context_limit = limits.limit_for(MODEL)
    try:
        if question:
            messages = new_conversation(load_system_prompt(MODEL)) + [user_message(question)]
            await answer(llm, messages, pool.registry, context_limit)
        else:
            await interactive(llm, pool, context_limit)
    except ConfigError as e:  # system prompt mancante o vuoto
        raise SystemExit(f"[host] {e}") from e
    finally:
        await pool.close()
