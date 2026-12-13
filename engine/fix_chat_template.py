"""
Crea una versione "tollerante" del chat template di un modello MLX/HF.

Problema: molti template leggono `message.content` senza verificare che esista.
Lo standard OpenAI permette messaggi assistant con solo `tool_calls` e senza
`content` (Goose li invia così) -> errore Jinja:
    'dict object' has no attribute 'content'

Correzione: ogni accesso a `message.content` / `message['content']` passa per
una macro `_content()` che restituisce sempre una stringa:
  - stringa        -> invariata
  - lista di parti -> concatena i campi "text" (formato OpenAI multi-part)
  - assente / None -> ""

Uso:
    python fix_chat_template.py mlx-community/Qwen3-8B-4bit [--no-think]
    -> scrive templates/<nome-modello>.fixed.jinja

    --no-think  (modelli Qwen3) ragionamento spento di default: risposte molto più rapide;
                una richiesta può riattivarlo con chat_template_kwargs={"enable_thinking": true}
"""

import json
import re
import sys
from pathlib import Path

MACRO = """{%- macro _content(c) -%}
{%- if c is not defined or c is none -%}
{%- elif c is string -%}{{ c }}
{%- elif c is iterable and c is not mapping -%}
{%- for p in c -%}{%- if p is mapping and p.text is defined and p.text is string -%}{{ p.text }}{%- endif -%}{%- endfor -%}
{%- endif -%}
{%- endmacro -%}
"""

# message.content  oppure  message['content'] / message["content"]
PATTERN = re.compile(r"""\bmessage(?:\.content\b|\[\s*['"]content['"]\s*\])""")


def load_template(model_id: str) -> str:
    """Legge il chat template dalla cache locale di Hugging Face (nessun download)."""
    from huggingface_hub import snapshot_download

    path = Path(model_id)
    if not path.is_dir():
        path = Path(snapshot_download(model_id, local_files_only=True))

    jinja_file = path / "chat_template.jinja"
    if jinja_file.exists():
        return jinja_file.read_text(encoding="utf-8")

    cfg = json.loads((path / "tokenizer_config.json").read_text(encoding="utf-8"))
    tpl = cfg.get("chat_template")
    if isinstance(tpl, list):  # alcuni modelli hanno più template con nome
        tpl = next((t["template"] for t in tpl if t.get("name") == "default"), tpl[0]["template"])
    if not tpl:
        raise SystemExit(f"Nessun chat template trovato in {path}")
    return tpl


def patch(template: str) -> tuple[str, int]:
    patched, n = PATTERN.subn("_content(message.content)", template)
    return MACRO + patched, n


# Default "spento", ma una richiesta può riaccenderlo con
# chat_template_kwargs={"enable_thinking": true}
NO_THINK = "{%- if enable_thinking is not defined -%}{%- set enable_thinking = false -%}{%- endif -%}\n"


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    no_think = "--no-think" in sys.argv
    if len(args) != 1:
        raise SystemExit("Uso: python fix_chat_template.py <model-id o cartella> [--no-think]")
    model_id = args[0]

    original = load_template(model_id)
    fixed, n = patch(original)

    if no_think:
        # Qwen3: con enable_thinking=false il template inserisce un blocco
        # <think></think> vuoto e il modello risponde senza ragionare.
        if "enable_thinking" not in original:
            print("ATTENZIONE: questo template non usa enable_thinking, --no-think non avrà effetto.")
        fixed = NO_THINK + fixed
        print("Ragionamento spento di default (attivabile per richiesta con enable_thinking=true)")

    out_dir = Path(__file__).resolve().parent / "templates"
    out_dir.mkdir(exist_ok=True)
    name = Path(model_id).name or model_id.replace("/", "_")
    (out_dir / f"{name}.original.jinja").write_text(original, encoding="utf-8")
    out = out_dir / f"{name}.fixed.jinja"
    out.write_text(fixed, encoding="utf-8")

    print(f"Accessi a message.content sostituiti: {n}")
    print(f"Template corretto: {out}")


if __name__ == "__main__":
    main()