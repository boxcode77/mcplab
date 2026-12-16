"""
Modello GLiNER2 in MLX: conversione dalla cache di Hugging Face e caricamento, senza rete.

mlx-gliner2 0.1.1 costruisce sempre il layer di conteggio «count_lstm_v2», qualunque cosa dica
la configurazione: i modelli «count_lstm», come quello usato qui, non si caricano. Il layer
mancante è CountLSTM (stessa struttura di gliner2.layers.CountLSTM).

Uso da terminale, una volta sola, dopo aver scaricato il modello (vedi README):
    .venv/bin/python modello.py
"""

import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_gliner2 import GLiNER2, inference
from mlx_gliner2.convert import convert_weights, load_torch_weights
from mlx_gliner2.encoder.deberta_v2 import DebertaV2Config
from mlx_gliner2.layers import create_mlp
from mlx_gliner2.model import Extractor
from mlx_gliner2.processor import SchemaTransformer

MODEL_VAR = "GLINER_MODEL"
MODELS_DIR_VAR = "GLINER_DIR"
DEFAULT_MODEL = "19Peppe95/gliner2-base-ita-v2"
DEFAULT_DIR = Path(__file__).resolve().parent / "models"

COUNTING_LAYER = "count_lstm"  # l'unico che sappiamo caricare
WEIGHTS_FILE = "mlx_weights.safetensors"
CONFIG_FILE = "mlx_config.json"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
SOURCE_FILES = ("config.json", "encoder_config/config.json", "model.safetensors", *TOKENIZER_FILES)
MAX_COUNT = 20
# MLX tiene da parte la memoria liberata: senza limite, su un documento lungo arriva a 11 GB.
CACHE_LIMIT_BYTES = 256 * 1024 * 1024


class ModelError(RuntimeError):
    pass


def _fail(*args: object) -> None:
    raise ModelError(" ".join(str(arg) for arg in args))


# Se un testo fallisce, mlx-gliner2 fa print() dell'errore e restituisce un risultato vuoto:
# il print romperebbe il protocollo su stdout e le entità perse non si vedrebbero.
inference.print = _fail  # type: ignore[attr-defined]


class CountLSTM(nn.Module):
    """Vettori delle etichette per ogni occorrenza prevista: GRU + proiezione."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.pos_embedding = nn.Embedding(MAX_COUNT, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size)
        self.projector = create_mlp(
            input_dim=hidden_size * 2, intermediate_dims=[hidden_size * 4], output_dim=hidden_size,
            dropout=0.0, activation="relu",
        )  # fmt: skip

    def __call__(self, labels: mx.array, count: int) -> mx.array:
        """(M, D) etichette, L occorrenze → (L, M, D)."""
        fields, size = labels.shape
        steps = min(count, MAX_COUNT)
        positions = mx.broadcast_to(self.pos_embedding(mx.arange(steps))[None], (fields, steps, size))
        hidden = self.gru(positions, labels).transpose(1, 0, 2)
        return self.projector(mx.concatenate([hidden, mx.broadcast_to(labels[None], hidden.shape)], axis=-1))


def model_name() -> str:
    return os.environ.get(MODEL_VAR) or DEFAULT_MODEL


def model_dir(name: str) -> Path:
    base = os.environ.get(MODELS_DIR_VAR)
    return (Path(base).expanduser() if base else DEFAULT_DIR) / name.replace("/", "--")


def convert(source: Path, target: Path) -> None:
    """Pesi PyTorch (safetensors) → MLX a 16 bit, con configurazione e tokenizer accanto."""
    config = json.loads((source / "config.json").read_text())
    if config.get("counting_layer") != COUNTING_LAYER:
        raise ModelError(f"modello non supportato: counting_layer={config.get('counting_layer')!r}.")
    encoder = json.loads((source / "encoder_config" / "config.json").read_text())
    weights = convert_weights(load_torch_weights(str(source)), DebertaV2Config.from_dict(encoder))
    weights = {
        re.sub(r"^count_embed\.projector\.(\d+)\.", r"count_embed.projector.layers.\1.", key): value.astype(mx.float16)
        for key, value in weights.items()
    }
    target.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(target / WEIGHTS_FILE), weights)
    for name in TOKENIZER_FILES:
        shutil.copyfile(source / name, target / name)
    # Per ultima: se c'è la configurazione, la conversione è completa.
    settings = {key: config[key] for key in ("max_width", "counting_layer", "token_pooling")}
    (target / CONFIG_FILE).write_text(json.dumps(settings | {"encoder_config": encoder}, indent=2))


def load(folder: Path) -> GLiNER2:
    """Modello convertito, pronto all'uso."""
    if not (folder / CONFIG_FILE).is_file():
        raise ModelError(f"modello non trovato in {folder}: va scaricato e convertito (vedi README di mcplab).")
    from transformers import AutoTokenizer  # import lento

    mx.set_cache_limit(CACHE_LIMIT_BYTES)
    config: dict[str, Any] = json.loads((folder / CONFIG_FILE).read_text())
    encoder = DebertaV2Config.from_dict(config["encoder_config"])
    model = Extractor(encoder, max_width=config["max_width"], token_pooling=config["token_pooling"])
    model.count_embed = CountLSTM(encoder.hidden_size)
    model.load_weights(str(folder / WEIGHTS_FILE))  # strict: se manca un peso, errore
    model.eval()
    mx.eval(model.parameters())
    tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
    return GLiNER2(model=model, processor=SchemaTransformer(tokenizer=tokenizer, token_pooling=config["token_pooling"]))


def main() -> None:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    name = model_name()
    try:
        source = Path(snapshot_download(name, allow_patterns=list(SOURCE_FILES), local_files_only=True))
    except LocalEntryNotFoundError:
        sys.exit(f"{name} non è nella cache di Hugging Face: scaricalo prima con «hf download {name} {' '.join(SOURCE_FILES)}».")
    target = model_dir(name)
    convert(source, target)
    load(target)
    print(f"Modello convertito in {target}")


if __name__ == "__main__":
    main()
