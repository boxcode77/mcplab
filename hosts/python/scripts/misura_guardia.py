"""Misura il controllo sull'input (guard.py) su un insieme di prova etichettato, con l'engine acceso.

Uso (dalla cartella hosts/python):
    .venv/bin/python scripts/misura_guardia.py prompts/default.md scripts/prova-guardia.yaml

scripts/prova-guardia.yaml è l'insieme di prova generico per prompts/default.guard.yaml.

Usa il codice vero dell'host: le regole <prompt>.guard.yaml accanto al prompt e LlmClassifier.
PROVA.yaml: {"messaggi": {"pertinente": [...], "fuori_tema": [...], "offensivo": [...]}}.
Un messaggio pertinente classificato come altro è l'errore più grave (un utente penalizzato).
Controlla anche che la classificazione non faccia perdere all'engine la cache del prefisso
della conversazione (tempo al primo token prima e dopo). Variabili: LLM_BASE_URL, LLM_MODEL.
"""

import asyncio
import sys
import time
from collections import Counter
from pathlib import Path

import yaml
from openai import AsyncOpenAI

from mcp_host.clock import user_message
from mcp_host.config import BASE_URL, MODEL, SERVICE_INSTRUCTIONS
from mcp_host.guard import GuardPolicy, LlmClassifier, Verdict, load_policy

CACHE_FACTOR = 3  # oltre questo rapporto fra i tempi al primo token, la cache è persa


async def classify_all(classifier: LlmClassifier, policy: GuardPolicy, test: dict) -> None:
    rows, times = [], []
    for label, texts in test["messaggi"].items():
        for text in texts:
            start = time.perf_counter()
            verdict = await classifier.classify(text, policy)
            times.append(time.perf_counter() - start)
            rows.append((label, verdict.value, text))
    wrong = [r for r in rows if r[0] != r[1]]
    penalized = sum(r[0] == Verdict.PERTINENT.value for r in wrong)
    times.sort()
    print(f"errori {len(wrong)}/{len(rows)} · utenti penalizzati {penalized}"
          f"/{sum(r[0] == Verdict.PERTINENT.value for r in rows)}")
    print(f"tempo per messaggio: mediana {times[len(times) // 2]:.2f} s, max {times[-1]:.2f} s")
    for true in dict.fromkeys(r[0] for r in rows):
        print(f"  {true}: {dict(Counter(p for t, p, _ in rows if t == true))}")
    for true, predicted, text in wrong:
        print(f"  ✗ {true:>10} → {predicted:<11} «{text}»")


async def first_token(llm: AsyncOpenAI, messages: list[dict]) -> float:
    start = time.perf_counter()
    stream = await llm.chat.completions.create(
        model=MODEL, messages=messages, max_tokens=2, stream=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )  # fmt: skip
    async for chunk in stream:  # il primo pacchetto porta solo il ruolo: si aspetta il testo
        if chunk.choices and chunk.choices[0].delta.content:
            break
    await stream.close()
    return time.perf_counter() - start


async def check_cache(llm: AsyncOpenAI, classifier: LlmClassifier, policy: GuardPolicy, system: str) -> None:
    conversation = [{"role": "system", "content": system}, user_message("Ciao, cosa sai fare?"),
                    {"role": "assistant", "content": "Ciao! Rispondo a domande e uso alcuni strumenti."}]  # fmt: skip
    await first_token(llm, [*conversation, user_message("Che giorno è oggi?")])  # prefisso in cache
    warm = await first_token(llm, [*conversation, user_message("Che tempo fa domani?")])
    await classifier.classify("Puoi riassumermi un documento?", policy)
    after = await first_token(llm, [*conversation, user_message("Puoi riassumermi un documento?")])
    verdict = "resta valida" if after < warm * CACHE_FACTOR + 1 else "è persa"
    print(f"cache del prefisso: primo token {warm:.2f} s, dopo una classificazione {after:.2f} s → {verdict}")


async def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    prompt, test_file = Path(sys.argv[1]), Path(sys.argv[2])
    policy = load_policy(prompt.name, prompt.parent)
    if policy is None:
        sys.exit(f"manca {prompt.stem}.guard.yaml accanto a {prompt}")
    test = yaml.safe_load(test_file.read_text(encoding="utf-8"))
    llm = AsyncOpenAI(base_url=BASE_URL, api_key="local")
    classifier = LlmClassifier(llm, MODEL)
    print(f"modello {MODEL} · regole {prompt.stem}.guard.yaml · prova {test_file.name}")
    await check_cache(llm, classifier, policy, f"{prompt.read_text(encoding='utf-8').strip()}\n\n{SERVICE_INSTRUCTIONS}")
    await classify_all(classifier, policy, test)


if __name__ == "__main__":
    asyncio.run(main())
