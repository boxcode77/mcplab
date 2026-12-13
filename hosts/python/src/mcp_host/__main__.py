"""Uso:
  python -m mcp_host                          sessione interattiva (/tools, /info, /call, /salva, /ricarica, ...)
  python -m mcp_host "Che tempo fa a Milano?" una sola domanda
  python -m mcp_host --web                    interfaccia web per provare i tool

Variabili d'ambiente (impostate da ../../env.sh): vedi mcp_host/config.py.
"""

import asyncio
import sys

from mcp_host.__about__ import __version__

WEB_FLAG = "--web"


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    print(f"[host] mcp-host {__version__}")
    if args == [WEB_FLAG]:
        from mcp_host.web.app import serve  # FastAPI solo quando serve

        serve()
        return

    import readline  # noqa: F401  frecce e cronologia nell'input interattivo

    from mcp_host.cli import run

    try:
        asyncio.run(run(" ".join(args) or None))
    except KeyboardInterrupt:
        pass
    print()


if __name__ == "__main__":
    main()
