#!/usr/bin/env python3
"""Extract MCP tool schemas into the corpus format used by this package.

The shipped corpus in ``mcpctx/data/tool_corpus.json`` was produced with this script
against the six AssetOpsBench servers. Point it at your own servers to re-run
every measurement in the notebooks on your deployment.

Two modes.

**In-process** (what we used). Import each FastMCP server module and call
``list_tools()``. No servers need to be running and no credentials are needed,
because listing tools never touches the backends. Servers may log connection
errors while importing; those are harmless here.

    python scripts/extract_corpus.py --mode import \
        --package-root /path/to/AssetOpsBench/src \
        --servers iot fmsr tsfm wo vibration utilities \
        --out mcpctx/data/tool_corpus.json

**Over stdio.** Speak MCP to a server you launch as a subprocess. Use this for
servers you cannot import, including ones not written in Python.

    python scripts/extract_corpus.py --mode stdio \
        --server myserver="python -m myserver" \
        --out my_corpus.json

Note that ``AOB_READONLY=1`` makes the AssetOpsBench work-order server register
only its nine read tools. Notebook 02, exercise 4 asks you to re-extract that
way and compare.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import logging
import sys
from pathlib import Path

# Titles and one-line descriptions are OURS, not upstream metadata. They matter:
# these strings become the server cards that the sub-agent orchestrator routes on
# (see mcpctx/corpus.py::Server.card), so their wording measurably changes
# notebook 03's results. Notebook 03, exercise 1 has learners edit them and watch
# the failure count move. Keep them accurate to the tools the server exposes.
DEFAULT_META = {
    "iot": ("Industrial IoT",
            "Sites, assets, sensor inventories, and historical telemetry readings."),
    "fmsr": ("Failure Mode / Sensor Relations",
             "Read, generate, and store failure modes for an asset class."),
    "tsfm": ("Time Series Foundation Models",
             "Time-series model catalog, feature store, forecasting and anomaly "
             "recipes, run and result records."),
    "wo": ("Work Orders",
           "Maintenance work order lifecycle: listing, costs, KPIs, scheduling, "
           "assignment, failure codes."),
    "vibration": ("Vibration Analysis",
                  "Vibration signal analysis: FFT and envelope spectra, bearing "
                  "fault frequencies, ISO 10816 severity."),
    "utilities": ("Utilities",
                  "Reference catalogs of sensor types, asset classes and failure "
                  "modes, JSON file reading, and current date and time."),
}


def _tool_record(t) -> dict:
    return {
        "name": t.name,
        "description": (getattr(t, "description", "") or ""),
        "input_schema": (getattr(t, "inputSchema", None) or {}),
    }


async def extract_import(package_root: str, servers: list[str]) -> list[dict]:
    sys.path.insert(0, package_root)
    out = []
    for sid in servers:
        try:
            mod = importlib.import_module(f"servers.{sid}.main")
            tools = await mod.mcp.list_tools()
        except Exception as exc:  # noqa: BLE001
            print(f"  [skip] {sid}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        title, desc = DEFAULT_META.get(sid, (sid, ""))
        out.append({"id": sid, "title": title, "description": desc,
                    "tools": [_tool_record(t) for t in tools]})
        print(f"  [ok]   {sid}: {len(tools)} tools", file=sys.stderr)
    return out


async def extract_stdio(specs: dict[str, str]) -> list[dict]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    out = []
    for sid, cmd in specs.items():
        parts = cmd.split()
        params = StdioServerParameters(command=parts[0], args=parts[1:])
        try:
            async with stdio_client(params) as (r, w):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    tools = (await session.list_tools()).tools
        except Exception as exc:  # noqa: BLE001
            print(f"  [skip] {sid}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        title, desc = DEFAULT_META.get(sid, (sid, ""))
        out.append({"id": sid, "title": title, "description": desc,
                    "tools": [_tool_record(t) for t in tools]})
        print(f"  [ok]   {sid}: {len(tools)} tools", file=sys.stderr)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["import", "stdio"], default="import")
    ap.add_argument("--package-root", default="", help="dir containing servers/ (import mode)")
    ap.add_argument("--servers", nargs="*", default=list(DEFAULT_META))
    ap.add_argument("--server", action="append", default=[],
                    help="stdio mode: id=command, repeatable")
    ap.add_argument("--out", default="mcpctx/data/tool_corpus.json")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.quiet:
        logging.disable(logging.CRITICAL)

    if args.mode == "import":
        if not args.package_root:
            ap.error("--package-root is required in import mode")
        servers = asyncio.run(extract_import(args.package_root, args.servers))
        how = f"FastMCP list_tools() on modules under {args.package_root}"
    else:
        specs = dict(s.split("=", 1) for s in args.server)
        if not specs:
            ap.error("stdio mode needs at least one --server id=command")
        servers = asyncio.run(extract_stdio(specs))
        how = "MCP stdio client; list_tools() per server"

    if not servers:
        sys.exit("no servers extracted")

    from datetime import date

    corpus = {
        "provenance": {
            "source_repo": "https://github.com/IBM/AssetOpsBench",
            "extraction": how + " Server titles and descriptions are ours, "
                          "written for this resource.",
            "extracted_utc": date.today().isoformat(),
        },
        "servers": servers,
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(corpus, indent=1))
    n = sum(len(s["tools"]) for s in servers)
    print(f"\nwrote {p}: {len(servers)} servers, {n} tools", file=sys.stderr)


if __name__ == "__main__":
    main()
