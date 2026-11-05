# ADR 0004: No UI, CLI, or Protocol in the Engine

- Status: Accepted
- Date: 2026-11-05

## Context

The library is intended to be driven by AI-written Python. Adding a UI, CLI, REPL
grammar, or wire protocol to the core would create multiple public contracts and
encourage behavior to move above the SDK.

## Decision

The engine and Python SDK do not include:

- A web interface.
- A desktop GUI.
- A CLI.
- A REPL command language.
- A long-running editing service.
- An MCP implementation.

MCP and other integrations are optional adapters over the Python SDK.

## Consequences

Positive:

- One public API to test and document.
- No duplicated command parser.
- No server lifecycle or protocol compatibility in the core.
- AI can use the full Python language instead of a restricted command grammar.

Negative:

- There is no bundled command-line convenience.
- Interactive use requires Python or a future adapter.
- Users must understand Python resource lifetimes.

These are acceptable tradeoffs for the intended product.
