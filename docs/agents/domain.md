# Domain Docs

How the engineering skills should consume this repo's domain documentation when exploring the codebase.

## Before exploring, read these

- **`GLOSSARY.md`** at the repo root — the workspace vocabulary (GOAP terms, A\* search concepts, planner/seam terminology). *Not yet present; the setup skill seeds the lazy layout below.*
- **`docs/adr/`** — one file per decision, `00NN-<slug>.md`, titled `# D-0XX — Title`. *Not yet present; the setup skill seeds the lazy layout below.*
- **`knowledge/decision-record/decisions/`** — the Open Knowledge Format bundle mirroring the ADR directory (one concept file per decision, `x-magitech-decision-id` frontmatter). *Not yet present; the setup skill seeds the lazy layout below.*

If any of these files don't exist, **proceed silently**. Don't flag their absence; don't suggest creating them upfront. The `/domain-modeling` skill (reached via `/grill-with-docs` and `/improve-codebase-architecture`) creates them lazily when terms or decisions actually get resolved.

## File structure

Standard lazy layout (single-context repo):

```
/
├── GLOSSARY.md                 ← created on first domain-modeling run
├── docs/
│   ├── adr/                    ← created on first domain-modeling run
│   │   └── README.md           ← index and migration note
│   └── agents/                 ← this directory: per-repo agent configuration
└── knowledge/
    └── decision-record/        ← OKF mirror of docs/adr/ (gated in sync)
```

## Use the glossary's vocabulary

When your output names a domain concept (in an issue title, a refactor proposal, a hypothesis, a test name), use the term as defined in `GLOSSARY.md`. Don't drift to synonyms the glossary explicitly avoids.

If the concept you need isn't in the glossary yet, that's a signal: either you're inventing language the project doesn't use (reconsider) or there's a real gap (note it for `/domain-modeling`).

## Flag ADR conflicts

If your output contradicts an existing ADR, surface it explicitly rather than silently overriding:

> _Contradicts D-001 (planner immutability), but worth reopening because…_

Corrections are append-only: a superseding ADR names the one it replaces and marks it superseded — files are never rewritten in place. The same discipline applies to soul-space notes.
