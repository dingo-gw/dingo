Dingo: gravitational-wave parameter inference using neural posterior estimation.

## Architecture
- **`dingo/core/`** — model-agnostic ML/inference: `posterior_models/` (normalizing flows, flow matching, score diffusion), `nn/` (embedding nets, neural spline flows), `dataset.py` (HDF5 serialization), `result.py` (posterior samples + importance sampling).
- **`dingo/gw/`** — GW-specific: `likelihood.py`, `domains/`, `waveform_generator/`, `transforms/`, `training/`, `inference/`.
- **`dingo/pipe/`** — CLI pipeline (bilby_pipe-based): data generation → sampling → importance sampling → plotting. `parser.py` (INI), `main.py` (completed config + DAG), `nodes/` (HTCondor).
- **`dingo/asimov/`** — Asimov (LVK) integration.

## Commands
- `uv sync`; `uv run pytest [tests/...::test]`; `uv run black <files you edited>`.
- Run black only on the files you edited, and do not reformat lines you did not change.

## Code writing — stop at the first option that solves the task correctly
1. Don't build behavior that isn't needed.
2. Use the standard library when it already solves the problem.
3. Use an existing repository or platform feature.
4. Use an already-installed dependency.
5. Inline a one-line solution when it stays readable; don't wrap it in a one-line helper.
6. Otherwise, write the minimum task-specific code that works.

General principles:
- No speculative abstractions, dependencies, classes, or boilerplate. Prefer deletion over addition, boring code over clever code.
- Write good code: understandable, direct, clean, clear. A physicist should be able to map it to the equations (physics notation in names, comments on the math); keep a computation together rather than split across helpers; one place per concept, so formulas and conventions cannot drift apart; behavior that affects results visible in settings and recorded in metadata.
- Reduce technical debt as you go. When a change would build on an awkward existing structure, say so and propose the direct version before adding to it. Examples: an argument whose value switches a function between two jobs, an object built only to read one attribute, a special case keyed on a name. Prefer a general rule to a special case, and physical quantities in user-facing settings.
- When two approaches are similarly small, choose the one with correct edge-case behavior.
- This economy does **not** apply to validation at trust boundaries, errors preventing silent data corruption, security, or scientific correctness.
- Non-trivial new logic must leave one small runnable check that fails if the behavior breaks.
- Reuse existing functions/classes/patterns before writing new ones.
- When a function's signature, return value or output changes, grep for every caller and reader and check each one. The diff does not show them.
- Strictly avoid one-line / single-use helpers — inline unless extraction clearly improves readability.
- Prefer f-strings. Add a short docstring to new/modified functions. Start new executable modules with a module docstring.
- Avoid adding new classes unless asked; if one seems necessary, ask first.

## Testing
- Think about the test before implementing. Add a focused test or assert-based self-check for new logic.
- Tests are deterministic (RNG seeded); run a single test with `uv run pytest <path>::<name>`.
- Confirm that a new test fails without the change it tests.

## Git
- Don't run interactive git, and don't commit or push unless asked.
- Keep the PR description true: update it when the code changes.

## Boundaries
- Don't modify the user's environment or add dependencies without explicit approval.
- Don't call functions from `gw/` into `core/` (keep `core/` domain-agnostic).