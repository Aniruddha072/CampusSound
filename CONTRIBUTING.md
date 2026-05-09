# Contributing to CampusSound

Thank you for your interest in contributing!

---

## Development Setup

```bash
git clone https://github.com/Aniruddha072/CampusSound.git
cd CampusSound
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

---

## Branch Naming

| Branch | Purpose |
|---|---|
| `main` | Stable, interview-ready |
| `develop` | Integration branch |
| `feature/<slug>` | New features |
| `fix/<slug>` | Bug fixes |
| `docs/<slug>` | Documentation |

---

## Commit Message Convention

We follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat:     New feature or capability
fix:      Bug fix
refactor: Code restructure (no behavior change)
docs:     Documentation only
chore:    Tooling, dependencies, CI
test:     Adding or fixing tests
data:     Dataset scripts or metadata changes
```

**Examples:**
```
feat(embeddings): add OpenL3 batch extraction with error handling
fix(config): resolve path issue on Windows with pathlib
docs: add pipeline Mermaid diagram to architecture.md
test: add preprocessing shape assertions
chore: update requirements with minimum version pins
```

---

## Code Standards

- **Formatter**: `black` (line length 88)
- **Imports**: `isort` with `profile = "black"`
- **Linter**: `flake8`
- **Type hints**: encouraged for all public functions
- **Docstrings**: Google-style for all public functions/classes

Run checks before committing:
```bash
black src/ scripts/ tests/ config.py
isort src/ scripts/ tests/ config.py
flake8 src/ scripts/ tests/ config.py
pytest tests/
```

---

## Notebooks

- Strip all outputs before committing: `nbstripout notebooks/*.ipynb`
- Keep notebook cells numbered and documented with Markdown headers
- Use `config.py` for all paths — never hardcode

---

## What NOT to commit

- `kaggle.json` or any API keys
- `.env` files
- Raw dataset `.zip` files
- Model checkpoints (`.h5`, `.pkl`, `.pt`)
- Notebook outputs (use nbstripout)
- Office temp files (`~$*`)
