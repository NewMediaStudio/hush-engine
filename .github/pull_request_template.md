## Summary
<!-- What does this PR change and why? -->

## Changes
<!-- Bullet list of concrete changes -->
-
-

## Testing
<!-- How did you verify this works? -->
- [ ] Unit tests pass: `pytest tests/`
- [ ] No more leaks than before: `python -m evaluation.gate`
- [ ] Manual verification with sample data

## PII Detection changes
<!-- Fill in if this PR touches detection logic -->

`python -m evaluation --split dev`, before and after:

| | Before | After |
|---|---|---|
| Documents with a leak | | |
| False alarms per document | | |

## Checklist
- [ ] Code follows project style (`ruff check hush_engine/`)
- [ ] No hardcoded paths, secrets, or personal data
- [ ] Documentation updated if behavior or API changed
- [ ] `CHANGELOG.md` entry added under Unreleased
