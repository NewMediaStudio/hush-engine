# Contributing to Hush Engine

Thank you for your interest in contributing to Hush Engine! This document provides guidelines for contributing to this open-source PII detection engine.

## Ways to Contribute

- **Bug Reports**: Found a bug? Open an issue with a clear description and reproduction steps
- **Feature Requests**: Have an idea? Open an issue to discuss it
- **Code Contributions**: Submit pull requests with bug fixes or new features
- **Documentation**: Improve docs, add examples, or fix typos
- **Custom Recognizers**: Share your custom PII detection patterns

## Development Setup

### Prerequisites

- Python 3.10 or higher
- macOS 10.15+ (for Apple Vision OCR)
- Poppler (for PDF processing): `brew install poppler`
- Optional: libpostal for high-accuracy address detection: `brew install libpostal && pip install postal`

### Installation

```bash
# Clone repository
git clone https://github.com/NewMediaStudio/hush-engine.git
cd hush-engine

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install in development mode
pip install -e ".[dev]"

# Run tests
python -m pytest tests/
```

## Code Guidelines

### Python Style

- Follow PEP 8 style guide
- Use type hints where appropriate
- Write docstrings for public functions and classes
- Keep functions focused and single-purpose

### Testing

- Add tests for new features
- Ensure all tests pass before submitting PR
- Aim for high test coverage on core detection logic

### Benchmarking

After a detection change, check that the engine leaks no more than before:

```bash
python -m evaluation.gate                                  # what CI runs
python -m evaluation --split dev --misses 25 --save a.json # what was missed
python -m evaluation --split dev --compare a.json          # after your change
```

Work on `dev`. `test` shows no misses on purpose, so its score stays honest. See [evaluation/README.md](evaluation/README.md).

### Guardrails

Checked by machine (`tests/test_guardrails.py`, `tests/test_no_network.py`, `evaluation.gate`, lint). A red check is never merged, and a limit is only raised with the reason in the commit:

- No connection to the network.
- Model files: at most 40 MB while 1.16 is in the making, 20 MB when it is released. No single file above 15 MB.
- No paths, logs or data from somebody's computer in the repository.
- No more leaks and no more false alarms than the limits in `evaluation/gate.py`.

Checked by the reviewer:

- **One cause, one change, one pull request.** At most about 400 changed lines, without data and tests.
- **Say first what counts as a gain.** Then measure before and after on the same documents. No gain: drop it and write two lines in `evaluation/STATUS.md`.
- **Nothing gets worse.** Fewer false alarms never pay for a detail that shows again.
- **Stop early.** After three tries or about 90 minutes without a gain on one idea, stop and take the next cause.
- **Rules for causes, not for documents.** A rule needs three invented examples of its own and ordinary text that must stay readable.
- **Outside documents are counted once per batch of changes**, by one person, after the merge. Nobody reads them or picks a limit on them.
- **Licences first.** No data or model before its licence allows commercial use.

### Commits

- Write clear, descriptive commit messages
- Use present tense ("Add feature" not "Added feature")
- Reference issue numbers when applicable

## Adding Custom PII Recognizers

To add a new PII detection pattern:

1. **Create recognizer in `hush_engine/detectors/pii_detector.py`:**

```python
from presidio_analyzer import Pattern, PatternRecognizer

custom_recognizer = PatternRecognizer(
    supported_entity="YOUR_ENTITY_TYPE",
    patterns=[
        Pattern(
            name="your_pattern_name",
            regex=r"your-regex-pattern",
            score=0.8
        )
    ]
)

# Add to PIIDetector.analyzer.registry in __init__
```

2. **Add to detection config in `hush_engine/detection_config.py`:**

```python
DEFAULT_THRESHOLDS = {
    # ... existing thresholds
    "YOUR_ENTITY_TYPE": 0.75,
}
```

3. **Add tests in `tests/`:**

```python
def test_your_entity_detection():
    detector = PIIDetector()
    text = "Sample text with your entity"
    results = detector.analyze_text(text)
    assert any(r.entity_type == "YOUR_ENTITY_TYPE" for r in results)
```

4. **Add the type to the table in the README, and an example to `docs/PII_REFERENCE.md`**

## Pull Request Process

1. **Fork** the repository
2. **Create a branch** from `main`: `git checkout -b feature/your-feature-name`
3. **Make your changes** following the guidelines above
4. **Write or update tests** as needed
5. **Run tests** locally: `pytest tests/`
6. **Commit your changes** with clear messages
7. **Push** to your fork: `git push origin feature/your-feature-name`
8. **Open a Pull Request** against the `main` branch

### PR Checklist

- [ ] Tests pass locally
- [ ] New code has tests
- [ ] Documentation updated (if needed)
- [ ] No unnecessary dependencies added
- [ ] Code follows style guidelines
- [ ] Commit messages are clear

## Recognition Patterns We're Looking For

We especially welcome contributions for:

- **International PII**: Non-US government IDs, tax numbers, passport formats
- **Domain-specific patterns**: Healthcare, legal, financial industry identifiers
- **API keys and tokens**: New services and authentication patterns
- **Blockchain identifiers**: Additional crypto wallet formats
- **GDPR Article 9 categories**: Racial/ethnic origin, political opinions, religious beliefs, trade union membership
- **Performance improvements**: Faster detection or reduced false positives
- **False positive fixes**: Better filtering for common misclassifications

### Current Priorities

See [CHANGELOG.md](CHANGELOG.md) for recent improvements. Areas where we need help:

1. **PERSON detection false negatives** - Unusual name formats, non-Western names
2. **ADDRESS detection** - International address formats not covered by libpostal
3. **Windows/Linux OCR** - Alternative to Apple Vision OCR for cross-platform support

## Code of Conduct

### Our Standards

- Be respectful and inclusive
- Welcome newcomers and help them learn
- Focus on constructive feedback
- Assume good intentions

### Unacceptable Behavior

- Harassment or discriminatory language
- Trolling or personal attacks
- Publishing others' private information
- Any conduct inappropriate in a professional setting

## Questions?

- **Issues**: Open a GitHub issue for bugs or feature requests
- **Security**: Email studio@wearenewmedia.com, see [SECURITY.md](SECURITY.md)

## License

By contributing, you agree that your contributions are licensed under AGPL-3.0, and that the maintainers may also offer them under the
commercial licence. [COMMERCIAL-LICENSING.md](COMMERCIAL-LICENSING.md#contributing) has the full wording.

---

Thank you for helping make Hush Engine better! 🎉
