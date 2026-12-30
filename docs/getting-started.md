# Getting started

Welcome to Firefox Translations! This repository contains the code, training pipeline, and models that power Firefox Translations.

## Set up your development environment

1. Clone the repository:

   ```bash
   git clone https://github.com/mozilla/translations.git
   cd translations
   ```

2. Install the Python dependencies with [Poetry](https://python-poetry.org/):

   ```bash
   poetry install
   ```

3. Run the tests to verify your setup:

   ```bash
   poetry run pytest tests/
   ```

## Where to go next

- [Contributing](contributing/) — how to contribute to the project.
- [Data and cleaning](data-and-cleaning/) — how training data is downloaded and cleaned.
- [Training](training/) — how models are trained.
- [Infrastructure](infrastructure/) — how the pipeline runs in production.

If you get stuck, open a GitHub issue and describe what you tried.
