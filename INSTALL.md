# Local install / validation

If you see an error like `No module named pip`, your virtual environment was created without pip.
Fix it with:

```bash
python -m ensurepip --upgrade
python -m pip install -U pip setuptools wheel
```

Then install and test:

```bash
pip install -e ".[dev]"
pytest -q
python examples/marketplace_cannibalization.py
```

Notes:
- `setup.py develop` is deprecated. Prefer `pip install -e .` (PEP 660/517).
- The repo includes a minimal `setup.py` shim for legacy editable installs, but modern pip is recommended.
