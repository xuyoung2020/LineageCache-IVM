"""Shared test helpers for LineageCache-IVM unit tests."""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def register_rows(backend, catalog):
    for spec in catalog.dbs.values():
        backend.register_rows(
            spec.label_question,
            list(spec.dev_rows) + list(spec.active_rows) + list(spec.donor_rows))
