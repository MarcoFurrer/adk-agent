"""Shared environment/config constants, consolidating the `os.getenv(...)` repeated
across nearly every langgraph-agent tool module into one place.
"""

import os

FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "planerhub-d731e")
FIREBASE_STORAGE_BUCKET = os.getenv("FIREBASE_STORAGE_BUCKET")
VERTEX_LOCATION = os.getenv("VERTEX_LOCATION", "europe-west4")
