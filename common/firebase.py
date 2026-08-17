"""Firebase Admin app initialization.

langgraph-agent got this as a side effect of auth.py (loaded eagerly because
LangGraph Platform's `auth` config pointed at it). ADK has no equivalent
always-loaded auth module — see the plan's auth caveat: token verification
now belongs in a proxy in front of Agent Engine, not in this repo. But every
tool that touches Firestore/Storage still needs *an* initialized
firebase_admin app, so that half of auth.py's init logic moves here and is
imported (for its side effect) wherever common.access is imported.

Same three environments as before, driven purely by env vars:
  Emulator  FIREBASE_AUTH_EMULATOR_HOST=localhost:9099, FIREBASE_PROJECT_ID=<any>
  Beta      FIREBASE_PROJECT_ID=beta-16080,     SERVICE_ACCOUNT_JSON=<beta SA>
  Prod      FIREBASE_PROJECT_ID=planerhub-d731e, SERVICE_ACCOUNT_JSON=<prod SA>
"""

import json
import logging
import os

import firebase_admin
from firebase_admin import credentials

from .env import FIREBASE_PROJECT_ID

logger = logging.getLogger(__name__)

_emulator_host = os.getenv("FIREBASE_STORAGE_EMULATOR_HOST")
if _emulator_host and not os.getenv("STORAGE_EMULATOR_HOST"):
    os.environ["STORAGE_EMULATOR_HOST"] = (
        _emulator_host if _emulator_host.startswith("http") else f"http://{_emulator_host}"
    )

_is_emulator = os.getenv("FIREBASE_AUTH_EMULATOR_HOST") is not None

if not firebase_admin._apps:
    sa_json = os.getenv("SERVICE_ACCOUNT_JSON")
    if sa_json and not _is_emulator:
        firebase_admin.initialize_app(credentials.Certificate(json.loads(sa_json)))
    else:
        firebase_admin.initialize_app(options={"projectId": FIREBASE_PROJECT_ID})
    logger.info("Firebase app ready (project=%s, emulator=%s)", FIREBASE_PROJECT_ID, _is_emulator)
