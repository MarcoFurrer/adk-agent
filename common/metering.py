"""Shared usage-metering callback — ADK equivalent of usage.py's make_meter_node.

LangGraph recorded one Stripe MeterEvent + Firestore counter increment per graph
run via a dedicated `meter` node at the end of the graph. ADK has no graph to add a
node to, but `after_agent_callback` fires once per agent run (i.e. once per turn),
which is the same "one run = one billable event" semantics.
"""

import logging
import os

import stripe
from firebase_admin import firestore as fb_firestore
from google.adk.agents.callback_context import CallbackContext

from . import firebase as _firebase  # noqa: F401  (side effect: initializes firebase_admin)

log = logging.getLogger(__name__)

stripe.api_key = os.getenv("STRIPE_SECRET_KEY")


def make_meter_callback(event_name: str, usage_field: str):
    """Return an after_agent_callback that records one run to Stripe and Firestore.

    Args:
        event_name:   Stripe billing meter event name (e.g. ``"agent_run"``).
        usage_field:  Firestore dot-path counter field (e.g. ``"agentUsage.used"``).
    """

    async def _meter(callback_context: CallbackContext) -> None:
        uid = callback_context.user_id
        stripe_customer_id = (callback_context.state or {}).get("stripeId")

        if not stripe_customer_id:
            log.warning("[meter] No stripeId found — skipping (%s)", event_name)
            return None

        try:
            stripe.billing.MeterEvent.create(
                event_name=event_name,
                payload={"stripe_customer_id": stripe_customer_id, "value": "1"},
            )
            log.info("[meter] Stripe event recorded: event=%s customer=%s", event_name, stripe_customer_id)
        except Exception as e:
            log.error("[meter] Stripe event failed: event=%s error=%s", event_name, e)

        if uid:
            try:
                db = fb_firestore.client()
                db.collection("users").document(uid).update(
                    {usage_field: fb_firestore.Increment(1)}
                )
            except Exception as e:
                log.error("[meter] Firestore increment failed: field=%s uid=%s error=%s", usage_field, uid, e)

        return None

    _meter.__name__ = f"meter_{event_name}"
    return _meter
