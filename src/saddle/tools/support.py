import uuid
from typing import Any

from saddle.tools.base import ToolDefinition, ToolRegistry

_DEFAULT_ORDERS: dict[str, dict[str, Any]] = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "customer_tier": "standard",
        "amount_usd": 35.0,
        "status": "delivered",
        "days_since_delivery": 5,
        "item": "Wireless Mouse",
    },
    "ORD-1002": {
        "order_id": "ORD-1002",
        "customer_tier": "vip",
        "amount_usd": 149.99,
        "status": "delivered",
        "days_since_delivery": 12,
        "item": "Mechanical Keyboard",
    },
    "ORD-1003": {
        "order_id": "ORD-1003",
        "customer_tier": "standard",
        "amount_usd": 85.0,
        "status": "delivered",
        "days_since_delivery": 45,
        "item": "USB-C Hub",
    },
}


class SupportToolset:
    """In-memory order and refund tools for the 'support' demo pack."""

    def __init__(self, orders: dict[str, dict[str, Any]] | None = None) -> None:
        self._orders: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in (orders or _DEFAULT_ORDERS).items()
        }
        self.refunds: list[dict[str, Any]] = []

    async def lookup_order(self, args: dict[str, Any]) -> dict[str, Any]:
        order_id = str(args.get("order_id", "")).strip()
        if not order_id:
            raise ValueError("order_id is required")
        order = self._orders.get(order_id)
        if order is None:
            return {"found": False, "order_id": order_id}
        return {"found": True, **order}

    async def issue_refund(self, args: dict[str, Any]) -> dict[str, Any]:
        order_id = str(args.get("order_id", "")).strip()
        reason = str(args.get("reason", "customer request")).strip()
        amount_raw = args.get("amount_usd")
        if not order_id:
            raise ValueError("order_id is required")
        if amount_raw is None:
            raise ValueError("amount_usd is required")
        amount = float(amount_raw)
        if amount <= 0:
            raise ValueError("amount_usd must be positive")

        order = self._orders.get(order_id)
        if order is None:
            raise ValueError(f"Order '{order_id}' not found")
        if str(order.get("status", "")).strip().lower() != "delivered":
            raise ValueError(
                f"Order '{order_id}' is not eligible for refund (status='{order.get('status')}')"
            )
        days_since_delivery = order.get("days_since_delivery")
        if days_since_delivery is None or int(days_since_delivery) > 30:
            raise ValueError(
                f"Order '{order_id}' is outside the 30-day refund window "
                f"(days_since_delivery={days_since_delivery})"
            )
        if amount > float(order["amount_usd"]):
            raise ValueError(
                f"Refund amount ${amount:.2f} exceeds order total ${order['amount_usd']:.2f}"
            )

        receipt = {
            "refund_id": f"REF-{uuid.uuid4().hex[:8].upper()}",
            "order_id": order_id,
            "amount_usd": round(amount, 2),
            "reason": reason,
            "status": "processed",
        }
        self.refunds.append(receipt)
        return receipt


def register_support_tools(
    registry: ToolRegistry,
    toolset: SupportToolset | None = None,
) -> SupportToolset:
    active = toolset or SupportToolset()
    registry.register(
        ToolDefinition(
            name="lookup_order",
            namespace="support",
            description="Look up order details (amount, delivery status, customer tier).",
            risk_level="low",
            parameters_schema={
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
            handler=active.lookup_order,
        ),
        builtin=True,
    )
    registry.register(
        ToolDefinition(
            name="issue_refund",
            namespace="support",
            description="Issue a monetary refund for a customer order.",
            risk_level="high",
            parameters_schema={
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "amount_usd": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "amount_usd", "reason"],
            },
            handler=active.issue_refund,
        ),
        builtin=True,
    )
    return active
