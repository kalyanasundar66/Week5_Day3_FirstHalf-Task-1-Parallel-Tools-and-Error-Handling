from config import ORDERS, CUSTOMERS


def get_order_status(order_id: str) -> dict:
    """
    Look up an order using its order ID.

    Use this tool when the user asks about an order's status,
    product, or order details.

    Returns order information or raises ValueError if
    the order does not exist.
    """

    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError("order_id must be a non-empty string")

    order = ORDERS.get(order_id)

    if order is None:
        raise ValueError(f"Order {order_id} not found")

    return order


def get_customer(customer_id: str) -> dict:
    """
    Retrieve customer details using customer ID.

    Use this tool when the user asks for customer information.

    Returns customer details or raises ValueError if the
    customer does not exist.
    """

    if not isinstance(customer_id, str) or not customer_id.strip():
        raise ValueError("customer_id must be a non-empty string")

    customer = CUSTOMERS.get(customer_id)

    if customer is None:
        raise ValueError(f"Customer {customer_id} not found")

    return customer


# Tool descriptions and JSON schemas

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": (
                "Retrieve order status and details. "
                "Use when a user asks about a specific order. "
                "Requires order_id as a string. "
                "Returns order_id, customer_id, product, status and amount."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID, for example 1001."
                    }
                },
                "required": ["order_id"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer",
            "description": (
                "Retrieve customer information. "
                "Use when the user asks for customer details. "
                "Requires customer_id as a string. "
                "Returns customer_id, name and email."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "Customer ID, for example 5."
                    }
                },
                "required": ["customer_id"],
                "additionalProperties": False
            }
        }
    }
]