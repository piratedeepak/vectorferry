"""JSON text for jsonb columns that gives every value back as the type it went in as.

jsonb keeps numbers as decimals and prints them without an exponent. A float that Python
writes as 1e+16 comes back as 10000000000000000, which Python reads as an int: the record
then never compares equal to its source again. Written as 10000000000000000.0 it stays a
float.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

from psycopg.types.json import Jsonb


def _number(value: float) -> str:
    text = repr(value)
    if "e" not in text and "E" not in text:
        return text
    plain = format(Decimal(text), "f")
    return plain if "." in plain else plain + ".0"


def dumps(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return json.dumps(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("NaN and infinity cannot be stored in jsonb")
        return _number(value)
    if isinstance(value, dict):
        items = (f"{json.dumps(str(k), ensure_ascii=False)}:{dumps(v)}" for k, v in value.items())
        return "{" + ",".join(items) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(dumps(v) for v in value) + "]"
    return json.dumps(value, ensure_ascii=False)


def jsonb(value: Any) -> Jsonb:
    return Jsonb(value, dumps=dumps)
