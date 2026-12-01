def switch(name: str, *values: str, default: str = "1") -> str:
    """An AKLR switch's value, checked against the ones it documents. A typo reads as a value the
    variable does not have, and the server would run a path nobody asked for; ``env.py`` parses
    AKLR's own variables the same closed way."""
    import os

    value = os.environ.get(name) or default
    if value not in values:
        raise ValueError(f"{name}={value!r}: expected one of {', '.join(map(repr, values))}")
    return value
