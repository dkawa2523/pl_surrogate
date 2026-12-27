"""Shared unit labels. Numerical values are always supplied in the working units."""


def valid_unit(value):
    return isinstance(value, str) and value.strip().lower() not in {"", "none", "null"}


def measure_unit(dimension, *, over_time=False):
    """Label the actual integration support in metres and seconds."""
    space = ("", "m", "m2", "m3")[dimension]
    if over_time:
        return f"{space}*s" if space else "s"
    return space or "1"
