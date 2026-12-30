"""Rules for spotting faulty gauge readings."""


def false_zeros(levels):
    """A reading of exactly 0 just after a normal level is a fault."""
    previous = levels.where(levels != 0).ffill(limit=3).shift(1)
    return (levels == 0) & (previous > 0.3)


def find_spikes(levels):
    """One-hour jumps over 1 m that go straight back: typing or sensor faults.

    This looks at the hour AFTER the reading, so it may only be used to mark
    the dataset and to drop bad answers. It must never be used on model inputs.
    """
    before = levels.ffill(limit=3).shift(1)
    after = levels.bfill(limit=3).shift(-1)
    return (((levels - before).abs() > 1) & ((levels - after).abs() > 1)
            & ((before - after).abs() < 0.4))
