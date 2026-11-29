import numpy as np


def uunifast(
    n: int,
    total: float,
    rng: np.random.Generator,
    limit: float = 1.0,
) -> np.ndarray:

    if total >= n * limit:
        raise ValueError(
            f"cannot split {total} into "
            f"{n} values below {limit}"
        )

    for _ in range(100):

        values = np.empty(n)
        remaining = total

        for i in range(1, n):

            left = (
                remaining
                * rng.uniform()
                ** (1.0 / (n - i))
            )

            values[i - 1] = (
                remaining - left
            )

            remaining = left

        values[n - 1] = remaining

        if values.max() < limit:
            return values

    return randfixedsum(
        n,
        total,
        rng,
        high=limit,
    )


def randfixedsum(
    n: int,
    total: float,
    rng: np.random.Generator,
    high: float | None = None,
    low: float = 0.0,
) -> np.ndarray:
    """
    Split ``total`` into ``n`` values, each in [low, high].

    [PAPER] Dinh et al., Section 7, generate task utilizations with
    Stafford's RandFixedSum over a range with a NON-ZERO lower bound
    ([1.25, sqrt(m)]) so that every generated task is heavy. The lower bound
    is handled exactly, by reserving ``low`` for every element and then
    distributing the surplus over [0, high - low]:

        RFS(n, total, low, high) = low + RFS(n, total - n*low, 0, high-low)

    which preserves both the fixed sum and the bounds.
    """

    if low < 0.0:
        raise ValueError("low must be >= 0")

    if low > 0.0:

        surplus = total - n * low

        if surplus < -1e-9:
            raise ValueError(
                f"cannot split {total} into {n} values of at least "
                f"{low} each (needs at least {n * low})"
            )

        shifted_high = (
            None
            if high is None
            else high - low
        )

        if shifted_high is not None and shifted_high < 0.0:
            raise ValueError(
                f"low ({low}) must not exceed high ({high})"
            )

        return low + randfixedsum(
            n,
            max(surplus, 0.0),
            rng,
            high=shifted_high,
        )

    if n == 1:
        if (
            high is not None
            and total > high
        ):
            raise ValueError(
                "total does not fit"
            )

        return np.array([float(total)])

    if high is None:
        return (
            rng.dirichlet(np.ones(n))
            * total
        )

    if total > n * high:
        raise ValueError(
            "total does not fit under bound"
        )

    for _ in range(100):

        pieces = (
            rng.dirichlet(np.ones(n))
            * total
        )

        if pieces.max() <= high:
            return pieces

    pieces = np.empty(n)
    left = total

    for i in range(n):

        remaining_count = n - i - 1

        low = max(
            0.0,
            left - remaining_count * high,
        )

        upper = min(
            high,
            left,
        )

        pieces[i] = (
            rng.uniform(low, upper)
            if remaining_count
            else left
        )

        left -= pieces[i]

    rng.shuffle(pieces)

    return pieces