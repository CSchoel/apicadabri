"""Helper functions and classes."""

from abc import abstractmethod
from bisect import insort_right
from typing import Generic, Protocol, Self, TypeVar

R = TypeVar("R")
Index = TypeVar("Index")


class Ordered(Protocol):
    """Protocol for any type that can be compared against itself."""

    def __lt__(self, value: Self, /) -> bool: ...  # noqa: D105
    def __gt__(self, value: Self, /) -> bool: ...  # noqa: D105


class BufferedOrdererBase(Generic[Index, R]):
    """Saves results of type `R` in a buffer and allows to return them in order.

    Args:
        Index: The type of the index used for ordering. Usually an int, but
               more complex task structures such as recursive calls require
               a more complex type.
        R: Type of the results stored in this buffer.
    """

    def __init__(self) -> None:
        """Create a new orderer."""
        self.n_retrieved = 0
        self.buffer: list[tuple[Index, R]] = []

    @abstractmethod
    def sorting_key(self, index: Index) -> Ordered:
        """Returns the key that is used for sorting the indices.

        Args:
            index: The index from which to generate the key.

        Returns:
            A key used for sorting.
        """

    def insert_in_order(self, index: Index, result: R) -> None:
        """Inserts a new result under a given index.

        This method ensures that the internal buffer stays ordered to reduce
        time complexity.

        Args:
            index: The index to add.
            result: The result to store under this index.
        """
        insort_right(self.buffer, (index, result), key=lambda x: self.sorting_key(x[0]))

    def current_index(self) -> Index | None:
        """Get the "lowest" index currently stored in the buffer or None if the buffer is empty."""
        return self.buffer[-1][0] if len(self.buffer) > 0 else None

    @abstractmethod
    async def next_expected_index(self, n: int) -> Index | None:
        """Computes the index that is the next in order that should be retrieved.

        This is required to ensure that there are no gaps in the retrieved results
        due to a subsequent result being ready while the next one in order has
        not been added to the buffer yet.

        Args:
            n: The number of items already retrieved.

        Returns:
            The (n+1)-th index that should be retrieved next.
        """

    async def retrieve_next_in_line(self) -> list[R]:
        """Retrieves the next results that are ready and next in line.

        This method must be the only one used to retrieve results from the
        buffer. If that is the case, it can guarantee that the nth item
        received will have the index returned by `self.next_expected_index(n-1)`.

        Since more than one element may be retrievable, it loops over them
        until the buffer is empty or the next item in the buffer has a higher
        index than expected.

        Returns:
            Results which are the next in line to retrieve according to
            `self.next_expected_index(n-1)`.
        """
        results = []
        while (
            self.current_index() is not None
            and self.current_index() == await self.next_expected_index(self.n_retrieved)
        ):
            results.append(self.buffer.pop()[1])
            self.n_retrieved += 1
        return results


class BufferedOrderer(BufferedOrdererBase[int, R], Generic[R]):
    """An orderer using `int` as index type."""

    def __init__(self) -> None:
        """Keep results by index until their predecessors arrive."""
        super().__init__()
        # Subclasses may define a different sort order or sequence of expected indices.
        self._pending: dict[int, R] | None = {} if type(self) is BufferedOrderer else None

    @property
    def buffer(self) -> list[tuple[int, R]]:
        """Switch to the general orderer if the sorted list itself is needed."""
        if self._pending is not None:
            self.buffer = sorted(self._pending.items(), reverse=True)
        return self._buffer

    @buffer.setter
    def buffer(self, entries: list[tuple[int, R]]) -> None:
        self._buffer = entries
        self._pending = None

    def insert_in_order(self, index: int, result: R) -> None:
        """Store a unique task result without shifting any earlier results."""
        pending = self._pending
        if (
            pending is None
            or type(index) is not int
            or index < self.n_retrieved
            or index in pending
        ):
            # A duplicate or late index can block the next result. Keep it in the list.
            super().insert_in_order(index, result)
        else:
            pending[index] = result

    def current_index(self) -> int | None:
        """Find the lowest pending index in O(n), only when explicitly requested."""
        if self._pending is None:
            return super().current_index()
        return min(self._pending, default=None)

    async def retrieve_next_in_line(self) -> list[R]:
        """Drain consecutive indices without searching for the lowest pending index."""
        pending = self._pending
        if pending is None:
            return await super().retrieve_next_in_line()
        results = []
        while self.n_retrieved in pending:
            results.append(pending.pop(self.n_retrieved))
            self.n_retrieved += 1
        if not pending:
            # pop() alone can retain the space for a large batch.
            pending.clear()
        return results

    def sorting_key(self, index: int) -> Ordered:
        """Sorts indices by descending natural order.

        Args:
            index: The index from which to generate the key.

        Returns:
            A key used for sorting.
        """
        return -index

    async def next_expected_index(self, n: int) -> int:
        """Returns next expected index.

        It assumes that indices count from zero and increment by one.

        Args:
            n: Number of already retrieved results.

        Returns:
            Next index to retrieve.
        """
        return n
