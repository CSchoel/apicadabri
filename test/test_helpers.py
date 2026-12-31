"""Tests for helper methods and classes."""

import pytest
from pytest_mock import MockerFixture

from apicadabri.helpers import BufferedOrderer


class TestBufferedOrderer:
    """Tests the `BufferedOrder` class."""

    @pytest.mark.asyncio
    async def test_empty(self) -> None:
        """Hypothesis: Retrieving from an empty orderer returns an empty list."""
        orderer = BufferedOrderer()
        assert await orderer.retrieve_next_in_line() == []

    @pytest.mark.asyncio
    async def test_single_next(self) -> None:
        """Hypothesis: Retrieving the next expected item yields only that item."""
        orderer = BufferedOrderer()
        orderer.insert_in_order(0, "foo")
        assert await orderer.retrieve_next_in_line() == ["foo"]

    @pytest.mark.asyncio
    async def test_single_next_nothing_left(self) -> None:
        """Hypothesis: Retrieving again after last element yields empty list."""
        orderer = BufferedOrderer()
        orderer.insert_in_order(0, "foo")
        await orderer.retrieve_next_in_line()
        assert await orderer.retrieve_next_in_line() == []

    @pytest.mark.asyncio
    async def test_single_not_next(self) -> None:
        """Hypothesis: Retrieving next returns empty list if next is not found."""
        orderer = BufferedOrderer()
        orderer.insert_in_order(1, "foo")
        assert await orderer.retrieve_next_in_line() == []

    @pytest.mark.asyncio
    async def test_multiple_next(self) -> None:
        """Hypothesis: Retrieving multiple next expected items works."""
        orderer = BufferedOrderer()
        orderer.insert_in_order(0, "foo")
        orderer.insert_in_order(1, "bar")
        assert await orderer.retrieve_next_in_line() == ["foo", "bar"]

    @pytest.mark.asyncio
    async def test_multiple_next_unordered(self) -> None:
        """Hypothesis: Retrieving multiple elements that were inserted out of order works."""
        orderer = BufferedOrderer()
        orderer.insert_in_order(1, "bar")
        orderer.insert_in_order(0, "foo")
        assert await orderer.retrieve_next_in_line() == ["foo", "bar"]

    @pytest.mark.asyncio
    async def test_delayed_first(self, mocker: MockerFixture) -> None:
        """Waiting for the first result shouldn't repeatedly key the buffered indices."""
        orderer = BufferedOrderer()
        key = mocker.spy(orderer, "sorting_key")
        size = 1024
        for i in range(1, size):
            orderer.insert_in_order(i, i)
            assert await orderer.retrieve_next_in_line() == []
        assert orderer.current_index() == 1
        orderer.insert_in_order(0, 0)
        assert await orderer.retrieve_next_in_line() == list(range(size))
        assert orderer.n_retrieved == size
        assert orderer.current_index() is None
        assert key.call_count <= size

    @pytest.mark.asyncio
    async def test_sparse_indices(self) -> None:
        """Closing one gap leaves any later gap intact."""
        orderer = BufferedOrderer()
        orderer.insert_in_order(10**12, None)
        orderer.insert_in_order(2, "two")
        orderer.insert_in_order(0, None)
        assert await orderer.retrieve_next_in_line() == [None]
        assert orderer.current_index() == 2
        orderer.insert_in_order(1, "one")
        assert await orderer.retrieve_next_in_line() == ["one", "two"]
        assert orderer.current_index() == 10**12
        assert orderer.n_retrieved == 3

    @pytest.mark.asyncio
    async def test_duplicate_index(self) -> None:
        """The last duplicate comes first, leaving the older result at the front."""
        orderer = BufferedOrderer()
        first, last = object(), object()
        orderer.insert_in_order(1, first)
        orderer.insert_in_order(2, None)
        orderer.insert_in_order(1, last)
        orderer.insert_in_order(0, None)
        assert await orderer.retrieve_next_in_line() == [None, last]
        assert orderer.current_index() == 1
        assert await orderer.retrieve_next_in_line() == []
        assert orderer.buffer == [(2, None), (1, first)]

    @pytest.mark.asyncio
    async def test_late_result(self) -> None:
        """An index already retrieved still blocks the next result."""
        orderer = BufferedOrderer()
        orderer.insert_in_order(0, "first")
        assert await orderer.retrieve_next_in_line() == ["first"]
        orderer.insert_in_order(1, "second")
        orderer.insert_in_order(0, "late")
        assert await orderer.retrieve_next_in_line() == []
        assert orderer.current_index() == 0
        assert orderer.n_retrieved == 1

    @pytest.mark.asyncio
    async def test_buffer_remains_sorted(self) -> None:
        """A reference to the sorted buffer reflects later inserts and retrievals."""
        orderer = BufferedOrderer()
        orderer.insert_in_order(1, "one")
        orderer.insert_in_order(3, "three")
        buffer = orderer.buffer
        assert buffer == [(3, "three"), (1, "one")]
        orderer.insert_in_order(0, "zero")
        assert await orderer.retrieve_next_in_line() == ["zero", "one"]
        assert buffer == [(3, "three")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("replacement", [[], [(0, "new")]])
    async def test_replace_buffer(self, replacement: list[tuple[int, str]]) -> None:
        """Assigning a buffer replaces pending results even before the first read."""
        orderer = BufferedOrderer()
        orderer.insert_in_order(1, "old")
        orderer.buffer = replacement
        if replacement:
            assert orderer.current_index() == 0
            assert await orderer.retrieve_next_in_line() == ["new"]
        else:
            assert orderer.current_index() is None
            orderer.insert_in_order(0, "zero")
            assert await orderer.retrieve_next_in_line() == ["zero"]
        assert orderer.buffer is replacement
        assert replacement == []
