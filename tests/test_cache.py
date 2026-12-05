from cache import pack


def test_pack_chunks_with_eos_and_drops_remainder():
    docs = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
    # stream: 1 2 3 E 4 5 E 6 7 8 9 E  -> chunks of 4, nothing left over
    assert list(pack(docs, 4, eos=0)) == [[1, 2, 3, 0], [4, 5, 0, 6], [7, 8, 9, 0]]
    assert list(pack([[1, 2]], 4, eos=0)) == []
