import torch

from explore import merge_topk, render_html


def test_chunked_merge_equals_global_topk():
    torch.manual_seed(0)
    z = torch.rand(1000, 7)  # (rows, features)
    k = 5
    vals = torch.full((7, k), -1.0)
    idx = torch.full((7, k), -1, dtype=torch.long)
    for s in range(0, 1000, 130):
        c = z[s : s + 130]
        v, i = c.T.topk(min(k, len(c)), dim=1)
        vals, idx = merge_topk(vals, idx, v, i + s, k)
    ref = z.T.topk(k, dim=1)
    assert torch.equal(vals, ref.values) and torch.equal(idx, ref.indices)


def test_render_html_escapes_tokens():
    f = [
        {
            "id": 3,
            "freq": 0.01,
            "examples": [
                {
                    "tokens": ["<script>alert(1)</script>", " a&b", '"q"\n'],
                    "acts": [0.0, 1.0, 0.5],
                    "hit": 1,
                }
            ],
        }
    ]
    page = render_html(f)
    assert "<script>" not in page and "&lt;script&gt;" in page and "a&amp;b" in page
    assert 'title="1.000"' in page and "Feature 3" in page


def test_chunk_topk_one_slot_per_context():
    from explore import ROWS, chunk_topk

    z = torch.zeros(2, ROWS, 3)
    z[0, :20, :] = torch.rand(20, 3) + 5  # context 0 has many high rows
    z[1, 7, :] = 1.0
    v, ids = chunk_topk(z, 10, k=2)
    for f in range(3):
        assert sorted((ids[f] // ROWS).tolist()) == [10, 11]
    assert (ids[:, 0] % ROWS == z[0].argmax(0)).all() and v[:, 0].min() > 5
