import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from train import ce_losses, iter_batches, split_rows


def test_split_rows_whole_spread_contexts_no_overlap():
    n, c = 127 * 157 + 50, 127
    train, val = split_rows(n)
    assert len(np.intersect1d(train, val)) == 0 and len(train) + len(val) == n
    assert len(val) % c == 0 and (val[::c] % c == 0).all()  # whole contexts
    assert (np.diff(val.reshape(-1, c), axis=1) == 1).all()  # contiguous inside a context
    ctx_ids = val[::c] // c
    assert ctx_ids.max() - ctx_ids.min() > 100  # spread across the file, not one block
    assert len(val) / n <= 0.1 + 1e-9


def test_split_rows_caps_large_files():
    _, val = split_rows(127 * 80_000)
    assert len(val) <= 8192 and len(val) % 127 == 0


def test_ce_excludes_position0_and_identity_splice_is_exact():
    torch.manual_seed(0)
    model = GPT2LMHeadModel(
        GPT2Config(n_layer=2, n_head=2, n_embd=16, vocab_size=50, n_positions=16)
    ).eval()
    ids = torch.randint(0, 50, (6, 12))
    fns = {"clean": None, "id": lambda h: h.clone(), "zero": torch.zeros_like}
    r = ce_losses(model, ids, fns, 0, "cpu", bs=4)
    with torch.no_grad():
        lg = model(ids).logits[:, 1:-1]
    ref = torch.nn.functional.cross_entropy(lg.reshape(-1, 50), ids[:, 2:].reshape(-1))
    assert abs(r["clean"] - ref.item()) < 1e-5
    assert r["id"] == r["clean"] and r["zero"] != r["clean"]


def test_dead_fraction_na_when_unknown_or_undertrained():
    from sae import TopKSAE
    from train import dead_fraction

    m = TopKSAE(4, 8, 2)
    m.since_fired.copy_(torch.tensor([0, 0, 0, 0, 0, 0, 500.0, 500.0]))
    assert dead_fraction(m, {"dead_tokens": 100, "tokens_trained": 1000}, 7) == (0.25, 100)
    assert dead_fraction(m, {"dead_tokens": 100, "tokens_trained": 50}, 7) == (None, 100)
    assert dead_fraction(m, {}, 7)[0] is None  # no tokens_trained saved
    m.since_fired.fill_(float("nan"))
    assert dead_fraction(m, {"dead_tokens": 100, "tokens_trained": 1000}, 7)[0] is None


def test_iter_batches_one_epoch_covers_train_rows_once_and_shuffles():
    acts = np.arange(1000, dtype=np.float16)[:, None].repeat(3, 1)  # row i holds the value i
    train = np.setdiff1d(np.arange(1000), np.arange(100, 150))  # a held-out gap
    rows = [
        b[:, 0].long()
        for b in iter_batches(acts, train, 32, np.random.default_rng(0), "cpu", chunk_rows=300)
    ]
    assert all(len(b) == 32 for b in rows)
    seen = torch.cat(rows).numpy()
    assert len(np.unique(seen)) == len(seen)  # no row twice in an epoch
    assert np.isin(seen, train).all()  # never a held-out row
    assert len(seen) >= len(train) - 4 * 32  # at most one partial batch dropped per chunk
    assert not (np.diff(seen) > 0).all()  # shuffled, not file order
