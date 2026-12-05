import torch

from sae import TopKSAE

D, N, K = 16, 64, 4


def make():
    torch.manual_seed(0)
    m = TopKSAE(D, N, K)
    x = torch.randn(32, D) * 3 + 1
    m.set_normalization(x)
    return m, x


def test_shapes_and_k_nonzeros():
    m, x = make()
    x_hat, z = m(x)
    assert x_hat.shape == x.shape and z.shape == (32, N)
    assert ((z != 0).sum(-1) <= K).all() and (z >= 0).all()
    assert ((z > 0).sum(-1) == K).float().mean() > 0.5  # relu may zero some of the k


def test_exactly_k_nonzeros_when_preacts_positive():
    m, x = make()
    with torch.no_grad():
        m.b_enc.fill_(100.0)  # forces every kept pre-activation positive
    _, z = m(x)
    assert ((z != 0).sum(-1) == K).all()


def test_projected_grad_is_orthogonal_and_columns_unit_norm_after_normalize():
    m, x = make()
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    x_hat, _ = m(x)
    (x_hat - x).pow(2).mean().backward()
    m.project_decoder_grad()
    par = (m.W_dec.grad * m.W_dec).sum(0)
    assert par.abs().max() < 1e-6
    opt.step()
    m.normalize_decoder()
    assert torch.allclose(m.W_dec.norm(dim=0), torch.ones(N), atol=1e-5)


def test_save_load_roundtrip(tmp_path):
    m, x = make()
    m.save(tmp_path / "sae.pt")
    m2 = TopKSAE.load(tmp_path / "sae.pt", "cpu")
    for a, b in zip(m(x), m2(x)):
        assert torch.equal(a, b)


def test_forward_matches_formula():
    m, x = make()
    with torch.no_grad():
        m.b_pre.copy_(torch.randn(D))
        m.b_enc.copy_(torch.randn(N))
    pre = ((x - m.mean) / m.scale - m.b_pre) @ m.W_enc.T + m.b_enc
    v, i = pre.topk(K, -1)
    z = torch.zeros_like(pre).scatter(-1, i, v.relu())
    ref = (z @ m.W_dec.T + m.b_pre) * m.scale + m.mean
    assert m.scale != 1 and m.mean.abs().sum() > 0
    x_hat, z2 = m(x)
    assert torch.allclose(x_hat, ref, atol=1e-5) and torch.equal(z2, z)


def _aux(m, x, dead, k_aux):
    x_hat, _, pre = m.forward_pre(x)
    return m.auxk_loss(x, x_hat, pre, dead, k_aux)


def test_auxk_zero_when_nothing_dead():
    m, x = make()
    assert _aux(m, x, torch.zeros(N, dtype=torch.bool), 512).item() == 0.0


def test_auxk_matches_reference_when_k_aux_exceeds_n_dead():
    m, x = make()
    dead = torch.zeros(N, dtype=torch.bool)
    dead[:8] = True
    xn = (x - m.mean) / m.scale
    pre = (xn - m.b_pre) @ m.W_enc.T + m.b_enc
    v, i = pre.topk(K, -1)
    z = torch.zeros_like(pre).scatter(-1, i, v.relu())
    e = (xn - (z @ m.W_dec.T + m.b_pre)).detach()
    z_aux = torch.zeros_like(pre)
    z_aux[:, :8] = pre[:, :8].relu()  # k_aux=16 > 8 dead: all dead latents are used
    e_hat = z_aux @ m.W_dec.T
    ref = ((e_hat - e) ** 2).mean() / ((e - e.mean(0)) ** 2).mean()
    loss = _aux(m, x, dead, 16)
    assert torch.allclose(loss, ref, atol=1e-6) and loss.item() > 0
    loss.backward()
    assert m.W_dec.grad[:, :8].abs().sum() > 0
    assert m.W_dec.grad[:, 8:].abs().sum() == 0


def test_auxk_k_aux_below_n_dead_uses_top_k_aux_dead_latents():
    m, x = make()
    dead = torch.zeros(N, dtype=torch.bool)
    dead[:8] = True
    xn = (x - m.mean) / m.scale
    pre = (xn - m.b_pre) @ m.W_enc.T + m.b_enc
    v, i = pre.topk(K, -1)
    z = torch.zeros_like(pre).scatter(-1, i, v.relu())
    e = (xn - (z @ m.W_dec.T + m.b_pre)).detach()
    av, ai = pre[:, :8].topk(3, -1)  # k_aux=3 < 8 dead
    z_aux = torch.zeros_like(pre).scatter(-1, ai, av.relu())
    ref = (((z_aux @ m.W_dec.T) - e) ** 2).mean() / ((e - e.mean(0)) ** 2).mean()
    assert torch.allclose(_aux(m, x, dead, 3), ref, atol=1e-6)
    assert not torch.allclose(_aux(m, x, dead, 3), _aux(m, x, dead, 8))


def test_load_old_checkpoint_without_since_fired(tmp_path):
    m, x = make()
    sd = {k: v for k, v in m.state_dict().items() if k != "since_fired"}
    torch.save({"config": m.config, "state_dict": sd}, tmp_path / "old.pt")
    m2 = TopKSAE.load(tmp_path / "old.pt", "cpu")
    assert m2.since_fired.isnan().all()
    assert torch.equal(m(x)[0], m2(x)[0])


def test_groups_validation():
    import pytest

    for bad in ([], [N - 1], [32, 16, N], [16, 16, N], [0, N], [16, N + 1]):
        with pytest.raises(ValueError):
            TopKSAE(D, N, K, groups=bad)
    assert TopKSAE(D, N, K, groups=[8, 24, N]).config["groups"] == [8, 24, N]


def test_prefix_decode_matches_naive_slicing():
    m, x = make()
    z = m.encode(x)
    ends = [8, 24, N]
    for hi, got in zip(ends, m.prefix_decode(z, ends)):
        zz = torch.zeros_like(z)
        zz[:, :hi] = z[:, :hi]
        assert torch.allclose(got, m.decode(zz), atol=1e-5)


def test_single_group_equals_flat_decode():
    m, x = make()
    z = m.encode(x)
    (only,) = m.prefix_decode(z, [N])
    assert torch.equal(only, m.decode(z))
    assert torch.equal(
        m.matryoshka_loss(x)[0], torch.nn.functional.mse_loss(m._norm(m(x)[0]), m._norm(x))
    )


def test_matryoshka_loss_is_mean_over_prefixes():
    m, x = make()
    m2 = TopKSAE(D, N, K, groups=[8, 24, N])
    m2.load_state_dict(m.state_dict())
    loss, recons, _, _ = m2.matryoshka_loss(x)
    zz = m2.encode(x)
    want = (
        sum(torch.nn.functional.mse_loss(m2._norm(r), m2._norm(x)) for r in m2.prefix_decode(zz))
        / 3
    )
    assert torch.allclose(loss, want, atol=1e-6) and len(recons) == 3


def test_groups_roundtrip_and_old_checkpoint_loads_flat(tmp_path):
    m = TopKSAE(D, N, K, groups=[8, 24, N])
    m.save(tmp_path / "a.pt")
    assert TopKSAE.load(tmp_path / "a.pt").config["groups"] == [8, 24, N]
    ck = torch.load(tmp_path / "a.pt")
    del ck["config"]["groups"]
    torch.save(ck, tmp_path / "old.pt")
    old = TopKSAE.load(tmp_path / "old.pt")
    assert old.config.get("groups") is None
