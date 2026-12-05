import torch

from sae import TopKSAE

D, N, K = 16, 64, 4


def make():
    torch.manual_seed(0)
    m = TopKSAE(D, N, K)
    x = torch.randn(32, D) * 3 + 1
    m.set_normalization(x)
    m.init_b_pre(x)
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


def test_decoder_unit_norm_after_step_with_projection():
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


def test_auxk_zero_when_nothing_dead():
    m, x = make()
    assert m.auxk_loss(x, torch.zeros(N, dtype=torch.bool)).item() == 0.0


def test_auxk_positive_and_trains_dead_latents():
    m, x = make()
    dead = torch.zeros(N, dtype=torch.bool)
    dead[:8] = True
    loss = m.auxk_loss(x, dead, k_aux=4)
    assert loss.item() > 0
    loss.backward()
    assert m.W_dec.grad[:, :8].abs().sum() > 0
    assert m.W_dec.grad[:, 8:].abs().sum() == 0
