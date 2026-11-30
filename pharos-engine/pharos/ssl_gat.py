"""Synthetic-voice detector back-end: a graph-attention network on top of the fine-tuned XLS-R representation (the 'SSL + AASIST' branch of the design).

AASIST (Jung et al., 2022) models a spoofed utterance as two graphs built on the same feature map, a SPECTRAL graph (nodes = frequency bins) and a TEMPORAL graph (nodes = time
frames), refines each with graph-attention layers and graph pooling, then lets the two graphs and a learned MASTER node exchange information in heterogeneous graph-attention
layers before a max/mean read-out; SSL-AASIST (Tak et al., 2022) puts a wav2vec 2.0 front end under it. This file is a compact re-implementation of that structure for the
2 s windows the engine scores (not the authors' code, not trained or benchmarked here: it exists so the Colab notebook 08 can train it on the same data as notebook 05 and
report an EER next to the plain XLS-R head). The engine never uses it unless a checkpoint of kind 'xlsr-gat' is supplied (pharos.acoustic.load_detector).

    SSLGraphNet(source)  ==  SSLNet with the pooling-MLP head replaced by GraphBackend;  forward(wav (B, T)) -> logit, HIGH = human (same convention as every detector here)"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .acoustic import SSLNet


class GAL(nn.Module):
    """graph attention layer: the attention between two nodes comes from the product of their features (as in AASIST), then a projection plus a residual"""
    def __init__(self, d_in, d_out, temp=1.0, drop=0.2):
        super().__init__()
        self.att, self.proj, self.res, self.bn, self.temp, self.drop = nn.Linear(d_in, 1), nn.Linear(d_in, d_out), nn.Linear(d_in, d_out), nn.BatchNorm1d(d_out), temp, nn.Dropout(drop)

    def forward(self, x):                                                   # (B, N, D)
        pair = self.drop(x).unsqueeze(2) * x.unsqueeze(1)                    # (B, N, N, D)
        a = torch.softmax(torch.tanh(self.att(pair)).squeeze(-1) / self.temp, dim=-1)
        h = self.proj(a @ x) + self.res(x)
        return F.selu(self.bn(h.transpose(1, 2)).transpose(1, 2))


class GraphPool(nn.Module):
    """keep the highest-scoring fraction of the nodes (learned score), weighted by that score"""
    def __init__(self, d, ratio):
        super().__init__(); self.score, self.ratio = nn.Linear(d, 1), ratio

    def forward(self, x):
        s = torch.sigmoid(self.score(x)); k = max(1, int(x.shape[1] * self.ratio))
        idx = s.squeeze(-1).topk(k, dim=1).indices.unsqueeze(-1).expand(-1, -1, x.shape[2])
        return torch.gather(x * s, 1, idx)


class HeteroGAL(nn.Module):
    """spectral nodes, temporal nodes and a master node attend to each other; one attention vector per (source type, target type) pair and per-type projections"""
    def __init__(self, d, temp=1.0):
        super().__init__()
        self.att = nn.ModuleList([nn.Linear(d, 1) for _ in range(4)])                                     # (s,s) (s,t) (t,s) (t,t)
        self.proj, self.res = nn.ModuleList([nn.Linear(d, d) for _ in range(2)]), nn.ModuleList([nn.Linear(d, d) for _ in range(2)])
        self.m_att, self.m_proj, self.m_res, self.temp = nn.Linear(d, 1), nn.Linear(d, d), nn.Linear(d, d), temp
        self.bn_s, self.bn_t = nn.BatchNorm1d(d), nn.BatchNorm1d(d)

    def forward(self, xs, xt, m):
        ns = xs.shape[1]; x = torch.cat([xs, xt], 1)                                                       # (B, N, d)
        P = x.unsqueeze(2) * x.unsqueeze(1)
        top = torch.cat([self.att[0](P[:, :ns, :ns]), self.att[1](P[:, :ns, ns:])], 2)
        bot = torch.cat([self.att[2](P[:, ns:, :ns]), self.att[3](P[:, ns:, ns:])], 2)
        a = torch.softmax(torch.tanh(torch.cat([top, bot], 1).squeeze(-1)) / self.temp, dim=-1)           # (B, N, N)
        h = a @ x
        hs = self.proj[0](h[:, :ns]) + self.res[0](xs); ht = self.proj[1](h[:, ns:]) + self.res[1](xt)
        ma = torch.softmax(self.m_att(m * x).squeeze(-1), dim=-1)                                          # the master node reads every node
        m2 = self.m_proj(ma.unsqueeze(1) @ x) + self.m_res(m)
        return F.selu(self.bn_s(hs.transpose(1, 2)).transpose(1, 2)), F.selu(self.bn_t(ht.transpose(1, 2)).transpose(1, 2)), m2


class GraphBackend(nn.Module):
    def __init__(self, d_in=1024, f_nodes=64, c=16, d=32, ratio=0.64):
        super().__init__()
        self.inp, self.bn_in = nn.Linear(d_in, f_nodes), nn.BatchNorm1d(f_nodes)
        self.conv = nn.Sequential(nn.Conv2d(1, c, 3, padding=1), nn.BatchNorm2d(c), nn.SELU(), nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.SELU())
        self.gal_s, self.gal_t = GAL(c, d), GAL(c, d)
        self.pool_s, self.pool_t = GraphPool(d, ratio), GraphPool(d, ratio)
        self.master = nn.Parameter(torch.randn(1, 1, d) * 0.1)
        self.hs1, self.hs2 = HeteroGAL(d), HeteroGAL(d)                                                    # two heterogeneous layers, as in AASIST (two branches there; one chain here)
        self.out = nn.Linear(5 * d, 1)

    def forward(self, h):                                                                                  # h: (B, T, D) layer-weighted SSL features
        x = F.selu(self.bn_in(self.inp(h).transpose(1, 2)).transpose(1, 2))                                # (B, T, F)
        e = self.conv(x.transpose(1, 2).unsqueeze(1))                                                      # (B, c, F, T): the 'spectro-temporal map'
        es, et = e.abs().amax(3).transpose(1, 2), e.abs().amax(2).transpose(1, 2)                          # spectral nodes (B, F, c), temporal nodes (B, T, c)
        gs, gt = self.pool_s(self.gal_s(es)), self.pool_t(self.gal_t(et))
        m = self.master.expand(h.shape[0], -1, -1)
        a, b, m = self.hs1(gs, gt, m); gs, gt = gs + a, gt + b
        a, b, m = self.hs2(gs, gt, m); gs, gt = gs + a, gt + b
        r = torch.cat([gs.abs().amax(1), gs.mean(1), gt.abs().amax(1), gt.mean(1), m.squeeze(1)], dim=1)
        return self.out(r).squeeze(-1)                                                                     # HIGH = human


class SSLGraphNet(SSLNet):
    """XLS-R + learned layer weights (as SSLNet) + the graph back-end instead of mean/std pooling and an MLP"""
    def __init__(self, source="facebook/wav2vec2-xls-r-300m", pretrained=True, **gk):
        super().__init__(source, pretrained)
        self.head = GraphBackend(d_in=self.ssl.config.hidden_size, **gk)

    def forward(self, wav):
        wav = (wav - wav.mean(1, keepdim=True)) / (wav.std(1, keepdim=True) + 1e-5)
        hs = self.ssl(wav, output_hidden_states=True).hidden_states
        w = torch.softmax(self.layer_w, 0)
        return self.head(sum(wi * h for wi, h in zip(w, hs)))


def selftest():
    torch.manual_seed(0)
    g = GraphBackend(d_in=32, f_nodes=16, c=4, d=8)
    x = torch.randn(3, 20, 32); y = g(x); assert y.shape == (3,); y.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in g.parameters() if p.grad is not None)
    # it must be able to learn: 'human' windows have bursty features over time, 'spoof' windows are smooth
    g = GraphBackend(d_in=16, f_nodes=8, c=4, d=8); opt = torch.optim.Adam(g.parameters(), 3e-3)
    def batch(n=32):
        lab = (torch.rand(n) < 0.5).float(); base = torch.randn(n, 1, 16)
        noise = torch.randn(n, 24, 16) * (0.1 + 1.2 * lab.view(-1, 1, 1))
        return base + noise, lab
    for _ in range(250):
        xb, yb = batch(); loss = F.binary_cross_entropy_with_logits(g(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
    g.eval(); xb, yb = batch(200)
    with torch.no_grad(): acc = float(((g(xb) > 0).float() == yb).float().mean())
    assert acc > 0.9, acc
    try:
        from transformers import Wav2Vec2Config
        cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, conv_dim=(16, 16), conv_stride=(5, 4), conv_kernel=(10, 4), num_feat_extract_layers=2,
                             do_stable_layer_norm=True, feat_extract_norm="layer", num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=2)
        net = SSLGraphNet(cfg, f_nodes=16, c=4, d=8); out = net(torch.randn(3, 16000)); assert out.shape == (3,); out.sum().backward()
    except ImportError: print("(transformers missing: SSL check skipped)")
    print("ssl_gat selftest ok (learned toy task, accuracy %.2f)" % acc)


if __name__ == "__main__":
    selftest()
