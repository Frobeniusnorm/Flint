"""Idiomatic PyTorch NAFNet (structure of the official implementation) for
timing and memory comparison with Flint: same configs, NCHW, float32."""
import argparse, time, torch, torch.nn as nn, torch.nn.functional as F
class LayerNorm2d(nn.Module):
    def __init__(s, c, eps=1e-6):
        super().__init__(); s.w = nn.Parameter(torch.ones(c)); s.b = nn.Parameter(torch.zeros(c)); s.eps = eps
    def forward(s, x):
        mu = x.mean(1, keepdim=True); var = (x - mu).pow(2).mean(1, keepdim=True)
        return (x - mu) / (var + s.eps).sqrt() * s.w.view(1, -1, 1, 1) + s.b.view(1, -1, 1, 1)
class SimpleGate(nn.Module):
    def forward(s, x): a, b = x.chunk(2, dim=1); return a * b
class NAFBlock(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.conv1 = nn.Conv2d(c, 2 * c, 1); s.conv2 = nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c); s.conv3 = nn.Conv2d(c, c, 1)
        s.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1)); s.sg = SimpleGate()
        s.conv4 = nn.Conv2d(c, 2 * c, 1); s.conv5 = nn.Conv2d(c, c, 1)
        s.norm1 = LayerNorm2d(c); s.norm2 = LayerNorm2d(c)
        s.beta = nn.Parameter(torch.zeros(1, c, 1, 1)); s.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
    def forward(s, inp):
        x = s.sg(s.conv2(s.conv1(s.norm1(inp)))); x = s.conv3(x * s.sca(x)); y = inp + x * s.beta
        x = s.conv5(s.sg(s.conv4(s.norm2(y)))); return y + x * s.gamma
class NAFNet(nn.Module):
    def __init__(s, width, enc, middle, dec):
        super().__init__()
        s.intro = nn.Conv2d(3, width, 3, padding=1); s.ending = nn.Conv2d(width, 3, 3, padding=1)
        s.encoders, s.downs, s.ups, s.decoders = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c = width
        for n in enc:
            s.encoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)])); s.downs.append(nn.Conv2d(c, 2 * c, 2, 2)); c *= 2
        s.middle = nn.Sequential(*[NAFBlock(c) for _ in range(middle)])
        for n in dec:
            s.ups.append(nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2))); c //= 2
            s.decoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
    def forward(s, inp):
        x = s.intro(inp); skips = []
        for e, d in zip(s.encoders, s.downs): x = e(x); skips.append(x); x = d(x)
        x = s.middle(x)
        for u, d, sk in zip(s.ups, s.decoders, skips[::-1]): x = d(u(x) + sk)
        return s.ending(x) + inp
PRESETS = {"tiny": (16, [1]*4, 1, [1]*4), "small": (32, [1]*4, 1, [1]*4),
           "sidd32": (32, [2, 2, 4, 8], 12, [2]*4), "sidd64": (64, [2, 2, 4, 8], 12, [2]*4)}
ap = argparse.ArgumentParser(); ap.add_argument("--preset", default="tiny"); ap.add_argument("--size", type=int, default=256)
ap.add_argument("--batch-size", type=int, default=1); ap.add_argument("--iters", type=int, default=10); ap.add_argument("--train", action="store_true")
a = ap.parse_args()
dev = "cuda"; m = NAFNet(*PRESETS[a.preset]).to(dev)
print(f"PyTorch NAFNet {a.preset}: {sum(p.numel() for p in m.parameters())} parameters")
x = torch.rand(a.batch_size, 3, a.size, a.size, device=dev); y = torch.rand_like(x)
opt = torch.optim.Adam(m.parameters(), 1e-3, betas=(0.9, 0.9), eps=1e-8)
def step():
    if a.train:
        opt.zero_grad(); mse = (m(x) - y).pow(2).flatten(1).mean(1)
        (10 / 2.302585 * torch.log(mse + 1e-8).mean()).backward(); opt.step()
    else:
        with torch.no_grad(): m(x)
    torch.cuda.synchronize()
times = []
for i in range(a.iters + 2):
    t = time.perf_counter(); step(); times.append((time.perf_counter() - t) * 1000)
print(f"first {times[0]:.0f} ms, average {sum(times[2:]) / a.iters:.1f} ms per {'train step' if a.train else 'forward'}, "
      f"torch max allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")
