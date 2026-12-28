"""Phase 8 step 0 probes (D-072). Sets `llm.context` (full | hybrid) before any long run.

(i)  `timing`: a random-weight 16 x 512 trunk (8 heads, ReLU FFN 4d, pre-norm, SDPA causal,
     gradient checkpointing per block) runs one fine-tune step at micro-batch 1 in bf16: the short
     language pass, then the price pass over text + every numeric token, Huber on a per-token delta
     head, fused AdamW. Prints peak VRAM, s/article and the projected fine-tune hours vs the cap.
(ii) `edgar`: fetches the primary document of N recent 8-Ks for a few large-cap CIKs through the
     shared rate-limited HttpClient, extracts text with trafilatura, prints length, items, timing.

    python scripts/probe_llm_context.py timing
    python scripts/probe_llm_context.py edgar --n 20
"""

from __future__ import annotations

import argparse
import sys
import time

# Spec section 6.2: ~560 assets x 129 features + 169 market features.
N_ASSETS, N_FEAT, N_MARKET = 560, 129, 169


def build_trunk(layers: int, d: int, heads: int, vocab: int):
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d))

        def forward(self, x):
            b, t, _ = x.shape
            q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, heads, d // heads).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
            return x + self.ff(self.ln2(x))

    class Trunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.blocks = nn.ModuleList(Block() for _ in range(layers))
            self.ln = nn.LayerNorm(d)
            self.delta = nn.Linear(d, 1)
            self.pool = nn.Linear(d, d)

        def forward(self, x, ckpt: bool):
            for blk in self.blocks:
                x = checkpoint(blk, x, use_reentrant=False) if ckpt else blk(x)
            return self.ln(x)

    return Trunk()


def timing(args: argparse.Namespace) -> int:
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if not torch.cuda.is_available():
        print("no CUDA device; the probe needs the 5070")
        return 1
    dev = torch.device(f"cuda:{args.gpu}")
    torch.manual_seed(0)
    model = build_trunk(args.layers, args.d, args.heads, args.vocab).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    n_num = N_ASSETS * N_FEAT + N_MARKET if args.numeric is None else args.numeric
    print(
        f"{torch.cuda.get_device_name(dev)} | {n_params / 1e6:.1f}M params | "
        f"text {args.text} + numeric {n_num} = {args.text + n_num + 2} tokens"
    )

    def step() -> float:
        txt = torch.randint(0, args.vocab, (1, args.text + 2), device=dev)
        num = torch.randn(1, n_num, args.d, device=dev)  # stand-in for the numeric projection
        tgt = torch.randn(1, n_num, device=dev).clamp(-1, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lang = model(model.emb(txt), ckpt=True)  # language pass: numbers masked out = absent
            prefix = model.pool(lang.mean(1, keepdim=True))
            x = torch.cat([prefix, model.emb(txt), num], 1)  # price pass
            h = model(x, ckpt=True)[:, -n_num:]
            loss = F.huber_loss(model.delta(h).squeeze(-1).float().clamp(-1, 1), tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss.item()

    for backend in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION):
        try:
            torch.cuda.reset_peak_memory_stats(dev)
            with sdpa_kernel([backend]):
                step()  # warm-up
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                for _ in range(args.steps):
                    step()
                torch.cuda.synchronize(dev)
            s = (time.perf_counter() - t0) / args.steps
        except (RuntimeError, torch.OutOfMemoryError) as e:
            print(f"{backend.name}: FAILED {type(e).__name__}: {str(e).splitlines()[0][:160]}")
            torch.cuda.empty_cache()
            continue
        peak = torch.cuda.max_memory_allocated(dev) / 2**30
        hours = s * args.articles * args.epochs / 3600
        verdict = "fits" if hours <= args.cap_hours else "over the cap"
        print(
            f"{backend.name}: {s:.2f} s/article | peak {peak:.2f} GiB | "
            f"{args.articles} x {args.epochs} epochs = {hours:.1f} h "
            f"vs cap {args.cap_hours} h -> {verdict}"
        )
        return 0
    print("no SDPA backend ran: full context does not fit -> hybrid")
    return 0


def edgar(args: argparse.Namespace) -> int:
    import trafilatura

    from qt.collect.aliases import edgar_ua
    from qt.collect.http import HttpClient
    from qt.common import config

    settings = config.load()
    ua = edgar_ua(settings)
    cfg = settings.config.collect.edgar
    http = HttpClient(settings.config.collect.http)
    rows, t_all = [], time.perf_counter()
    try:
        for cik in args.ciks:
            j = http.get(
                cfg.submissions_url.format(cik=f"{cik:010d}"), headers={"User-Agent": ua}
            ).json()
            r = j["filings"]["recent"]
            picked = [i for i, f in enumerate(r["form"]) if f == "8-K"][
                : args.n // len(args.ciks) + 1
            ]
            for i in picked:
                acc = r["accessionNumber"][i].replace("-", "")
                url = (
                    f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{r['primaryDocument'][i]}"
                )
                t0 = time.perf_counter()
                html = http.get(url, headers={"User-Agent": ua}).text
                text = trafilatura.extract(html) or ""
                rows.append(
                    (
                        j["name"][:18],
                        r["acceptanceDateTime"][i][:16],
                        r["items"][i],
                        len(html),
                        len(text),
                        time.perf_counter() - t0,
                        text[:90].replace("\n", " "),
                    )
                )
                if len(rows) >= args.n:
                    break
            if len(rows) >= args.n:
                break
    finally:
        http.close()
    for name, acc_t, items, nh, nt, dt, head in rows:
        print(f"{name:18} {acc_t} items={items:12} html={nh:>7} text={nt:>6} {dt:.2f}s | {head}")
    empty = sum(1 for r in rows if r[4] < 200)
    took = time.perf_counter() - t_all
    print(
        f"{len(rows)} filings in {took:.1f}s ({len(rows) / took:.2f}/s incl. submissions); "
        f"{empty} with < 200 chars of text"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("timing")
    t.add_argument("--gpu", type=int, default=0)
    t.add_argument("--layers", type=int, default=16)
    t.add_argument("--d", type=int, default=512)
    t.add_argument("--heads", type=int, default=8)
    t.add_argument("--vocab", type=int, default=32_000)
    t.add_argument("--text", type=int, default=512, help="article BPE tokens")
    t.add_argument(
        "--numeric", type=int, default=None, help="numeric tokens (default: full layout)"
    )
    t.add_argument("--steps", type=int, default=3)
    t.add_argument("--articles", type=int, default=3000)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--cap-hours", type=float, default=48.0)
    e = sub.add_parser("edgar")
    e.add_argument("--n", type=int, default=20)
    e.add_argument("--ciks", type=int, nargs="+", default=[320193, 789019, 1318605, 19617, 34088])
    args = ap.parse_args(argv)
    return timing(args) if args.cmd == "timing" else edgar(args)


if __name__ == "__main__":
    sys.exit(main())
