"""The policy: the reader's read-out tokens and the hand's tokens in a 175-token self-attention, then 121 action logits
(discards and riichi per slot, kans per kind, calls by the best discard after them)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from mjagents_pxr.features.layout import DP_SLOT_F, HAS_RED, RED_SLOT
from mjagents_pxr.game.tiles import SLOT_KINDS
from mjagents_pxr.model.layers import EMPTY, NEG, REL_BUCKETS, SEATS, TILE_TABLE, TILES, Block, RMSNorm, kind_class
from mjagents_pxr.model.reader import Reader

if TYPE_CHECKING:
    from mjagents_pxr.features.batch import InputSpec

N_SLOTS = 37                                    # 34 kinds + 3 red fives
N_REACT, N_CALL = 10, 8                         # reaction rows, chi / pon rows
GLOB_F0 = 35 + N_REACT * 5 + N_REACT * 6 + 13   # global token inputs without dp_hand (4)
HAND_TILE, GLOBAL, RO_KIND, RO_SEAT = 0, 1, 2, 3    # token types
N_TOK = TILES + 1 + SEATS * (TILES + 1)


def _rel_tokens() -> tuple[Tensor, Tensor, Tensor]:
    """(175, 175) tile relation, relative seat and token-type pair of the tokens (hand, global, kinds, seats)."""
    kinds = torch.cat([torch.arange(TILES), torch.tensor([-1]), torch.arange(TILES).repeat(SEATS),
                       torch.full((SEATS,), -1)])
    seat = torch.cat([torch.zeros(TILES + 1, dtype=torch.long), torch.arange(SEATS).repeat_interleave(TILES),
                      torch.arange(SEATS)])
    typ = torch.cat([torch.full((TILES,), HAND_TILE), torch.tensor([GLOBAL]), torch.full((SEATS * TILES,), RO_KIND),
                     torch.full((SEATS,), RO_SEAT)])
    rel = torch.full((N_TOK, N_TOK), EMPTY, dtype=torch.long)
    k = kinds >= 0
    rel[k[:, None] & k[None]] = TILE_TABLE[kinds.clamp(min=0)[:, None], kinds.clamp(min=0)[None]][k[:, None] & k[None]]
    return rel, (seat[:, None] - seat[None]) % SEATS, typ[:, None] * 4 + typ[None]


class Policy(nn.Module):
    """The policy; `config` holds the constructor's arguments."""

    pad_to = 256              # read-out decisions padded to a multiple of this (few compiled shapes)
    reader_w = (1.0, 1.0, 1.0, 1.0)     # weights of the reader's head losses (counts, tenpai, waits, payment)

    def __init__(self, d: int, heads: int, hand_layers: int, rounds: int, tau: float, reader: dict, wait_pts: bool,
                 dp_mode: str) -> None:
        """tau: a call's softmax temperature over the discards after it; wait_pts, dp_mode: the InputSpec."""
        super().__init__()
        self.wait_pts, self.dp_mode = wait_pts, dp_mode
        self.row_in = self.spec.row_f
        row_f = self.row_in + DP_SLOT_F
        own_f, glob_f = 19 + 2 * row_f, GLOB_F0 + 4
        self.rd = Reader(**reader)
        self.config = dict(d=d, heads=heads, hand_layers=hand_layers, rounds=rounds, tau=tau, reader=self.rd.config,
                           wait_pts=wait_pts, dp_mode=dp_mode)
        dr, self.tau, self.heads = self.rd.d, tau, heads
        E = nn.Embedding
        self.own_in, self.glob_in, self.kind_emb = nn.Linear(own_f, d), nn.Linear(glob_f, d), E(11, d)
        self.hand_blocks = nn.ModuleList(Block(d, heads) for _ in range(hand_layers))
        self.hand_rel = nn.ModuleList(E(REL_BUCKETS, heads) for _ in range(hand_layers))
        self.hand_data = nn.ModuleList(nn.Linear(4, heads, bias=False) for _ in range(hand_layers))
        self.ro_kind, self.ro_seat, self.seat5 = nn.Linear(dr, d), nn.Linear(dr, d), nn.Linear(5, d, bias=False)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(rounds))
        self.t_rel = nn.ModuleList(E(REL_BUCKETS, heads) for _ in range(rounds))
        self.t_seat = nn.ModuleList(E(SEATS, heads) for _ in range(rounds))
        self.t_pair = nn.ModuleList(E(16, heads) for _ in range(rounds))
        self.norm = RMSNorm(d)
        self.kan_head, self.glob_head = nn.Linear(d, 1), nn.Linear(d, 5)
        self.tr_in, self.tr_call = nn.Linear(row_f, d), E(5, d)
        self.tr_ffn = nn.Sequential(RMSNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.tr_norm = RMSNorm(d)
        self.b_head, self.r_head = nn.Linear(d, 1), nn.Linear(d, 1)
        self.call_mlp = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        for name, m in self.named_modules():
            if not name.startswith("rd") and isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        rel35 = torch.full((TILES + 1, TILES + 1), EMPTY, dtype=torch.long)
        rel35[:TILES, :TILES] = TILE_TABLE
        rel, srel, pair = _rel_tokens()
        for k, v in (("kind_cls", kind_class(torch.arange(TILES))), ("rel35", rel35), ("rel175", rel),
                     ("seat175", srel), ("pair175", pair), ("slot_kind", torch.tensor(SLOT_KINDS)),
                     ("red_slot", torch.as_tensor(RED_SLOT).clamp(min=0)), ("has_red", torch.as_tensor(HAS_RED))):
            self.register_buffer(k, v, persistent=False)

    @property
    def spec(self) -> InputSpec:
        """The computed inputs this model takes."""
        from mjagents_pxr.features.batch import InputSpec
        return InputSpec(self.wait_pts, self.dp_mode)

    # ----- the reader
    def read_part(self, bt: dict, pre: tuple | None = None) -> dict:
        """The reader's losses, read-out tokens and predicted wall; pre: the event loop's states computed already."""
        rd, dev = self.rd, bt["rb"].device
        sc, P, R = rd.run(bt["ctx"], bt["ev"], bt.get("_sc")) if pre is None else pre
        ctx, rb, rt, ro = bt["ctx"], bt["rb"], bt["rt"], bt["ro"]
        M = rb.shape[0]
        Mp = -(-M // self.pad_to) * self.pad_to
        g = torch.cat([torch.arange(M, device=dev), torch.full((Mp - M,), M - 1, device=dev)])
        st = rd.state_at(sc, P, R, ctx, rb[g], rt[g] if pre is None else None)
        kinds, seats = rd.read_fn(st, ro[g], bt["own"][g], bt["vis"][g], bt["live"][g], bt["drawn"][g],
                                  bt["dkind"][g])
        kinds, seats = kinds[:M], seats[:M]
        unseen = (4 - bt["vis"] - bt["own"]).clamp(0, 4)                      # (M, 34)
        out = rd.losses(kinds[:, 1:], unseen, bt["hand"], bt["melds"], bt["ten"], bt["waits"], bt["shan"], bt["pay"],
                        self.reader_w)
        lp = out.pop("lp")
        with torch.no_grad():                                                  # predicted wall
            p = lp.exp()                                                       # (M, 3, 34, 5)
            eh = (p * torch.arange(5, device=dev, dtype=p.dtype)).sum(-1).sum(1)
            ew = (unseen.float() - eh).clamp(min=0)                            # (M, 34)
        return {"kinds": kinds, "seats": seats, "p_cnt": p, "unseen": unseen, "ew": ew, **out}

    # ----- the DP's columns
    def dp_columns(self, bt: dict) -> tuple[Tensor, Tensor]:
        """The batch's dp_rows (M, 37, DP_SLOT_F) and dp_hand (M, 4), checked against the model's InputSpec."""
        spec = bt.get("_spec")
        if spec != self.spec:
            raise ValueError(f"the batch was built for {spec}, the model takes {self.spec} (features.batch.collate)")
        if "dp_rows" not in bt or "dp_hand" not in bt:
            raise ValueError("the batch lacks dp_rows / dp_hand (features.batch.collate)")
        return bt["dp_rows"], bt["dp_hand"]

    # ----- the policy
    def policy_part(self, bt: dict, rd: dict, dp_rows: Tensor, dp_hand: Tensor) -> Tensor:
        """(M, 121) logits, illegal actions at NEG, from the batch, read_part's outputs and the DP columns."""
        M = bt["rb"].shape[0]
        want = (M, N_SLOTS, DP_SLOT_F), (M, 4)
        if (tuple(dp_rows.shape), tuple(dp_hand.shape)) != want or bt["rows"].shape[-1] != self.row_in:
            raise ValueError(f"the inputs' shapes: dp_rows {tuple(dp_rows.shape)}, dp_hand {tuple(dp_hand.shape)}, "
                             f"rows {tuple(bt['rows'].shape)}; the model takes {want}, rows (.., {self.row_in})")
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else torch.float32
        ew = rd["ew"]
        rows = bt["rows"].clone()
        on = rows[..., 2] > 0
        rows[..., 6] = torch.where(on, (bt["eff_after"].float() * ew[:, None]).sum(-1) / 20, 0.0)   # wall ukeire
        rows = torch.cat([rows, dp_rows], -1)                                 # (M, 37, row_f)
        red = torch.where(self.has_red[None, :, None], rows[:, self.red_slot], 0.0)
        own = torch.cat([bt["own_static"], rows[:, :TILES], red], -1)
        react = bt["react"].clone()
        react[..., 2] = torch.where(react[..., 4] > 0, (bt["react_eff"].float() * ew[:, None]).sum(-1) / 20, 0.0)
        glob = torch.cat([bt["glob_pre"], react.reshape(M, -1), bt["react_hv"].reshape(M, -1),
                          bt["legal"][:, 108:121].float(), dp_hand], -1)
        # hand part
        t = torch.cat([self.own_in(own) + self.kind_emb(self.kind_cls), self.glob_in(glob)[:, None]], 1)
        data = bt["hand_rel"].to(t.dtype)
        for blk, rel, lin in zip(self.hand_blocks, self.hand_rel, self.hand_data):
            bias = rel(self.rel35).permute(2, 0, 1)[None].expand(M, -1, -1, -1).clone()
            bias[:, :, :TILES, :TILES] += lin(data).permute(0, 3, 1, 2)
            t = blk(t, None, bias.to(dt).contiguous())
        # the read-out's tokens and the 175-token attention
        seats = self.ro_seat(rd["seats"])
        seats = seats + F.pad(self.seat5(bt["seat5"]), (0, 0, 1, 0))
        z = torch.cat([t, self.ro_kind(rd["kinds"]).reshape(M, SEATS * TILES, -1), seats], 1)
        for r, blk in enumerate(self.blocks):
            bias = (self.t_rel[r](self.rel175) + self.t_seat[r](self.seat175) + self.t_pair[r](self.pair175))
            z = blk(z, None, bias.permute(2, 0, 1)[None].to(dt).contiguous())     # contiguous: SDPA's efficient kernel
        tn = self.norm(z[:, :TILES + 1])
        tile, g = tn[:, :TILES], tn[:, TILES]
        # own-turn discards: the transition tokens
        x = self.tr_in(rows) + tile[:, self.slot_kind] + self.tr_call.weight[0]
        zt = self.tr_norm(x + self.tr_ffn(x))
        disc, riichi = self.b_head(zt).squeeze(-1), self.r_head(zt).squeeze(-1)          # (M, 37) each
        # calls: per (decision, chi / pon row) the discards after it
        call = torch.zeros(M, N_CALL, device=z.device, dtype=disc.dtype)
        if bt["t_dec"].shape[0]:
            td, trow, ts = bt["t_dec"], bt["t_row"], bt["t_slot"]
            trows = bt["t_rows"].clone()
            trows[:, 6] = (bt["t_eff"].float() * ew[td]).sum(-1) / 20
            trows = torch.cat([trows, trows.new_zeros(trows.shape[0], dp_rows.shape[-1])], -1)
            ck = torch.where(trow < 6, 1 + trow // 2, 4)
            x = self.tr_in(trows) + tile[td, self.slot_kind[ts]] + self.tr_call(ck)
            zc = self.tr_norm(x + self.tr_ffn(x))
            bc = self.b_head(zc).squeeze(-1).float()
            grp = td * N_CALL + trow
            G = M * N_CALL
            with torch.no_grad():
                mx = torch.full((G,), -1e30, device=z.device).scatter_reduce(0, grp, bc / self.tau, "amax")
                ex = (bc / self.tau - mx[grp]).exp()
                wgt = ex / torch.zeros(G, device=z.device).index_add(0, grp, ex)[grp]
            e = torch.zeros(G, zc.shape[-1], device=z.device, dtype=zc.dtype).index_add(
                0, grp, (wgt[:, None] * zc).to(zc.dtype))
            e = e.reshape(M, N_CALL, -1)
            call = self.call_mlp(torch.cat([g[:, None].expand(-1, N_CALL, -1), e], -1)).squeeze(-1)
        logits = torch.cat([disc, riichi, self.kan_head(tile).squeeze(-1), self.glob_head(g), call], 1).float()
        return logits.masked_fill(~bt["legal"], NEG)
