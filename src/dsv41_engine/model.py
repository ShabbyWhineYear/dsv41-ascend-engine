"""Full 763B DeepSeek-V4.1-Flash Generic Multi-NPU (PP=1/2/4/8) + Dynamic NUMA CPU + NVMe Engine.

Features:
  - Generic Pipeline Parallelism across 1 / 2 / 4 / 8 Ascend 910B NPUs (32GB or 64GB)
  - Automatic per-card L1 HBM W8A16 expert budget planning + CSA2 cross-card KV mirroring
  - Dynamic Linux NUMA topology & memory auto-discovery (1 / 2 / 4 / 8+ NUMA nodes)
  - Zero-latency 32-thread parallel NVMe Engram prefetch (Shards 47-48, 0 GiB HBM)
  - Native DSpark (mtp.0..2, block_size=5) confidence-scheduled speculative decoding with O(1) rollback
  - True 2-5 user Continuous Batching + Lockstep Dual-Wave PP (for PP>=2) or fused multi-slot batch (PP=1)
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
except Exception:
    pass

from safetensors import safe_open

from .core import (
    Dsv41Block,
    Dsv41Config,
    HAS_TRITON_NPU,
    L1NpuExpertCache,
    LibDsv41,
    RMSNorm,
    SharedAttnState,
    apply_rotary_tail_npu,
    apply_rotary_tail_oop,
    dequant_fp8_e4m3_ue8m0,
    get_npu_graph_ctx,
    hc_split_sinkhorn_torch,
    load_block_trunk_from_shard,
    safetensors_tensor_file_offset,
    sparse_attn_npu,
    triton_swa_sink_scale,
)
from .planner import (
    L1HbmPlan,
    PPPlan,
    auto_plan_l1_hbm,
    auto_plan_numa_zones,
    plan_pp_stages,
)


# ============================================================================
# Native DSpark Modules (exact match to official inference/model.py)
# ============================================================================

def get_dspark_topk_idxs(window_size: int, bsz: int, block_size: int, start_pos: int, device: torch.device) -> torch.Tensor:
    matrix = torch.cat([
        torch.arange(min(window_size, start_pos + 1), device=device),
        window_size + torch.arange(block_size, device=device),
    ])
    return matrix.int().view(1, 1, -1).expand(bsz, block_size, -1).contiguous()


class DSparkMarkovHead(nn.Module):
    def __init__(self, vocab_size: int, rank: int, device: torch.device):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, rank, dtype=torch.bfloat16, device=device)
        self.head = nn.Linear(rank, vocab_size, bias=False, dtype=torch.float32, device=device)

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.embed(token_ids)
        logits = self.head(emb.float())
        return logits, emb


class DSparkConfidenceHead(nn.Module):
    def __init__(self, input_dim: int, device: torch.device):
        super().__init__()
        self.proj = nn.Linear(input_dim, 1, bias=False, dtype=torch.float32, device=device)

    def forward(self, hidden: torch.Tensor, markov_embed: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([hidden, markov_embed], dim=-1).float()).squeeze(-1)


class _DSparkGraphBundle:
    """Ascend NPUGraph for fixed block_size=5 DSpark draft layer (~1.2 ms/layer)."""
    def __init__(self, blk: "DSparkBlock", device: torch.device):
        self.device = device
        bs = blk.block_size
        win = blk.attn.window_size
        rd = blk.attn.rope_head_dim
        self.K_all = win + bs

        self.s_x = torch.zeros(1, bs, 4, blk.dim, dtype=torch.bfloat16, device=device)
        self.s_pm = torch.zeros(1, bs, 4, dtype=torch.float32, device=device)
        self.s_pm[:, :, 0] = 1.0
        self.s_main_x = torch.zeros(1, 1, blk.dim, dtype=torch.bfloat16, device=device)
        self.s_m_slot = torch.zeros(1, dtype=torch.long, device=device)
        self.s_m_cos2 = torch.ones(1, 1, 1, rd, dtype=torch.bfloat16, device=device)
        self.s_m_sin2 = torch.zeros(1, 1, 1, rd, dtype=torch.bfloat16, device=device)
        self.s_d_cos2 = torch.ones(1, bs, 1, rd, dtype=torch.bfloat16, device=device)
        self.s_d_sin2 = torch.zeros(1, bs, 1, rd, dtype=torch.bfloat16, device=device)
        self.s_d_nsin2 = torch.zeros(1, bs, 1, rd, dtype=torch.bfloat16, device=device)
        self.s_topk = torch.zeros(1, bs, self.K_all, dtype=torch.int32, device=device)
        self.qr0 = torch.zeros(1, bs, blk.attn.n_heads, 64, dtype=torch.bfloat16, device=device)
        self.kr0 = torch.zeros(1, self.K_all, 1, 64, dtype=torch.bfloat16, device=device)

        self.s_y_npu = torch.zeros(bs, blk.dim, dtype=torch.float32, device=device)
        self.s_pack_h2d = torch.zeros(bs, 5144, dtype=torch.float32, device=device)

        a = blk.attn
        self.win_kv_s0 = a.window_kv_cache[0:1]

        def body_pre():
            xf_bf = self.s_x.view(bs, -1)
            rs = torch.rsqrt(xf_bf.float().square().mean(-1, keepdim=True) + blk.norm_eps)
            attn_mixes = (F.linear(xf_bf, blk._hc_attn_fn_bf16).float() * rs).view(1, bs, 24)
            apre, apost, acomb = hc_split_sinkhorn_torch(
                attn_mixes, blk.hc_attn_scale, blk.hc_attn_base, blk.hc_mult, blk.hc_sinkhorn_iters, blk.hc_eps
            )
            h_in = blk.attn_norm(blk.hc_pre(self.s_x, self.s_pm))
            h2d = h_in.view(bs, blk.dim)
            main_kv = apply_rotary_tail_npu(a.kv_norm(a.wkv(self.s_main_x.view(1, blk.dim))).view(1, 1, a.head_dim), self.s_m_cos2, self.s_m_sin2, rd)
            self.win_kv_s0.index_copy_(1, self.s_m_slot, main_kv)

            qr2 = a.q_norm(a.wq_a(h2d))
            q = apply_rotary_tail_npu(a.wq_b(qr2).view(1, bs, a.n_heads, a.head_dim), self.s_d_cos2, self.s_d_sin2, rd)
            kv = apply_rotary_tail_npu(a.kv_norm(a.wkv(h2d)).view(1, bs, a.head_dim), self.s_d_cos2, self.s_d_sin2, rd)
            kv_all = torch.cat([self.win_kv_s0, kv], dim=1).unsqueeze(2)
            o_w, mw, sw = torch_npu.npu_sparse_flash_attention(
                q, kv_all, kv_all, self.s_topk.unsqueeze(2),
                scale_value=a.softmax_scale, sparse_block_size=1,
                query_rope=self.qr0, key_rope=self.kr0,
                layout_query="BSND", layout_kv="BSND",
                sparse_mode=0, attention_mode=2, return_softmax_lse=True,
            )
            if HAS_TRITON_NPU:
                o = triton_swa_sink_scale(o_w, mw, sw, a.attn_sink)
            else:
                sk = a.attn_sink.float().view(1, 1, a.n_heads, 1)
                lse_w = mw.squeeze(1).unsqueeze(-1) + torch.log(sw.squeeze(1).unsqueeze(-1).clamp_min(1e-30))
                o = o_w * torch.sigmoid(lse_w - sk).to(q.dtype)
            h_attn = a.project_out_npu(o, self.s_d_cos2, self.s_d_nsin2)

            x1 = blk.hc_post(h_attn, self.s_x, apost, acomb)
            xf2_bf = x1.view(bs, -1)
            rs2 = torch.rsqrt(xf2_bf.float().square().mean(-1, keepdim=True) + blk.norm_eps)
            ffn_mixes = F.linear(xf2_bf, blk._hc_ffn_fn_bf16).float() * rs2
            h_ffn = blk.ffn_norm(blk.hc_pre(x1, apre)).view(bs, blk.dim)
            w_g, idx_g = blk.ffn.gate(h_ffn)
            y_sh = blk.ffn.shared_experts(h_ffn)
            pad_w = F.pad(w_g.float(), (0, 6 - blk.ffn.topk))
            pad_i = F.pad(idx_g.float(), (0, 6 - blk.ffn.topk))
            pad_p = torch.full((bs, 24), -1.0, dtype=torch.float32, device=device)
            pack_d2h = torch.cat([h_ffn.float(), pad_w, pad_i, ffn_mixes, pad_p], dim=-1)
            return x1, h_ffn, y_sh, pack_d2h

        g_pool, g_stream = get_npu_graph_ctx(device, "dspark_pre")
        with torch.npu.device(device), torch.inference_mode():
            for _ in range(2):
                _ = body_pre()
            torch.npu.synchronize(device)
            self.g_pre = torch.npu.NPUGraph()
            with torch.npu.graph(self.g_pre, pool=g_pool, stream=g_stream):
                self.g_pre_out = body_pre()
            torch.npu.synchronize(device)

        def body_post():
            x1 = self.g_pre_out[0]
            y_tot = (self.s_y_npu + self.s_pack_h2d[:, :5120]).to(torch.bfloat16).view(1, bs, blk.dim)
            fpost = self.s_pack_h2d[:, 5120:5124].view(1, bs, 4)
            fcomb = self.s_pack_h2d[:, 5124:5140].view(1, bs, 4, 4)
            fpre = self.s_pack_h2d[:, 5140:5144].contiguous().view(1, bs, 4)
            return blk.hc_post(y_tot, x1, fpost, fcomb), fpre

        with torch.npu.device(device), torch.inference_mode():
            for _ in range(2):
                _ = body_post()
            torch.npu.synchronize(device)
            self.g_post = torch.npu.NPUGraph()
            p_post, _ = get_npu_graph_ctx(device, "dspark_post")
            with torch.npu.graph(self.g_post, pool=p_post, stream=g_stream):
                self.g_post_out = body_post()
            torch.npu.synchronize(device)

    def reset_graphs(self):
        torch.npu.set_device(self.device)
        for attr in ("g_pre", "g_post"):
            g = getattr(self, attr, None)
            if g is not None:
                g.reset()
                setattr(self, attr, None)


class DSparkBlock(Dsv41Block):
    """One DSpark draft layer (mtp.0..2): SWA-128 over main_x + bidirectional block_size=5 + 128E top-3 MoE."""
    def __init__(self, stage_id: int, cfg: Dsv41Config, device: torch.device, cpu_eng: LibDsv41, l1_cache: L1NpuExpertCache):
        super().__init__(cfg.n_layers + stage_id, cfg, device, cpu_eng, l1_cache)
        self.stage_id = stage_id
        self.block_size = cfg.dspark_block_size
        self.noise_token_id = cfg.dspark_noise_token_id
        self._dspark_graph: Optional[_DSparkGraphBundle] = None
        if stage_id == 0:
            self.main_proj = nn.Linear(cfg.dim * len(cfg.dspark_target_layer_ids), cfg.dim, bias=False, dtype=torch.bfloat16, device=device)
            self.main_norm = RMSNorm(cfg.dim, cfg.norm_eps).to(device)
        if stage_id == cfg.n_mtp_layers - 1:
            self.norm = RMSNorm(cfg.dim, cfg.norm_eps).to(device)
            self.markov_head = DSparkMarkovHead(cfg.vocab_size, cfg.dspark_markov_rank, device)
            self.confidence_head = DSparkConfidenceHead(cfg.dim + cfg.dspark_markov_rank, device)

    def ingest_dspark_kv(self, main_x: torch.Tensor, start_pos: int, slot_id: int = 0):
        a = self.attn
        bsz, seqlen, _ = main_x.shape
        if seqlen == 0:
            return
        win, rd = a.window_size, a.rope_head_dim
        keep = min(seqlen, win)
        tail_start = start_pos + seqlen - keep
        mx_tail = main_x[:, -keep:]
        m_cos = a.rope_cos[tail_start : start_pos + seqlen]
        m_sin = a.rope_sin[tail_start : start_pos + seqlen]
        main_kv = apply_rotary_tail_oop(a.kv_norm(a.wkv(mx_tail)), m_cos, m_sin, rd)
        slots = (torch.arange(tail_start, start_pos + seqlen, device=main_x.device) % win).long()
        a.window_kv_cache[slot_id : slot_id + bsz].index_copy_(1, slots, main_kv)

    def forward_dspark_attn(self, x: torch.Tensor, start_pos: int, main_x: torch.Tensor, slot_id: int = 0) -> torch.Tensor:
        a = self.attn
        bsz, seqlen, _ = main_x.shape
        win, rd = a.window_size, a.rope_head_dim
        if start_pos == 0 and x.size(1) != self.block_size:
            self.ingest_dspark_kv(main_x, 0, slot_id=slot_id)
            return x
        self.ingest_dspark_kv(main_x, start_pos, slot_id=slot_id)
        _, bsz_blk, _ = x.shape
        pos_end = start_pos + seqlen - 1
        d_cos = a.rope_cos[start_pos + seqlen : start_pos + seqlen + bsz_blk]
        d_sin = a.rope_sin[start_pos + seqlen : start_pos + seqlen + bsz_blk]
        qr = a.q_norm(a.wq_a(x))
        q = a.wq_b(qr).unflatten(-1, (a.n_heads, a.head_dim))
        q = apply_rotary_tail_oop(q, d_cos, d_sin, rd)
        kv = apply_rotary_tail_oop(a.kv_norm(a.wkv(x)), d_cos, d_sin, rd)
        topk_idxs = get_dspark_topk_idxs(win, bsz, bsz_blk, pos_end, x.device)
        kv_all = torch.cat([a.window_kv_cache[slot_id : slot_id + bsz], kv], dim=1)
        o = sparse_attn_npu(q, kv_all, a.attn_sink, topk_idxs, a.softmax_scale)
        return a.project_out(o, d_cos, d_sin)

    def forward_dspark(
        self, x: torch.Tensor, start_pos: int, pre_mix: torch.Tensor, main_x: torch.Tensor,
        use_aclgraph: bool = True, slot_id: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.is_npu and main_x.size(1) == 1 and x.size(1) == self.block_size:
            with torch.npu.device(self.device):
                card_id = self.device.index or 0
                bs, win = self.block_size, self.attn.window_size
                if use_aclgraph and slot_id == 0:
                    gb = self._dspark_graph
                    if gb is None:
                        wb = self.attn.window_kv_cache[0:1].clone()
                        gb = _DSparkGraphBundle(self, self.device)
                        self.attn.window_kv_cache[0:1].copy_(wb)
                        self._dspark_graph = gb
                    gb.s_x.copy_(x)
                    gb.s_pm.copy_(pre_mix)
                    gb.s_main_x.copy_(main_x)
                    gb.s_m_slot.fill_(start_pos % win)
                    mc = self.attn.rope_cos[start_pos : start_pos + 1].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, 1, 1, -1)
                    ms = self.attn.rope_sin[start_pos : start_pos + 1].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, 1, 1, -1)
                    dc = self.attn.rope_cos[start_pos + 1 : start_pos + 1 + bs].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, bs, 1, -1)
                    ds = self.attn.rope_sin[start_pos + 1 : start_pos + 1 + bs].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, bs, 1, -1)
                    gb.s_m_cos2.copy_(mc)
                    gb.s_m_sin2.copy_(ms)
                    gb.s_d_cos2.copy_(dc)
                    gb.s_d_sin2.copy_(ds)
                    gb.s_d_nsin2.copy_(-ds)
                    raw_idx = get_dspark_topk_idxs(win, 1, bs, start_pos, self.device)
                    if raw_idx.size(-1) < gb.K_all:
                        raw_idx = F.pad(raw_idx, (0, gb.K_all - raw_idx.size(-1)), value=-1)
                    gb.s_topk.copy_(raw_idx)

                    gb.g_pre.replay()
                    _, h_ffn, y_sh, pack_d2h_npu = gb.g_pre_out
                    pack_d2h_cpu = self.cpu_eng._pack_d2h_cards[card_id][:bs]
                    pack_d2h_cpu.copy_(pack_d2h_npu, non_blocking=False)
                    y_npu_part, pack_h2d_cpu = self.ffn.run_packed_decode_step(
                        h_ffn, pack_d2h_cpu, y_sh,
                        self._hc_ffn_scale_cpu, self._hc_ffn_base_cpu,
                        self.hc_sinkhorn_iters, self.hc_eps, card_id=card_id,
                    )
                    gb.s_y_npu.copy_(y_npu_part)
                    gb.s_pack_h2d.copy_(pack_h2d_cpu, non_blocking=True)
                    gb.g_post.replay()
                    return gb.g_post_out[0], gb.g_post_out[1]

                # Multi-slot fast fused DSpark path (slot_id > 0)
                a = self.attn
                rd = a.rope_head_dim
                w_view = a.window_kv_cache[slot_id : slot_id + 1]
                xf_bf = x.view(bs, -1)
                rs = torch.rsqrt(xf_bf.float().square().mean(-1, keepdim=True) + self.norm_eps)
                attn_mixes = (F.linear(xf_bf, self._hc_attn_fn_bf16).float() * rs).view(1, bs, 24)
                apre, apost, acomb = hc_split_sinkhorn_torch(
                    attn_mixes, self.hc_attn_scale, self.hc_attn_base, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps
                )
                h_in = self.attn_norm(self.hc_pre(x, pre_mix))
                h2d = h_in.view(bs, self.dim)
                mc = a.rope_cos[start_pos : start_pos + 1].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, 1, 1, -1)
                ms = a.rope_sin[start_pos : start_pos + 1].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, 1, 1, -1)
                dc = a.rope_cos[start_pos + 1 : start_pos + 1 + bs].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, bs, 1, -1)
                ds = a.rope_sin[start_pos + 1 : start_pos + 1 + bs].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, bs, 1, -1)
                main_kv = apply_rotary_tail_npu(a.kv_norm(a.wkv(main_x.view(1, self.dim))).view(1, 1, a.head_dim), mc, ms, rd)
                m_slot = torch.tensor([start_pos % win], dtype=torch.long, device=self.device)
                w_view.index_copy_(1, m_slot, main_kv)
                qr2 = a.q_norm(a.wq_a(h2d))
                q = apply_rotary_tail_npu(a.wq_b(qr2).view(1, bs, a.n_heads, a.head_dim), dc, ds, rd)
                kv = apply_rotary_tail_npu(a.kv_norm(a.wkv(h2d)).view(1, bs, a.head_dim), dc, ds, rd)
                kv_all = torch.cat([w_view, kv], dim=1).unsqueeze(2)
                raw_idx = get_dspark_topk_idxs(win, 1, bs, start_pos, self.device)
                k_all = win + bs
                if raw_idx.size(-1) < k_all:
                    raw_idx = F.pad(raw_idx, (0, k_all - raw_idx.size(-1)), value=-1)
                if not hasattr(self, "_ds_qr0"):
                    self._ds_qr0 = torch.zeros(1, bs, a.n_heads, 64, dtype=torch.bfloat16, device=self.device)
                    self._ds_kr0 = torch.zeros(1, k_all, 1, 64, dtype=torch.bfloat16, device=self.device)
                    self._ds_pack_h2d = torch.empty(bs, 5144, dtype=torch.float32, device=self.device)
                o_w, mw, sw = torch_npu.npu_sparse_flash_attention(
                    q, kv_all, kv_all, raw_idx.unsqueeze(2),
                    scale_value=a.softmax_scale, sparse_block_size=1,
                    query_rope=self._ds_qr0, key_rope=self._ds_kr0,
                    layout_query="BSND", layout_kv="BSND",
                    sparse_mode=0, attention_mode=2, return_softmax_lse=True,
                )
                if HAS_TRITON_NPU:
                    o = triton_swa_sink_scale(o_w, mw, sw, a.attn_sink)
                else:
                    sk = a.attn_sink.float().view(1, 1, a.n_heads, 1)
                    lse_w = mw.squeeze(1).unsqueeze(-1) + torch.log(sw.squeeze(1).unsqueeze(-1).clamp_min(1e-30))
                    o = o_w * torch.sigmoid(lse_w - sk).to(q.dtype)
                h_attn = a.project_out_npu(o, dc, -ds)
                x1 = self.hc_post(h_attn, x, apost, acomb)
                xf2_bf = x1.view(bs, -1)
                rs2 = torch.rsqrt(xf2_bf.float().square().mean(-1, keepdim=True) + self.norm_eps)
                ffn_mixes = F.linear(xf2_bf, self._hc_ffn_fn_bf16).float() * rs2
                h_ffn = self.ffn_norm(self.hc_pre(x1, apre)).view(bs, self.dim)
                w_g, idx_g = self.ffn.gate(h_ffn)
                y_sh = self.ffn.shared_experts(h_ffn)
                pad_w = F.pad(w_g.float(), (0, 6 - self.ffn.topk))
                pad_i = F.pad(idx_g.float(), (0, 6 - self.ffn.topk))
                pad_p = torch.full((bs, 24), -1.0, dtype=torch.float32, device=self.device)
                pack_d2h_npu = torch.cat([h_ffn.float(), pad_w, pad_i, ffn_mixes, pad_p], dim=-1)
                pack_d2h_cpu = self.cpu_eng._pack_d2h_cards[card_id][:bs]
                pack_d2h_cpu.copy_(pack_d2h_npu, non_blocking=False)
                y_npu_part, pack_h2d_cpu = self.ffn.run_packed_decode_step(
                    h_ffn, pack_d2h_cpu, y_sh,
                    self._hc_ffn_scale_cpu, self._hc_ffn_base_cpu,
                    self.hc_sinkhorn_iters, self.hc_eps, card_id=card_id,
                )
                self._ds_pack_h2d.copy_(pack_h2d_cpu, non_blocking=True)
                y_tot = (y_npu_part + self._ds_pack_h2d[:, :5120]).to(torch.bfloat16).view(1, bs, self.dim)
                fpost = self._ds_pack_h2d[:, 5120:5124].view(1, bs, 4)
                fcomb = self._ds_pack_h2d[:, 5124:5140].view(1, bs, 4, 4)
                fpre = self._ds_pack_h2d[:, 5140:5144].contiguous().view(1, bs, 4)
                return self.hc_post(y_tot, x1, fpost, fcomb), fpre

        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes_fast(x, self.hc_attn_fn, self._hc_attn_scale_cpu, self._hc_attn_base_cpu)
        h = self.attn_norm(self.hc_pre(x, pre_mix))
        h = self.forward_dspark_attn(h, start_pos, main_x, slot_id=slot_id)
        x = self.hc_post(h, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes_fast(x, self.hc_ffn_fn, self._hc_ffn_scale_cpu, self._hc_ffn_base_cpu)
        h = self.ffn_norm(self.hc_pre(x, attn_pre))
        h = self.ffn(h, None)
        x = self.hc_post(h, residual, ffn_post, ffn_comb)
        return x, ffn_pre


def sample_token(logits: torch.Tensor, temperature: float = 0.0, top_p: float = 1.0) -> torch.Tensor:
    if temperature <= 1e-5:
        return logits.argmax(dim=-1)
    scaled = logits.float() / temperature
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits.masked_fill_(remove, -float("inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        picked = torch.multinomial(probs.view(-1, probs.size(-1)), 1).view(*logits.shape[:-1])
        return sorted_idx.gather(-1, picked.unsqueeze(-1)).squeeze(-1)
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs.view(-1, probs.size(-1)), 1).view(*logits.shape[:-1])


# ============================================================================
# Confidence-Scheduled Variable-Length DSpark Policy (B in {1, 3, 5})
# ============================================================================

class AdaptiveDraftPolicy:
    """Dynamically selects throughput-optimal verification length B in {1, 3, 5} using DSpark confidence_head + live EMA."""
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.ema_ms: dict[int, float] = {1: 175.0, 3: 245.0, 5: 315.0}
        self.conf_cal = 1.0
        self.calls: dict[int, int] = {1: 0, 3: 0, 5: 0}

    @property
    def verify_calls(self) -> int:
        return self.calls[3] + self.calls[5]

    @property
    def fallback_b1_calls(self) -> int:
        return self.calls[1]

    def expected_emit(self, conf: list[float], verify_len: int, calibrated: bool = True) -> float:
        if verify_len <= 1:
            return 1.0
        bonus = 0.0
        prod = 1.0
        for p in conf[: verify_len - 1]:
            prod *= max(0.0, min(1.0, float(p)))
            bonus += prod
        if calibrated:
            bonus *= self.conf_cal
        return min(float(verify_len), 1.0 + bonus)

    def choose_verify_len(self, conf: list[float], rem_tokens: int) -> int:
        if rem_tokens <= 1:
            return 1
        cands = [1]
        if rem_tokens >= 3:
            cands.append(3)
        if rem_tokens >= 5:
            cands.append(5)
        if not self.enabled:
            return max(cands)
        if 5 in cands and self.calls[5] < 2:
            return 5
        if 3 in cands and self.calls[3] < 1:
            return 3
        best_b = 1
        best_tps = 1.0 / max(self.ema_ms[1], 1.0)
        for b in cands[1:]:
            e_b = self.expected_emit(conf, b, calibrated=True)
            tps_b = e_b / max(self.ema_ms[b], 1.0)
            if tps_b > best_tps:
                best_tps = tps_b
                best_b = b
        return best_b

    def record(self, verify_len: int, dt_ms: float, actual_emitted: int, conf: Optional[list[float]] = None, update_ema: bool = True):
        self.calls[verify_len] = self.calls.get(verify_len, 0) + 1
        if update_ema:
            alpha = 0.18
            prev = self.ema_ms.get(verify_len, dt_ms)
            if dt_ms < 2500.0 and dt_ms <= 2.5 * max(prev, 100.0):
                self.ema_ms[verify_len] = (1.0 - alpha) * prev + alpha * dt_ms
        if verify_len > 1 and conf is not None:
            raw_bonus = max(self.expected_emit(conf, verify_len, calibrated=False) - 1.0, 0.25)
            obs_bonus = max(0.0, float(actual_emitted - 1))
            obs_cal = max(0.4, min(2.0, obs_bonus / raw_bonus))
            self.conf_cal = (1.0 - 0.12) * self.conf_cal + 0.12 * obs_cal


# ============================================================================
# Multi-Session Exact Persistent Prefix KV Cache on NVMe (~3.1 KB/tok)
# ============================================================================

class MultiSessionKvStore:
    """100% Exact Multi-Session Prefix KV Persistence on NVMe (3.125 KB/tok Global KV + 5.38 MiB SWA KV)."""
    def __init__(self, cache_dir: Optional[str], max_gib: float = 16.0, min_tokens: int = 64):
        self.cache_dir = cache_dir
        self.max_bytes = int(max_gib * (1024 ** 3))
        self.min_tokens = min_tokens
        self.enabled = bool(cache_dir) and max_gib > 0.0
        self._index: dict[str, dict] = {}
        self._writer = ThreadPoolExecutor(max_workers=1) if self.enabled else None
        self.disk_hits = 0
        self.disk_saves = 0
        if self.enabled:
            os.makedirs(self.cache_dir, exist_ok=True)
            self._scan_existing()

    def _scan_existing(self):
        for fn in os.listdir(self.cache_dir):
            if not fn.endswith(".meta.json"):
                continue
            key = fn[:-10]
            mp = os.path.join(self.cache_dir, fn)
            kp = os.path.join(self.cache_dir, f"{key}.kv.pt")
            if not os.path.exists(kp):
                continue
            try:
                with open(mp) as f:
                    meta = json.load(f)
                self._index[key] = {
                    "path": kp, "meta_path": mp, "tokens": meta["tokens"],
                    "compat": meta.get("compat", ""), "n_bytes": os.path.getsize(kp),
                    "mtime": os.path.getmtime(kp),
                }
            except Exception:
                pass
        if self._index:
            tot_mb = sum(v["n_bytes"] for v in self._index.values()) / (1024 ** 2)
            print(f"[KV-STORE] Loaded {len(self._index)} persistent sessions ({tot_mb:.1f} MiB) from {self.cache_dir}", flush=True)

    @staticmethod
    def _hash_tokens(tokens: list[int], compat: str) -> str:
        h = hashlib.sha256(compat.encode("utf-8"))
        h.update(np.asarray(tokens, dtype=np.int32).tobytes())
        return h.hexdigest()[:24]

    def find_longest_prefix(self, prompt_ids: list[int], compat: str) -> Optional[tuple[str, int]]:
        if not self.enabled or not self._index:
            return None
        n_p = len(prompt_ids)
        best_key = None
        best_len = 0
        for key, rec in self._index.items():
            if rec["compat"] != compat:
                continue
            toks = rec["tokens"]
            c_len = len(toks)
            if best_len < c_len < n_p and prompt_ids[:c_len] == toks:
                best_len = c_len
                best_key = key
        return (best_key, best_len) if best_key is not None else None

    def load_snapshot(self, key: str) -> Optional[dict]:
        rec = self._index.get(key)
        if rec is None or not os.path.exists(rec["path"]):
            return None
        try:
            data = torch.load(rec["path"], map_location="cpu", weights_only=True)
            rec["mtime"] = time.time()
            self.disk_hits += 1
            return data
        except Exception as e:
            print(f"[KV-STORE] Warning: failed to load {key}: {e}", flush=True)
            return None

    def save_snapshot_async(self, tokens: list[int], compat: str, state_cpu: dict):
        if not self.enabled or len(tokens) < self.min_tokens:
            return
        key = self._hash_tokens(tokens, compat)
        if key in self._index:
            self._index[key]["mtime"] = time.time()
            return
        toks_copy = list(tokens)
        kp = os.path.join(self.cache_dir, f"{key}.kv.pt")
        mp = os.path.join(self.cache_dir, f"{key}.meta.json")

        def _write():
            try:
                tmp_k = kp + ".tmp"
                tmp_m = mp + ".tmp"
                torch.save(state_cpu, tmp_k)
                os.replace(tmp_k, kp)
                with open(tmp_m, "w") as f:
                    json.dump({"tokens": toks_copy, "compat": compat}, f)
                os.replace(tmp_m, mp)
                sz = os.path.getsize(kp)
                self._index[key] = {
                    "path": kp, "meta_path": mp, "tokens": toks_copy,
                    "compat": compat, "n_bytes": sz, "mtime": time.time(),
                }
                self.disk_saves += 1
                self._evict_if_needed()
            except Exception as e:
                print(f"[KV-STORE] Warning: async save failed for {key}: {e}", flush=True)

        self._writer.submit(_write)

    def _evict_if_needed(self):
        tot = sum(v["n_bytes"] for v in self._index.values())
        if tot <= self.max_bytes:
            return
        victims = sorted(self._index.items(), key=lambda kv: kv[1]["mtime"])
        for key, rec in victims:
            if tot <= self.max_bytes:
                break
            for p in (rec["path"], rec["meta_path"]):
                try:
                    os.remove(p)
                except OSError:
                    pass
            tot -= rec["n_bytes"]
            self._index.pop(key, None)

    def flush(self):
        if self._writer is not None:
            self._writer.shutdown(wait=True)
            self._writer = None


# ============================================================================
# Full 763B Generic PP=N (1 / 2 / 4 / 8 Ascend NPUs) Heterogeneous Engine
# ============================================================================

class DeepSeekV41HybridModel:
    def __init__(
        self,
        model_dir: str,
        cfg: Optional[Dsv41Config] = None,
        so_path: Optional[str] = None,
        cold_store_path: str = "./data/cold_experts.bin",
        tier_plan_path: Optional[str] = None,
        dspark_tier_plan_path: Optional[str] = None,
        num_npus: int = 0,               # 0 = auto-detect visible Ascend NPUs (supports 1 / 2 / 4 / 8!)
        reserve_cores_per_node: int = 0, # CPU cores/NUMA node reserved for co-located services
        max_cpn: int = 16,               # Max CPU worker threads per logical NUMA strip
        l1_per_layer: int = 0,           # 0 = auto-plan safely from each NPU's real HBM capacity!
        l1_lru_per_layer: int = -1,      # -1 = auto-plan per card from real HBM capacity
        l1_lru_last_card: int = -1,      # Optional override for last card (compat with 2-card configs)
        dspark_l1_hot: int = -1,         # -1 = auto-plan on last card
        z8_per_layer: int = 0,           # 0 = auto-plan from /sys NUMA meminfo
        z4_per_layer: int = 0,
        z2_per_layer: int = 0,
        ring_slots: int = 0,
        enable_dspark: bool = True,
        enable_engram: bool = True,
        use_aclgraph: bool = True,
        prefill_tail_prune_max_cnt: int = 0,
        enable_prompt_skip: bool = True,
        decoder_replay_mode: str = "bounded",
        route_prior: float = 0.0,
        route_tail_skip: int = 0,
        aes_cold_threshold: float = 0.0,
        enable_adaptive_draft: bool = True,
        kv_cache_dir: Optional[str] = "./data/kv_sessions",
        kv_cache_max_gib: float = 16.0,
    ):
        self.model_dir = model_dir
        self.cfg = cfg or Dsv41Config()
        self.enable_dspark = enable_dspark
        self.enable_engram = enable_engram
        self.use_aclgraph = use_aclgraph
        self.cold_store_path = cold_store_path
        self.enable_prompt_skip = enable_prompt_skip and (decoder_replay_mode != "none")
        self.decoder_replay_mode = decoder_replay_mode if enable_prompt_skip else "none"
        self.route_prior = float(route_prior)
        self.route_tail_skip = int(route_tail_skip)
        self.aes_cold_threshold = float(aes_cold_threshold)
        self.draft_policy = AdaptiveDraftPolicy(enabled=enable_adaptive_draft)
        self.kv_store = MultiSessionKvStore(kv_cache_dir, max_gib=kv_cache_max_gib)

        # 1. Discover visible Ascend NPUs & plan PP=N stages
        avail_npus = torch.npu.device_count() if hasattr(torch, "npu") and torch.npu.is_available() else 1
        self.num_npus = max(1, min(avail_npus, num_npus) if num_npus > 0 else avail_npus)
        self.devices = [torch.device(f"npu:{c}") for c in range(self.num_npus)]
        self.dev0 = self.devices[0]
        self.dev1 = self.devices[-1]

        self.pp_plan: PPPlan = plan_pp_stages(
            n_layers=self.cfg.n_layers,
            num_npus=self.num_npus,
            kv_source_layers=self.cfg.kv_source_layers,
            index_source_layers=self.cfg.index_source_layers,
            candidate_source_layer=self.cfg.candidate_source_layer,
        )
        self.split_layer = self.pp_plan.split_layer

        # Query real HBM capacity per card & auto-plan L1 budgets when not explicitly overridden
        card_total_gib = [
            torch.npu.get_device_properties(d).total_memory / (1024 ** 3)
            for d in self.devices
        ]
        self.hbm_plan: L1HbmPlan = auto_plan_l1_hbm(
            pp_plan=self.pp_plan,
            card_total_gib=card_total_gib,
            max_seq_len=self.cfg.max_seq_len,
            max_batch_slots=self.cfg.max_batch_slots,
            enable_dspark=enable_dspark,
            n_routed=self.cfg.n_routed_experts,
            n_mtp_layers=self.cfg.n_mtp_layers,
            dspark_n_routed=self.cfg.dspark_n_routed_experts,
            compress_ratios=self.cfg.compress_ratios,
        )
        eff_l1_pinned = self.hbm_plan.l1_pinned if l1_per_layer <= 0 else int(l1_per_layer)
        if l1_lru_per_layer < 0:
            eff_l1_lru_per_card = list(self.hbm_plan.l1_lru_per_card)
        else:
            eff_l1_lru_per_card = [int(l1_lru_per_layer) for _ in range(self.num_npus)]
            if l1_lru_last_card >= 0 and self.num_npus >= 2:
                eff_l1_lru_per_card[-1] = int(l1_lru_last_card)
        eff_dspark_l1 = self.hbm_plan.dspark_l1_hot if dspark_l1_hot < 0 else int(dspark_l1_hot)

        print(
            f"[PP-PLAN] num_npus={self.num_npus} ({[round(g, 1) for g in card_total_gib]} GiB) | "
            f"layers/card={[len(x) for x in self.pp_plan.card_layers]} | "
            f"L1-pinned={eff_l1_pinned}/L | L1-LRU/card={eff_l1_lru_per_card} | "
            f"DSpark-L1={eff_dspark_l1}/MTP | kv_mirrors={self.pp_plan.kv_mirrors} | "
            f"lockstep_dual_wave={self.pp_plan.supports_lockstep_dual_wave}",
            flush=True,
        )

        # 2. Load weight map
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        with open(idx_path) as f:
            self.weight_map: dict[str, str] = json.load(f)["weight_map"]

        # 3. Init portable dynamic-NUMA C++ engine
        self.cpu_eng = LibDsv41(so_path, max_cards=self.num_npus)
        self.cpu_eng.set_cpu_config(max_cpn=max_cpn, reserve_cores_per_node=reserve_cores_per_node)
        self.topology_info = self.cpu_eng.get_topology_info()
        print(
            f"[CPU-TOPO] phys_numa_nodes={self.topology_info['n_phys_nodes']} | "
            f"cpn={self.topology_info['cpn']} | workers={self.topology_info['total_workers']} | "
            f"avail_cpus={self.topology_info['total_avail_cpus']} | "
            f"arm_dotprod={bool(self.topology_info['arm_dotprod'])}",
            flush=True,
        )

        n_dspark_exp = (
            0 if (not enable_dspark or eff_dspark_l1 >= self.cfg.dspark_n_routed_experts)
            else self.cfg.n_mtp_layers * self.cfg.dspark_n_routed_experts
        )
        z4_nodes = [4, 5, 6, 7]
        z2_nodes = [5, 6]
        if z8_per_layer <= 0 and eff_l1_pinned < self.cfg.n_routed_experts:
            z8_per_layer, z4_per_layer, z2_per_layer, ring_slots, z4_nodes, z2_nodes = auto_plan_numa_zones(
                self.cfg.n_layers, self.cfg.n_routed_experts, eff_l1_pinned, n_dspark_exp,
                headroom_gib=5.5, max_batch_slots=self.cfg.max_batch_slots,
            )
        elif eff_l1_pinned >= self.cfg.n_routed_experts:
            z8_per_layer = z4_per_layer = z2_per_layer = ring_slots = 0
        elif ring_slots <= 0:
            cold_per = max(0, self.cfg.n_routed_experts - eff_l1_pinned - z8_per_layer - z4_per_layer - z2_per_layer)
            ring_slots = 0 if cold_per == 0 else max(256, ((2 * cold_per + 31) // 32) * 32)

        total_z8 = z8_per_layer * self.cfg.n_layers + n_dspark_exp
        total_z4 = z4_per_layer * self.cfg.n_layers
        total_z2 = z2_per_layer * self.cfg.n_layers
        print(
            f"[INIT] C++ Dynamic-NUMA Pool: Z8={total_z8}+{ring_slots} ring "
            f"({(total_z8+ring_slots)*18.84/1024:.1f} GiB), Z4({z4_nodes})={total_z4} "
            f"({total_z4*18.84/1024:.1f} GiB), Z2({z2_nodes})={total_z2} ({total_z2*18.84/1024:.1f} GiB)",
            flush=True,
        )
        self.cpu_eng.init_pool(
            slots_8numa=total_z8, slots_4numa=total_z4, ring_slots=ring_slots,
            slots_2numa=total_z2, z4_nodes=z4_nodes, z2_nodes=z2_nodes,
        )

        # 4. Per-card L1 expert caches & shared attention states
        self.l1_caches = [
            L1NpuExpertCache(d, mode="w8a16_exact", swiglu_limit=self.cfg.swiglu_limit)
            for d in self.devices
        ]
        self.l1_dev0 = self.l1_caches[0]
        self.l1_dev1 = self.l1_caches[-1]

        self.embed = nn.Embedding(self.cfg.vocab_size, self.cfg.dim, dtype=torch.bfloat16, device=self.devices[0])
        self.layers: list[Dsv41Block] = []
        for lid in range(self.cfg.n_layers):
            cid = self.pp_plan.layer_to_card[lid]
            dev = self.devices[cid]
            peer_cid = self.pp_plan.prefill_peer_card[cid]
            peer_dev = self.devices[peer_cid] if peer_cid is not None else None
            blk = Dsv41Block(lid, self.cfg, dev, self.cpu_eng, self.l1_caches[cid])
            blk.ffn.peer_device = peer_dev
            blk.ffn.prefill_tail_prune_max_cnt = prefill_tail_prune_max_cnt
            blk.ffn.route_tail_skip = self.route_tail_skip
            blk.ffn.aes_cold_threshold = self.aes_cold_threshold
            self.layers.append(blk)

        # Wire MoE-CORE cross-layer router prediction on same-NPU adjacent layers
        for lid in range(self.cfg.n_layers - 1):
            if self.layers[lid].device == self.layers[lid + 1].device:
                self.layers[lid]._next_gate = self.layers[lid + 1].ffn.gate

        self.norm = RMSNorm(self.cfg.dim, self.cfg.norm_eps).to(self.devices[-1])
        self.head = nn.Linear(self.cfg.dim, self.cfg.vocab_size, bias=False, dtype=torch.bfloat16, device=self.devices[-1])

        self.mtp: list[DSparkBlock] = []
        if enable_dspark:
            for sid in range(self.cfg.n_mtp_layers):
                self.mtp.append(DSparkBlock(sid, self.cfg, self.devices[-1], self.cpu_eng, self.l1_caches[-1]))

        # Bind RoPE tables per card (each card has its own local SharedAttnState for NPUGraph safety)
        self.shareds: list[SharedAttnState] = []
        for cid in range(self.num_npus):
            sh = SharedAttnState()
            clayers = self.pp_plan.card_layers[cid]
            rep_win = self.layers[clayers[0]].attn
            rep_comp_lid = next((l for l in clayers if self.cfg.compress_ratios[l] > 0), clayers[0])
            rep_comp = self.layers[rep_comp_lid].attn
            sh.bind_rope_tables(rep_win.rope_cos, rep_win.rope_sin, rep_comp.rope_cos, rep_comp.rope_sin)
            self.shareds.append(sh)
        self.shared0 = self.shareds[0]
        self.shared1 = self.shareds[-1]

        # Allocate local CSA2 KV mirrors ONLY when N >= 4 and a consumer card differs from its kv_source owner
        self.kv_mirrors: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        for src_lid, consumer_cards in self.pp_plan.kv_mirrors.items():
            src_attn = self.layers[src_lid].attn
            ckv_shape = src_attn.compress_kv_cache.shape
            ik_shape = src_attn.indexer.k_cache.shape
            for cid in consumer_cards:
                dev = self.devices[cid]
                with torch.npu.device(dev):
                    m_ckv = torch.zeros(ckv_shape, dtype=torch.bfloat16, device=dev)
                    m_ik = torch.zeros(ik_shape, dtype=torch.bfloat16, device=dev)
                self.kv_mirrors[(cid, src_lid)] = (m_ckv, m_ik)

        self.engram_hash = None
        self.engram_ready = False
        self._slot_tokens: list[list[int]] = [[] for _ in range(self.cfg.max_batch_slots)]
        self._cached_tokens: list[int] = self._slot_tokens[0]
        self.scheduler: Optional["ContinuousBatchScheduler"] = None

        self._load_all_weights(
            eff_l1_pinned, eff_l1_lru_per_card, eff_dspark_l1,
            z8_per_layer, z4_per_layer, z2_per_layer, tier_plan_path, dspark_tier_plan_path,
        )

    def _shard_path(self, key: str) -> str:
        return os.path.join(self.model_dir, self.weight_map[key])

    @staticmethod
    def _unwrap_tier_plan(raw: Optional[dict]) -> Optional[dict]:
        if raw is None:
            return None
        if isinstance(raw, dict) and "per_layer" in raw and isinstance(raw["per_layer"], dict):
            return raw["per_layer"]
        return raw

    def _sync_stage_transition(
        self,
        next_lid: int,
        h: torch.Tensor,
        pre_mix: torch.Tensor,
        slot_ids: list[int],
        start_pos_list: list[int],
        seqlens: list[int],
        use_single_graph: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cross-card P2P migration of (h, pre_mix) + CSA2 compressed KV delta + topk/candidates for PP=2/4/8."""
        tr = self.pp_plan.stage_transitions[next_lid]
        prev_c = tr["prev_card"]
        next_c = tr["next_card"]
        next_dev = self.devices[next_c]
        sh_prev = self.shareds[prev_c]
        sh_next = self.shareds[next_c]

        with torch.npu.device(next_dev):
            h_out = h.contiguous().to(next_dev)
            pm_out = pre_mix.contiguous().to(next_dev)

            src_lid = tr["need_kv_sync_src"]
            if src_lid is not None:
                m_ckv, m_ik = self.kv_mirrors[(next_c, src_lid)]
                src_attn = self.layers[src_lid].attn
                ratio = src_attn.compress_ratio
                for sid, sp, sl in zip(slot_ids, start_pos_list, seqlens):
                    c_beg = sp // ratio
                    c_end = (sp + sl) // ratio
                    if c_end > c_beg:
                        m_ckv[sid, c_beg:c_end].copy_(src_attn.compress_kv_cache[sid, c_beg:c_end].contiguous().to(next_dev))
                        m_ik[sid, c_beg:c_end].copy_(src_attn.indexer.k_cache[sid, c_beg:c_end].contiguous().to(next_dev))
                sh_next.compress_kv = m_ckv
                sh_next.index_k = m_ik

            if tr["need_candidates_sync"] and sh_prev.candidates is not None:
                cand_next = sh_prev.candidates.contiguous().to(next_dev)
                if use_single_graph and sh_next.candidates is not None and sh_next.candidates.shape == cand_next.shape:
                    sh_next.candidates.copy_(cand_next)
                else:
                    sh_next.candidates = cand_next

            if tr["need_topk_sync"]:
                if sh_prev.topk_idxs is not None:
                    tk_next = sh_prev.topk_idxs.contiguous().to(next_dev)
                    if use_single_graph and sh_next.topk_idxs is not None and sh_next.topk_idxs.shape == tk_next.shape:
                        sh_next.topk_idxs.copy_(tk_next)
                    else:
                        sh_next.topk_idxs = tk_next
                if sh_prev.topk_idxs_pad512 is not None:
                    tkp_next = sh_prev.topk_idxs_pad512.contiguous().to(next_dev)
                    if use_single_graph and sh_next.topk_idxs_pad512 is not None and sh_next.topk_idxs_pad512.shape == tkp_next.shape:
                        sh_next.topk_idxs_pad512.copy_(tkp_next)
                    else:
                        sh_next.topk_idxs_pad512 = tkp_next

        return h_out, pm_out

    def _load_all_weights(
        self,
        l1_pinned: int,
        l1_lru_per_card: list[int],
        dspark_l1_hot: int,
        z8_per_layer: int,
        z4_per_layer: int,
        z2_per_layer: int,
        tier_plan_path: Optional[str],
        dspark_tier_plan_path: Optional[str],
    ):
        t_all = time.perf_counter()

        # 1. Embed -> npu:0 + CPU copy for tiny 5-token DSpark draft lookup
        sh2 = self._shard_path("embed.weight")
        with safe_open(sh2, framework="pt", device="cpu") as f:
            emb_cpu = f.get_tensor("embed.weight").to(torch.bfloat16)
            self.embed.weight.data.copy_(emb_cpu)
            self._embed_cpu = emb_cpu
        print(f"[LOAD] embed.weight -> npu:0 ({time.perf_counter()-t_all:.1f}s)", flush=True)

        # 2. Optional precomputed tier plans
        tier_plan: Optional[dict] = None
        if tier_plan_path and os.path.exists(tier_plan_path):
            with open(tier_plan_path) as f:
                tier_plan = self._unwrap_tier_plan(json.load(f))
            print(f"[LOAD] Loaded tier plan from {tier_plan_path}", flush=True)

        dspark_tier_plan: Optional[dict] = None
        if dspark_tier_plan_path and os.path.exists(dspark_tier_plan_path):
            with open(dspark_tier_plan_path) as f:
                dspark_tier_plan = self._unwrap_tier_plan(json.load(f))

        cold_per_layer = max(0, self.cfg.n_routed_experts - l1_pinned - z8_per_layer - z4_per_layer - z2_per_layer)
        cold_meta_path = self.cold_store_path + ".json"
        tp_used = tier_plan_path if (tier_plan_path and os.path.exists(tier_plan_path)) else "bias"
        tp_mtime = int(os.path.getmtime(tp_used)) if os.path.exists(tp_used) else 0
        tier_sig = f"v62:{l1_pinned}:{z8_per_layer}:{z4_per_layer}:{z2_per_layer}:{tp_used}:{tp_mtime}"
        have_cold_store = False
        cold_indices_meta: dict = {}
        if cold_per_layer > 0 and os.path.exists(self.cold_store_path) and os.path.exists(cold_meta_path):
            try:
                with open(cold_meta_path) as f:
                    loaded_meta = json.load(f)
                if loaded_meta.get("_tier_sig") == tier_sig:
                    cold_indices_meta = loaded_meta
                    have_cold_store = True
                    print(f"[LOAD] Reusing pre-packed L3 NVMe O_DIRECT cold store ({len(cold_indices_meta)-1} experts)", flush=True)
                else:
                    print(f"[LOAD] Cold store tier signature changed -> rebuilding {self.cold_store_path}", flush=True)
            except Exception:
                pass
        need_build_cold = (cold_per_layer > 0) and (not have_cold_store)
        if need_build_cold:
            cold_indices_meta = {"_tier_sig": tier_sig}
            parent_d = os.path.dirname(os.path.abspath(self.cold_store_path))
            os.makedirs(parent_d, exist_ok=True)
            assert self.cpu_eng.lib.dsv41_cold_open(self.cold_store_path.encode(), 1) == 0

        next_z8 = 0
        next_z4 = self.cpu_eng.cap8
        next_z2 = self.cpu_eng.cap8 + self.cpu_eng.cap4
        next_cold = 0
        scratch_slot = self.cpu_eng.ring_start

        # 3. Load all 40 backbone layers across N NPUs
        for lid in range(self.cfg.n_layers):
            t_l = time.perf_counter()
            prefix = f"layers.{lid}"
            sh_path = self._shard_path(f"{prefix}.attn.wq_a.weight")
            cid = self.pp_plan.layer_to_card[lid]
            dev = self.devices[cid]
            l1 = self.l1_caches[cid]
            block = self.layers[lid]

            load_block_trunk_from_shard(block, sh_path, prefix, dev)

            if tier_plan and str(lid) in tier_plan:
                order = tier_plan[str(lid)]
            else:
                order = torch.argsort(block.ffn.gate.bias.detach().cpu(), descending=False).tolist()

            l1_pin_set = order[:l1_pinned]
            z8_set = order[l1_pinned : l1_pinned + z8_per_layer]
            z4_set = order[l1_pinned + z8_per_layer : l1_pinned + z8_per_layer + z4_per_layer]
            z2_set = order[l1_pinned + z8_per_layer + z4_per_layer : l1_pinned + z8_per_layer + z4_per_layer + z2_per_layer]
            cold_set = order[l1_pinned + z8_per_layer + z4_per_layer + z2_per_layer :]
            l1_lru_cur = l1_lru_per_card[cid]
            l1_lru_set = z8_set[: min(l1_lru_cur, len(z8_set))]
            l1_lru_lookup = set(l1_lru_set)

            with safe_open(sh_path, framework="pt", device="cpu") as f:
                for eid in l1_pin_set:
                    p = f"{prefix}.ffn.experts.{eid}"
                    l1.add_expert(
                        lid, eid,
                        f.get_tensor(f"{p}.w1.weight"), f.get_tensor(f"{p}.w1.scale"),
                        f.get_tensor(f"{p}.w3.weight"), f.get_tensor(f"{p}.w3.scale"),
                        f.get_tensor(f"{p}.w2.weight"), f.get_tensor(f"{p}.w2.scale"),
                        evictable=False,
                    )
                for eid in z8_set:
                    p = f"{prefix}.ffn.experts.{eid}"
                    w1, s1 = f.get_tensor(f"{p}.w1.weight"), f.get_tensor(f"{p}.w1.scale")
                    w3, s3 = f.get_tensor(f"{p}.w3.weight"), f.get_tensor(f"{p}.w3.scale")
                    w2, s2 = f.get_tensor(f"{p}.w2.weight"), f.get_tensor(f"{p}.w2.scale")
                    self.cpu_eng.load_expert_to_slot(next_z8, lid, eid, w1, s1, w3, s3, w2, s2)
                    if eid in l1_lru_lookup:
                        l1.add_expert(lid, eid, w1, s1, w3, s3, w2, s2, evictable=True)
                    next_z8 += 1
                for eid in z4_set:
                    p = f"{prefix}.ffn.experts.{eid}"
                    self.cpu_eng.load_expert_to_slot(
                        next_z4, lid, eid,
                        f.get_tensor(f"{p}.w1.weight"), f.get_tensor(f"{p}.w1.scale"),
                        f.get_tensor(f"{p}.w3.weight"), f.get_tensor(f"{p}.w3.scale"),
                        f.get_tensor(f"{p}.w2.weight"), f.get_tensor(f"{p}.w2.scale"),
                    )
                    next_z4 += 1
                for eid in z2_set:
                    p = f"{prefix}.ffn.experts.{eid}"
                    self.cpu_eng.load_expert_to_slot(
                        next_z2, lid, eid,
                        f.get_tensor(f"{p}.w1.weight"), f.get_tensor(f"{p}.w1.scale"),
                        f.get_tensor(f"{p}.w3.weight"), f.get_tensor(f"{p}.w3.scale"),
                        f.get_tensor(f"{p}.w2.weight"), f.get_tensor(f"{p}.w2.scale"),
                    )
                    next_z2 += 1
                for eid in cold_set:
                    k_str = f"{lid}:{eid}"
                    if have_cold_store and k_str in cold_indices_meta:
                        self.cpu_eng.cold_map[(lid, eid)] = cold_indices_meta[k_str]
                    else:
                        p = f"{prefix}.ffn.experts.{eid}"
                        self.cpu_eng.load_expert_to_slot(
                            scratch_slot, lid, eid,
                            f.get_tensor(f"{p}.w1.weight"), f.get_tensor(f"{p}.w1.scale"),
                            f.get_tensor(f"{p}.w3.weight"), f.get_tensor(f"{p}.w3.scale"),
                            f.get_tensor(f"{p}.w2.weight"), f.get_tensor(f"{p}.w2.scale"),
                        )
                        self.cpu_eng.ram_map.pop((lid, eid), None)
                        assert self.cpu_eng.lib.dsv41_cold_dump_slot(scratch_slot, next_cold) == 0
                        self.cpu_eng.cold_map[(lid, eid)] = next_cold
                        cold_indices_meta[k_str] = next_cold
                        next_cold += 1

            if self.route_prior > 0.0:
                block.ffn.gate.set_l1_prior(l1_pin_set + l1_lru_set, self.route_prior)

            if (lid + 1) % 5 == 0 or lid == 0:
                print(
                    f"[LOAD] Layer {lid:2d}/{self.cfg.n_layers-1} (npu:{cid}, {time.perf_counter()-t_l:.1f}s) | "
                    f"L1={len(l1_pin_set)}+{len(l1_lru_set)}LRU, Z8={len(z8_set)}, Z4={len(z4_set)}, "
                    f"Z2={len(z2_set)}, L3={len(cold_set)} | elapsed={time.perf_counter()-t_all:.1f}s",
                    flush=True,
                )

        if need_build_cold and next_cold > 0:
            self.cpu_eng.lib.dsv41_cold_sync()
            with open(cold_meta_path, "w") as f:
                json.dump(cold_indices_meta, f)
            print(f"[LOAD] Built & synced L3 NVMe cold store: {next_cold} experts ({next_cold*18.84/1024:.1f} GiB)", flush=True)

        if os.path.exists(self.cold_store_path) and len(self.cpu_eng.cold_map) > 0:
            assert self.cpu_eng.lib.dsv41_cold_open(self.cold_store_path.encode(), 0) == 0
        layer_cold_cnts = [0] * self.cfg.n_layers
        for lid_c, _ in self.cpu_eng.cold_map:
            if 0 <= lid_c < self.cfg.n_layers:
                layer_cold_cnts[lid_c] += 1
        self._max_cold_per_layer = max(layer_cold_cnts) if layer_cold_cnts else 0

        # 4. Norm & LM Head -> last card
        last_dev = self.devices[-1]
        sh43 = self._shard_path("head.weight")
        with safe_open(sh43, framework="pt", device="cpu") as f:
            self.norm.weight.data.copy_(f.get_tensor("norm.weight").to(torch.bfloat16))
            self.head.weight.data.copy_(f.get_tensor("head.weight").to(torch.bfloat16))
        print(f"[LOAD] norm + lm_head -> {last_dev} ({time.perf_counter()-t_all:.1f}s)", flush=True)

        # 5. DSpark MTP layers -> last card trunk + Zone-8 (or 100% HBM if dspark_l1_hot == 128)
        if self.enable_dspark:
            last_l1 = self.l1_caches[-1]
            all_dspark_hbm = dspark_l1_hot >= self.cfg.dspark_n_routed_experts
            for sid in range(self.cfg.n_mtp_layers):
                prefix = f"mtp.{sid}"
                sh_m = self._shard_path(f"{prefix}.attn.wq_a.weight")
                blk = self.mtp[sid]
                load_block_trunk_from_shard(blk, sh_m, prefix, last_dev)
                if dspark_tier_plan and str(sid) in dspark_tier_plan:
                    d_order = dspark_tier_plan[str(sid)]
                else:
                    d_order = torch.argsort(blk.ffn.gate.bias.detach().cpu(), descending=False).tolist()
                d_l1_set = set(d_order[: min(dspark_l1_hot, self.cfg.dspark_n_routed_experts)])
                with safe_open(sh_m, framework="pt", device="cpu") as f:
                    if sid == 0:
                        w = f.get_tensor(f"{prefix}.main_proj.weight")
                        s = f.get_tensor(f"{prefix}.main_proj.scale")
                        blk.main_proj.weight.data.copy_(dequant_fp8_e4m3_ue8m0(w, s, 32, torch.bfloat16).to(last_dev))
                        blk.main_norm.weight.data.copy_(f.get_tensor(f"{prefix}.main_norm.weight").to(torch.bfloat16))
                    if sid == self.cfg.n_mtp_layers - 1:
                        blk.norm.weight.data.copy_(f.get_tensor(f"{prefix}.norm.weight").to(torch.bfloat16))
                        blk.markov_head.embed.weight.data.copy_(f.get_tensor(f"{prefix}.markov_head.embed.weight").to(torch.bfloat16))
                        blk.markov_head.head.weight.data.copy_(f.get_tensor(f"{prefix}.markov_head.head.weight").float())
                        blk.confidence_head.proj.weight.data.copy_(f.get_tensor(f"{prefix}.confidence_head.proj.weight").float())
                    for eid in range(self.cfg.dspark_n_routed_experts):
                        p = f"{prefix}.ffn.experts.{eid}"
                        w1, s1 = f.get_tensor(f"{p}.w1.weight"), f.get_tensor(f"{p}.w1.scale")
                        w3, s3 = f.get_tensor(f"{p}.w3.weight"), f.get_tensor(f"{p}.w3.scale")
                        w2, s2 = f.get_tensor(f"{p}.w2.weight"), f.get_tensor(f"{p}.w2.scale")
                        if not all_dspark_hbm:
                            self.cpu_eng.load_expert_to_slot(next_z8, self.cfg.n_layers + sid, eid, w1, s1, w3, s3, w2, s2)
                            next_z8 += 1
                        if eid in d_l1_set:
                            last_l1.add_expert(
                                self.cfg.n_layers + sid, eid, w1, s1, w3, s3, w2, s2,
                                evictable=(not all_dspark_hbm),
                            )
            print(
                f"[LOAD] DSpark mtp.0..2 -> {last_dev} (L1={dspark_l1_hot}/MTP, all_hbm={all_dspark_hbm}) "
                f"({time.perf_counter()-t_all:.1f}s)",
                flush=True,
            )

        if self.enable_engram:
            self._init_engram_if_present()

        for d in self.devices:
            torch.npu.synchronize(d)
            with torch.npu.device(d):
                torch.npu.empty_cache()
        hbm_list = [round(torch.npu.memory_allocated(d) / 1024**3, 2) for d in self.devices]
        tot_l1 = sum(len(c.entries) for c in self.l1_caches)
        print(
            f"[READY] DeepSeek-V4.1-Flash (PP={self.num_npus}, slots={self.cfg.max_batch_slots}) loaded in "
            f"{time.perf_counter()-t_all:.1f}s | HBM/card={hbm_list} GiB | L1={tot_l1}E | "
            f"L2={len(self.cpu_eng.ram_map)}E | L3={len(self.cpu_eng.cold_map)}E | "
            f"Replay={self.decoder_replay_mode} | KvStore={self.kv_store.enabled} | Engram={self.engram_ready}",
            flush=True,
        )

    def _init_engram_if_present(self):
        sh47 = os.path.join(self.model_dir, "model-00047-of-00048.safetensors")
        sh48 = os.path.join(self.model_dir, "model-00048-of-00048.safetensors")
        if not (os.path.exists(sh47) and os.path.exists(sh48)):
            print("[ENGRAM] Shards 47-48 not present -> running backbone with Engram bypassed.", flush=True)
            return
        if os.path.getsize(sh47) < 90_000_000_000 or os.path.getsize(sh48) < 90_000_000_000:
            print("[ENGRAM] Shards 47-48 incomplete -> Engram bypassed for now.", flush=True)
            return

        inf_dir = os.path.join(self.model_dir, "inference")
        if inf_dir not in sys.path:
            sys.path.insert(0, inf_dir)
        from engram import EngramLayout, NgramHashState
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.model_dir)

        class _EArgs:
            engram_layer_ids = self.cfg.engram_layer_ids
            engram_num_embeddings = self.cfg.engram_num_embeddings
            engram_max_ngram_size = self.cfg.engram_max_ngram_size
            engram_vocab_size = self.cfg.engram_vocab_size
            engram_n_heads = self.cfg.engram_n_heads
            engram_head_dim = self.cfg.engram_head_dim
            engram_pad_id = self.cfg.engram_pad_id
            engram_compressed_vocab_size = self.cfg.engram_compressed_vocab_size
            max_batch_size = self.cfg.max_batch_slots
            max_seq_len = self.cfg.max_seq_len

        layout = EngramLayout.from_args(_EArgs)
        self.engram_hash = NgramHashState(_EArgs, layout, tok)

        for t_idx, (lid, sh_p) in enumerate([(1, sh47), (14, sh48)]):
            w_off, _, _ = safetensors_tensor_file_offset(sh_p, f"layers.{lid}.engram.embed.weight")
            s_off, _, _ = safetensors_tensor_file_offset(sh_p, f"layers.{lid}.engram.embed.scale")
            assert self.cpu_eng.lib.dsv41_engram_open(t_idx, sh_p.encode(), w_off, s_off, self.cfg.engram_head_dim) == 0
            eng_dev = self.layers[lid].device
            eng = self.layers[lid].engram
            with safe_open(sh_p, framework="pt", device="cpu") as f:
                w = f.get_tensor(f"layers.{lid}.engram.wkv.weight")
                s = f.get_tensor(f"layers.{lid}.engram.wkv.scale")
                eng.wkv.weight.data.copy_(dequant_fp8_e4m3_ue8m0(w, s, 32, torch.bfloat16).to(eng_dev))
                eng.q_weight.data.copy_(f.get_tensor(f"layers.{lid}.engram.q_weight").float().to(eng_dev))
                eng.k_weight.data.copy_(f.get_tensor(f"layers.{lid}.engram.k_weight").float().to(eng_dev))
            eng.enabled = True
        self.engram_ready = True
        print("[ENGRAM] Direct NVMe Engram Layer-1 & Layer-14 ACTIVE (32-thread parallel NVMe pool, 0 GiB HBM, multi-slot isolated)!", flush=True)

    @torch.inference_mode()
    def _compute_engram_hashes_slot(self, input_ids_2d: torch.Tensor, start_pos: int, slot_id: int) -> torch.Tensor:
        eh = self.engram_hash
        seqlen = input_ids_2d.size(1)
        max_ng = eh.layout.max_ngram_size
        if start_pos > 0:
            lb_start = max(0, start_pos - (max_ng - 1))
            hist = self._slot_tokens[slot_id]
            if len(hist) >= start_pos:
                lb_toks = torch.tensor(hist[lb_start:start_pos], dtype=torch.long)
                eh.cache[slot_id, lb_start:start_pos] = eh.token_map[lb_toks]
        compressed = eh.token_map[input_ids_2d[0]]
        eh.cache[slot_id, start_pos : start_pos + seqlen] = compressed

        positions = torch.arange(start_pos, start_pos + seqlen, dtype=torch.long).unsqueeze(0)
        row = eh.cache[slot_id : slot_id + 1]
        tokens = []
        blocked = torch.zeros_like(positions, dtype=torch.bool)
        for shift in range(max_ng):
            source = row.gather(1, (positions - shift).clamp_min(0))
            blocked = blocked | (positions < shift) | (source == eh.DEAD)
            tokens.append(torch.where(blocked, eh.pad_id, source))
        tokens_t = torch.stack(tokens, dim=-1)

        products = tokens_t.unsqueeze(2) * eh.multipliers
        rolling = products[..., 0]
        hashes = []
        for i in range(1, max_ng):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % eh.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + eh.offsets

    def reset_caches(self):
        for blk in self.layers:
            blk.attn.reset_cache()
        for blk in self.mtp:
            blk.attn.reset_cache()
        for (cid, _), (m_ckv, m_ik) in self.kv_mirrors.items():
            with torch.npu.device(self.devices[cid]):
                m_ckv.zero_()
                m_ik.zero_()
        for sh in self.shareds:
            sh.reset_request_state()
        self._slot_tokens = [[] for _ in range(self.cfg.max_batch_slots)]
        self._cached_tokens = self._slot_tokens[0]

    def reset_slot(self, slot_id: int = 0):
        for cid, dev in enumerate(self.devices):
            with torch.npu.device(dev):
                for lid in self.pp_plan.card_layers[cid]:
                    self.layers[lid].attn.reset_slot(slot_id)
                if cid == self.num_npus - 1:
                    for blk in self.mtp:
                        blk.attn.reset_slot(slot_id)
                for (m_cid, _), (m_ckv, m_ik) in self.kv_mirrors.items():
                    if m_cid == cid:
                        m_ckv[slot_id].zero_()
                        m_ik[slot_id].zero_()
        self._slot_tokens[slot_id] = []
        if slot_id == 0:
            self._cached_tokens = self._slot_tokens[0]

    def _snapshot_layers_range(self, lid_start: int, lid_end: int, slot_id: int) -> list:
        snaps = []
        for lid in range(lid_start, lid_end):
            blk = self.layers[lid]
            with torch.npu.device(blk.device):
                snaps.append((
                    blk.attn.window_kv_cache[slot_id : slot_id + 1].clone(),
                    blk.attn.compressor.snapshot_state(slot_id=slot_id) if blk.attn.compressor is not None else None,
                ))
        return snaps

    def _snapshot_decode_state(self, slot_id: int = 0):
        return self._snapshot_layers_range(0, self.cfg.n_layers, slot_id)

    def _snapshot_stage0_state(self, slot_id: int):
        return self._snapshot_layers_range(0, self.split_layer, slot_id)

    def _snapshot_stage1_state(self, slot_id: int):
        return self._snapshot_layers_range(self.split_layer, self.cfg.n_layers, slot_id)

    def _rollback_stage_layers(
        self, lid_start: int, lid_end: int, slot_id: int, cur_pos: int, n_kept: int, k_verify: int, snaps: list,
    ):
        win = self.cfg.window_size
        for idx, lid in enumerate(range(lid_start, lid_end)):
            blk = self.layers[lid]
            win_c, comp_s = snaps[idx]
            with torch.npu.device(blk.device):
                for rej_t in range(n_kept, k_verify):
                    wslot = (cur_pos + rej_t) % win
                    blk.attn.window_kv_cache[slot_id : slot_id + 1, wslot].copy_(win_c[:, wslot])
                if blk.attn.compressor is not None:
                    blk.attn.compressor.rollback_to_kept(cur_pos, n_kept, comp_s, slot_id=slot_id)

    def _kv_compat_tag(self) -> str:
        return f"v63:{self.decoder_replay_mode}:eng={int(self.engram_ready)}"

    def _capture_kv_snapshot_cpu(self, slot_id: int = 0) -> dict:
        n = len(self._slot_tokens[slot_id])
        g_kv = {}
        for lid in self.cfg.kv_source_layers:
            blk = self.layers[lid]
            c_len = n // blk.attn.compress_ratio
            entry = {
                "ckv": blk.attn.compress_kv_cache[slot_id : slot_id + 1, :c_len].detach().to("cpu", non_blocking=False).clone(),
                "ik": blk.attn.indexer.k_cache[slot_id : slot_id + 1, :c_len].detach().to("cpu", non_blocking=False).clone(),
            }
            if blk.attn.compressor is not None and blk.attn.compressor.compress_ratio > 1:
                entry["cs_kv"] = blk.attn.compressor.kv_state[slot_id : slot_id + 1].detach().to("cpu").clone()
                entry["cs_sc"] = blk.attn.compressor.score_state[slot_id : slot_id + 1].detach().to("cpu").clone()
            g_kv[lid] = entry
        win_all = torch.stack([blk.attn.window_kv_cache[slot_id].detach().to("cpu") for blk in self.layers], dim=0).clone()
        mtp_win = (
            torch.stack([mb.attn.window_kv_cache[slot_id].detach().to("cpu") for mb in self.mtp], dim=0).clone()
            if self.mtp else None
        )
        return {"n": n, "g_kv": g_kv, "win_all": win_all, "mtp_win": mtp_win}

    def _restore_kv_snapshot(self, snap: dict, tokens: list[int], slot_id: int = 0):
        self.reset_slot(slot_id)
        for lid, entry in snap["g_kv"].items():
            lid_i = int(lid)
            blk = self.layers[lid_i]
            ckv = entry["ckv"]
            ik = entry["ik"]
            c_len = ckv.size(1)
            with torch.npu.device(blk.device):
                if c_len > 0:
                    blk.attn.compress_kv_cache[slot_id : slot_id + 1, :c_len].copy_(ckv.to(blk.device, non_blocking=True))
                    blk.attn.indexer.k_cache[slot_id : slot_id + 1, :c_len].copy_(ik.to(blk.device, non_blocking=True))
                if "cs_kv" in entry and blk.attn.compressor is not None:
                    blk.attn.compressor.kv_state[slot_id : slot_id + 1].copy_(entry["cs_kv"][:1].to(blk.device, non_blocking=True))
                    blk.attn.compressor.score_state[slot_id : slot_id + 1].copy_(entry["cs_sc"][:1].to(blk.device, non_blocking=True))
            # Mirror restored global KV onto any consumer cards (PP=4/8)
            for mir_c in self.pp_plan.kv_mirrors.get(lid_i, []):
                if c_len > 0:
                    mir_dev = self.devices[mir_c]
                    m_ckv, m_ik = self.kv_mirrors[(mir_c, lid_i)]
                    with torch.npu.device(mir_dev):
                        m_ckv[slot_id : slot_id + 1, :c_len].copy_(ckv.to(mir_dev, non_blocking=True))
                        m_ik[slot_id : slot_id + 1, :c_len].copy_(ik.to(mir_dev, non_blocking=True))
        win_all = snap["win_all"]
        for cid, dev in enumerate(self.devices):
            with torch.npu.device(dev):
                for lid in self.pp_plan.card_layers[cid]:
                    self.layers[lid].attn.window_kv_cache[slot_id].copy_(win_all[lid].to(dev, non_blocking=True))
                if cid == self.num_npus - 1:
                    mtp_win = snap.get("mtp_win")
                    if mtp_win is not None and self.mtp:
                        for sid, mb in enumerate(self.mtp):
                            mb.attn.window_kv_cache[slot_id].copy_(mtp_win[sid].to(dev, non_blocking=True))
        for d in self.devices:
            torch.npu.synchronize(d)
        self._slot_tokens[slot_id] = list(tokens)
        if slot_id == 0:
            self._cached_tokens = self._slot_tokens[0]

    @torch.inference_mode()
    def forward_backbone(
        self, input_ids_cpu: torch.Tensor, start_pos: int, return_all_logits: bool = False,
        total_prompt_end: Optional[int] = None, slot_id: int = 0,
    ):
        """Run full 40-layer PP=N (1/2/4/8 NPUs) forward -> Norm -> LM Head for `slot_id`."""
        bsz, seqlen = input_ids_cpu.shape
        end_pos = start_pos + seqlen
        use_g = self.use_aclgraph and slot_id == 0 and start_pos > 0 and seqlen in (1, 3, 5)
        if use_g:
            for cid, dev in enumerate(self.devices):
                with torch.npu.device(dev):
                    self.shareds[cid].prepare_decode_step(start_pos, seqlen, self.cfg.window_size, dev)

        do_ps = self.enable_prompt_skip and (not return_all_logits) and (total_prompt_end is not None) and (seqlen >= 128)
        win = self.cfg.window_size
        ps_start_layer = self.cfg.candidate_source_layer  # Layer 20

        def _layer_req_start(lid_q: int) -> int:
            if not do_ps or lid_q < ps_start_layer:
                return start_pos
            if self.decoder_replay_mode == "bounded":
                return max(start_pos, total_prompt_end - win)
            req_in = win + (self.cfg.n_layers - 1 - lid_q) * (win - 1)
            return max(start_pos, total_prompt_end - req_in)

        engram_hashes = None
        eng_buf0 = None
        eng_buf1 = None
        if self.engram_ready and self.engram_hash is not None:
            engram_hashes = self._compute_engram_hashes_slot(input_ids_cpu, start_pos, slot_id)
            h_ids0 = engram_hashes[:, :, 0, :].contiguous()
            eng_buf0 = torch.empty(bsz, seqlen, h_ids0.size(-1), self.cfg.engram_head_dim, dtype=torch.float32)
            self.cpu_eng.lib.dsv41_engram_launch_async(0, h_ids0.data_ptr(), h_ids0.numel(), eng_buf0.data_ptr())

        if seqlen >= 128:
            for l1 in self.l1_caches:
                l1.flush_promotions()
        do_cold_pf = (
            (seqlen >= 128)
            and bool(self.cpu_eng.cold_map)
            and (self._max_cold_per_layer > 0)
            and (self.cpu_eng.ring_size >= 2 * self._max_cold_per_layer)
        )
        if do_cold_pf:
            self.cpu_eng.begin_cold_prefetch_pass()
            self.cpu_eng.start_layer_cold_prefetch(0)

        try:
            with torch.npu.device(self.devices[0]):
                h = self.embed(input_ids_cpu.to(self.devices[0]))
                h = h.unsqueeze(2).repeat(1, 1, self.cfg.hc_mult, 1).contiguous()
                pre_mix = torch.zeros(bsz, seqlen, self.cfg.hc_mult, dtype=torch.float32, device=self.devices[0])
                pre_mix[:, :, 0] = 1.0

            main_hiddens = []
            target_set = set(self.cfg.dspark_target_layer_ids)
            cur_start = start_pos

            for lid in range(self.cfg.n_layers):
                cid = self.pp_plan.layer_to_card[lid]
                dev = self.devices[cid]
                sh = self.shareds[cid]
                layer = self.layers[lid]

                if lid in self.pp_plan.stage_transitions:
                    h, pre_mix = self._sync_stage_transition(
                        lid, h, pre_mix, [slot_id], [cur_start], [end_pos - cur_start], use_g,
                    )

                with torch.npu.device(dev):
                    if do_cold_pf and _layer_req_start(lid) < end_pos:
                        self.cpu_eng.finish_layer_cold_prefetch()
                        if lid + 1 < self.cfg.n_layers and _layer_req_start(lid + 1) < end_pos:
                            self.cpu_eng.start_layer_cold_prefetch(lid + 1)

                    if lid == 1 and eng_buf0 is not None:
                        self.cpu_eng.lib.dsv41_engram_wait()
                        h_ids1 = engram_hashes[:, :, 1, :].contiguous()
                        eng_buf1 = torch.empty(bsz, seqlen, h_ids1.size(-1), self.cfg.engram_head_dim, dtype=torch.float32)
                        self.cpu_eng.lib.dsv41_engram_launch_async(1, h_ids1.data_ptr(), h_ids1.numel(), eng_buf1.data_ptr())
                        h = layer.engram(h, eng_buf0.flatten(-2), None)
                    elif lid == 14 and eng_buf1 is not None:
                        self.cpu_eng.lib.dsv41_engram_wait()
                        h = layer.engram(h, eng_buf1.flatten(-2), None)

                    if do_ps and lid == ps_start_layer:
                        cut_20 = min(seqlen, _layer_req_start(lid) - start_pos)
                        h, pre_mix = layer.forward_layer20_prompt_skip(
                            h, start_pos, pre_mix, sh, cut_20, slot_id=slot_id
                        )
                        if h is None:
                            # Sync newly updated L20 global KV to any downstream mirror cards (PP=4/8) before returning!
                            for mir_c in self.pp_plan.kv_mirrors.get(ps_start_layer, []):
                                m_ckv, m_ik = self.kv_mirrors[(mir_c, ps_start_layer)]
                                mir_dev = self.devices[mir_c]
                                with torch.npu.device(mir_dev):
                                    m_ckv[slot_id, start_pos:end_pos].copy_(
                                        layer.attn.compress_kv_cache[slot_id, start_pos:end_pos].contiguous().to(mir_dev)
                                    )
                                    m_ik[slot_id, start_pos:end_pos].copy_(
                                        layer.attn.indexer.k_cache[slot_id, start_pos:end_pos].contiguous().to(mir_dev)
                                    )
                            return None, None
                        cur_start = start_pos + cut_20
                        continue

                    if do_ps and lid > ps_start_layer:
                        req_s = _layer_req_start(lid)
                        if req_s >= end_pos:
                            return None, None
                        if req_s > cur_start:
                            drop = req_s - cur_start
                            h = h[:, drop:].contiguous()
                            pre_mix = pre_mix[:, drop:].contiguous()
                            if sh.candidates is not None:
                                sh.candidates = sh.candidates[:, drop:].contiguous()
                            if sh.topk_idxs is not None:
                                sh.topk_idxs = sh.topk_idxs[:, drop:].contiguous()
                            if sh.topk_idxs_pad512 is not None:
                                sh.topk_idxs_pad512 = sh.topk_idxs_pad512[:, drop:].contiguous()
                            cur_start = req_s

                    if self.enable_dspark and lid in target_set:
                        if do_ps:
                            main_hiddens.append(h[:, -min(win, h.size(1)):].mean(dim=2))
                        else:
                            main_hiddens.append(h.mean(dim=2))

                    h, pre_mix = layer(
                        h, cur_start, pre_mix, sh, None,
                        use_aclgraph=use_g, skip_old_win=(do_ps and cur_start > start_pos), slot_id=slot_id,
                    )

            last_dev = self.devices[-1]
            with torch.npu.device(last_dev):
                h_out = Dsv41Block.hc_pre(h, pre_mix)
                h_normed = self.norm(h_out)
                logits = self.head(h_normed if return_all_logits else h_normed[:, -1:]).float()
                if main_hiddens:
                    min_t = min(m.size(1) for m in main_hiddens)
                    main_hidden = torch.cat([m[:, -min_t:] for m in main_hiddens], dim=-1)
                else:
                    main_hidden = None
                return logits, main_hidden
        finally:
            if self.engram_ready:
                self.cpu_eng.lib.dsv41_engram_wait()
            with self.cpu_eng.cpu_moe_lock:
                self.cpu_eng.finish_decode_cold_prefetch()
            if do_cold_pf:
                self.cpu_eng.end_cold_prefetch_pass()

    def _prepare_cards_batch(
        self, card_ids: list[int], slot_ids: list[int], start_pos_list: list[int],
        seqlens: list[int], use_single_graph: bool,
    ) -> dict[int, tuple[Any, Any]]:
        T = sum(seqlens)
        out: dict[int, tuple[Any, Any]] = {}
        for cid in card_ids:
            dev = self.devices[cid]
            with torch.npu.device(dev):
                if use_single_graph:
                    self.shareds[cid].prepare_decode_step(start_pos_list[0], T, self.cfg.window_size, dev)
                    out[cid] = (None, None)
                else:
                    out[cid] = self.shareds[cid].prepare_flat_batch_step(
                        slot_ids, start_pos_list, seqlens, self.cfg.max_batch_slots,
                        self.cfg.window_size, dev, self.cfg.index_topk, self.cfg.rope_head_dim,
                    )
        return out

    @torch.inference_mode()
    def forward_full_batch(
        self, token_ids_list: list[list[int]], slot_ids: list[int], start_pos_list: list[int],
    ) -> tuple[list[torch.Tensor], list[Optional[torch.Tensor]]]:
        """Single-card (PP=1) or non-pipelined full 40-layer batched decode across M>=1 concurrent users."""
        M = len(slot_ids)
        seqlens = [len(t) for t in token_ids_list]
        T = sum(seqlens)
        flat_ids = [tok for seq in token_ids_list for tok in seq]
        ids_cpu = torch.tensor([flat_ids], dtype=torch.long)

        engram_hashes = None
        eng_buf0 = None
        eng_buf1 = None
        if self.engram_ready and self.engram_hash is not None:
            eh_parts = [
                self._compute_engram_hashes_slot(torch.tensor([token_ids_list[i]], dtype=torch.long), start_pos_list[i], slot_ids[i])
                for i in range(M)
            ]
            engram_hashes = torch.cat(eh_parts, dim=1)
            h_ids0 = engram_hashes[:, :, 0, :].contiguous()
            eng_buf0 = torch.empty(1, T, h_ids0.size(-1), self.cfg.engram_head_dim, dtype=torch.float32)
            self.cpu_eng.lib.dsv41_engram_launch_async(0, h_ids0.data_ptr(), h_ids0.numel(), eng_buf0.data_ptr())

        use_g = (M == 1 and slot_ids[0] == 0 and self.use_aclgraph and start_pos_list[0] > 0 and T in (1, 3, 5))
        binfo = self._prepare_cards_batch(list(range(self.num_npus)), slot_ids, start_pos_list, seqlens, use_g)
        try:
            with torch.npu.device(self.devices[0]):
                h = self.embed(ids_cpu.to(self.devices[0]))
                h = h.unsqueeze(2).repeat(1, 1, self.cfg.hc_mult, 1).contiguous()
                pre_mix = torch.zeros(1, T, self.cfg.hc_mult, dtype=torch.float32, device=self.devices[0])
                pre_mix[:, :, 0] = 1.0

            main_hiddens = []
            target_set = set(self.cfg.dspark_target_layer_ids)
            for lid in range(self.cfg.n_layers):
                cid = self.pp_plan.layer_to_card[lid]
                dev = self.devices[cid]
                if lid in self.pp_plan.stage_transitions:
                    h, pre_mix = self._sync_stage_transition(lid, h, pre_mix, slot_ids, start_pos_list, seqlens, use_g)
                with torch.npu.device(dev):
                    layer = self.layers[lid]
                    if lid == 1 and eng_buf0 is not None:
                        self.cpu_eng.lib.dsv41_engram_wait()
                        h_ids1 = engram_hashes[:, :, 1, :].contiguous()
                        eng_buf1 = torch.empty(1, T, h_ids1.size(-1), self.cfg.engram_head_dim, dtype=torch.float32)
                        self.cpu_eng.lib.dsv41_engram_launch_async(1, h_ids1.data_ptr(), h_ids1.numel(), eng_buf1.data_ptr())
                        h = layer.engram(h, eng_buf0.flatten(-2), None)
                    elif lid == 14 and eng_buf1 is not None:
                        self.cpu_eng.lib.dsv41_engram_wait()
                        h = layer.engram(h, eng_buf1.flatten(-2), None)
                    if self.enable_dspark and lid in target_set:
                        main_hiddens.append(h.mean(dim=2))
                    if use_g:
                        h, pre_mix = layer(h, start_pos_list[0], pre_mix, self.shareds[cid], None, use_aclgraph=True, slot_id=0)
                    else:
                        bpos, brope = binfo[cid]
                        h, pre_mix = layer.forward_decode_batch_slots(
                            h, pre_mix, slot_ids, start_pos_list, seqlens,
                            self.shareds[cid], bpos, brope, card_id=cid,
                        )
            with torch.npu.device(self.devices[-1]):
                h_out = Dsv41Block.hc_pre(h, pre_mix)
                logits_all = self.head(self.norm(h_out)).float()
                mh_all = torch.cat(main_hiddens, dim=-1) if main_hiddens else None
                logits_list, mh_list = [], []
                off = 0
                for si in seqlens:
                    logits_list.append(logits_all[:, off : off + si])
                    mh_list.append(mh_all[:, off : off + si] if mh_all is not None else None)
                    off += si
                return logits_list, mh_list
        finally:
            if self.engram_ready:
                self.cpu_eng.lib.dsv41_engram_wait()

    @torch.inference_mode()
    def forward_stage0_batch(
        self, token_ids_list: list[list[int]], slot_ids: list[int], start_pos_list: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Half-0 (Embed + L0..split_layer-1) across npu:0..N/2-1 for a micro-batch of M>=1 concurrent users."""
        M = len(slot_ids)
        seqlens = [len(t) for t in token_ids_list]
        T = sum(seqlens)
        flat_ids = [tok for seq in token_ids_list for tok in seq]
        ids_cpu = torch.tensor([flat_ids], dtype=torch.long)

        engram_hashes = None
        eng_buf0 = None
        eng_buf1 = None
        if self.engram_ready and self.engram_hash is not None:
            eh_parts = [
                self._compute_engram_hashes_slot(torch.tensor([token_ids_list[i]], dtype=torch.long), start_pos_list[i], slot_ids[i])
                for i in range(M)
            ]
            engram_hashes = torch.cat(eh_parts, dim=1)
            h_ids0 = engram_hashes[:, :, 0, :].contiguous()
            eng_buf0 = torch.empty(1, T, h_ids0.size(-1), self.cfg.engram_head_dim, dtype=torch.float32)
            self.cpu_eng.lib.dsv41_engram_launch_async(0, h_ids0.data_ptr(), h_ids0.numel(), eng_buf0.data_ptr())

        use_single_graph = (M == 1 and slot_ids[0] == 0 and self.use_aclgraph and start_pos_list[0] > 0 and T in (1, 3, 5))
        h0_cards = sorted(set(self.pp_plan.layer_to_card[: self.split_layer]))
        binfo = self._prepare_cards_batch(h0_cards, slot_ids, start_pos_list, seqlens, use_single_graph)
        try:
            with torch.npu.device(self.devices[0]):
                h = self.embed(ids_cpu.to(self.devices[0]))
                h = h.unsqueeze(2).repeat(1, 1, self.cfg.hc_mult, 1).contiguous()
                pre_mix = torch.zeros(1, T, self.cfg.hc_mult, dtype=torch.float32, device=self.devices[0])
                pre_mix[:, :, 0] = 1.0

            for lid in range(self.split_layer):
                cid = self.pp_plan.layer_to_card[lid]
                dev = self.devices[cid]
                if lid in self.pp_plan.stage_transitions:
                    h, pre_mix = self._sync_stage_transition(lid, h, pre_mix, slot_ids, start_pos_list, seqlens, use_single_graph)
                with torch.npu.device(dev):
                    layer = self.layers[lid]
                    if lid == 1 and eng_buf0 is not None:
                        self.cpu_eng.lib.dsv41_engram_wait()
                        h_ids1 = engram_hashes[:, :, 1, :].contiguous()
                        eng_buf1 = torch.empty(1, T, h_ids1.size(-1), self.cfg.engram_head_dim, dtype=torch.float32)
                        self.cpu_eng.lib.dsv41_engram_launch_async(1, h_ids1.data_ptr(), h_ids1.numel(), eng_buf1.data_ptr())
                        h = layer.engram(h, eng_buf0.flatten(-2), None)
                    elif lid == 14 and eng_buf1 is not None:
                        self.cpu_eng.lib.dsv41_engram_wait()
                        h = layer.engram(h, eng_buf1.flatten(-2), None)
                    if use_single_graph:
                        h, pre_mix = layer(h, start_pos_list[0], pre_mix, self.shareds[cid], None, use_aclgraph=True, slot_id=0)
                    else:
                        bpos, brope = binfo[cid]
                        h, pre_mix = layer.forward_decode_batch_slots(
                            h, pre_mix, slot_ids, start_pos_list, seqlens,
                            self.shareds[cid], bpos, brope, card_id=cid,
                        )
            torch.npu.synchronize(self.devices[self.pp_plan.layer_to_card[self.split_layer - 1]])
            return h, pre_mix
        finally:
            if self.engram_ready:
                self.cpu_eng.lib.dsv41_engram_wait()

    @torch.inference_mode()
    def forward_stage1_batch(
        self, h_prev: torch.Tensor, pre_mix_prev: torch.Tensor,
        slot_ids: list[int], start_pos_list: list[int], seqlens: list[int],
    ) -> tuple[list[torch.Tensor], list[Optional[torch.Tensor]]]:
        """Half-1 (L[split_layer..n_layers-1] + Norm + LM Head) across npu:N/2..N-1."""
        M = len(slot_ids)
        T = sum(seqlens)
        use_single_graph = (M == 1 and slot_ids[0] == 0 and self.use_aclgraph and start_pos_list[0] > 0 and T in (1, 3, 5))
        h1_cards = sorted(set(self.pp_plan.layer_to_card[self.split_layer :]))
        binfo = self._prepare_cards_batch(h1_cards, slot_ids, start_pos_list, seqlens, use_single_graph)

        h, pre_mix = self._sync_stage_transition(
            self.split_layer, h_prev, pre_mix_prev, slot_ids, start_pos_list, seqlens, use_single_graph,
        )
        main_hiddens = []
        target_set = set(self.cfg.dspark_target_layer_ids)
        for lid in range(self.split_layer, self.cfg.n_layers):
            cid = self.pp_plan.layer_to_card[lid]
            dev = self.devices[cid]
            if lid > self.split_layer and lid in self.pp_plan.stage_transitions:
                h, pre_mix = self._sync_stage_transition(lid, h, pre_mix, slot_ids, start_pos_list, seqlens, use_single_graph)
            with torch.npu.device(dev):
                if self.enable_dspark and lid in target_set:
                    main_hiddens.append(h.mean(dim=2))
                layer = self.layers[lid]
                if use_single_graph:
                    h, pre_mix = layer(h, start_pos_list[0], pre_mix, self.shareds[cid], None, use_aclgraph=True, slot_id=0)
                else:
                    bpos, brope = binfo[cid]
                    h, pre_mix = layer.forward_decode_batch_slots(
                        h, pre_mix, slot_ids, start_pos_list, seqlens,
                        self.shareds[cid], bpos, brope, card_id=cid,
                    )

        with torch.npu.device(self.devices[-1]):
            h_out = Dsv41Block.hc_pre(h, pre_mix)
            logits_all = self.head(self.norm(h_out)).float()
            mh_all = torch.cat(main_hiddens, dim=-1) if main_hiddens else None
            logits_list, mh_list = [], []
            off = 0
            for si in seqlens:
                logits_list.append(logits_all[:, off : off + si])
                mh_list.append(mh_all[:, off : off + si] if mh_all is not None else None)
                off += si
            return logits_list, mh_list

    @torch.inference_mode()
    def forward_pp_lockstep_half_cycle(
        self,
        s0_tok_lists: list[list[int]], s0_slots: list[int], s0_sps: list[int],
        s1_h_prev: torch.Tensor, s1_pm_prev: torch.Tensor,
        s1_slots: list[int], s1_sps: list[int], s1_seqlens: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[Optional[torch.Tensor]]]:
        """Generic Single-Threaded Lockstep Async Dual-Wave PP Half-Cycle (works for PP=2, PP=4, and PP=8!):
        Pumps Half-0 (L0..19 on npu:0..N/2-1) || Dynamic-NUMA CPU MoE || Half-1 (L20..39 on npu:N/2..N-1)
        in lockstep, hiding ~100% of NPU Attention/Indexer/Sinkhorn/Post latency behind CPU MoE with ZERO mutexes!
        """
        M0 = len(s0_slots)
        s0_seqlens = [len(t) for t in s0_tok_lists]
        T0 = sum(s0_seqlens)
        flat0 = [tok for seq in s0_tok_lists for tok in seq]
        ids0_cpu = torch.tensor([flat0], dtype=torch.long)

        M1 = len(s1_slots)
        T1 = sum(s1_seqlens)

        engram_hashes = None
        eng_buf0 = None
        eng_buf1 = None
        if self.engram_ready and self.engram_hash is not None:
            eh_parts = [
                self._compute_engram_hashes_slot(torch.tensor([s0_tok_lists[i]], dtype=torch.long), s0_sps[i], s0_slots[i])
                for i in range(M0)
            ]
            engram_hashes = torch.cat(eh_parts, dim=1)
            h_ids0 = engram_hashes[:, :, 0, :].contiguous()
            eng_buf0 = torch.empty(1, T0, h_ids0.size(-1), self.cfg.engram_head_dim, dtype=torch.float32)
            self.cpu_eng.lib.dsv41_engram_launch_async(0, h_ids0.data_ptr(), h_ids0.numel(), eng_buf0.data_ptr())

        use_g0 = (M0 == 1 and s0_slots[0] == 0 and self.use_aclgraph and s0_sps[0] > 0 and T0 in (1, 3, 5))
        use_g1 = (M1 == 1 and s1_slots[0] == 0 and self.use_aclgraph and s1_sps[0] > 0 and T1 in (1, 3, 5))

        h0_cards = sorted(set(self.pp_plan.layer_to_card[: self.split_layer]))
        h1_cards = sorted(set(self.pp_plan.layer_to_card[self.split_layer :]))
        binfo0 = self._prepare_cards_batch(h0_cards, s0_slots, s0_sps, s0_seqlens, use_g0)
        binfo1 = self._prepare_cards_batch(h1_cards, s1_slots, s1_sps, s1_seqlens, use_g1)

        try:
            with torch.npu.device(self.devices[0]):
                h2 = self.embed(ids0_cpu.to(self.devices[0]))
                h2 = h2.unsqueeze(2).repeat(1, 1, self.cfg.hc_mult, 1).contiguous()
                pm2 = torch.zeros(1, T0, self.cfg.hc_mult, dtype=torch.float32, device=self.devices[0])
                pm2[:, :, 0] = 1.0

            h3, pm3 = self._sync_stage_transition(
                self.split_layer, s1_h_prev, s1_pm_prev, s1_slots, s1_sps, s1_seqlens, use_g1,
            )

            n_half = self.split_layer
            main_hiddens = []
            target_set = set(self.cfg.dspark_target_layer_ids)

            c2_0 = self.pp_plan.layer_to_card[0]
            bpos2_0, brope2_0 = binfo0[c2_0]
            ctx2 = self.layers[0].decode_pre_enqueue(
                h2, pm2, s0_slots, s0_sps, s0_seqlens, self.shareds[c2_0], bpos2_0, brope2_0,
                use_solo_graph=use_g0, card_id=c2_0,
            )

            for k in range(n_half):
                l2_blk = self.layers[k]
                l3_id = n_half + k
                l3_blk = self.layers[l3_id]
                c3 = self.pp_plan.layer_to_card[l3_id]

                # 1. Launch CPU MoE ASYNC for Half-0 L[k] + Half-0 L1-Hot
                mh2 = l2_blk.decode_moe_launch(ctx2)

                # 2. IMMEDIATELY enqueue Half-1 L[20+k] Pre-MoE (hidden behind CPU running Half-0 L[k])
                if k > 0 and l3_id in self.pp_plan.stage_transitions:
                    h3, pm3 = self._sync_stage_transition(l3_id, h3, pm3, s1_slots, s1_sps, s1_seqlens, use_g1)
                if self.enable_dspark and l3_id in target_set:
                    with torch.npu.device(self.devices[c3]):
                        main_hiddens.append(h3.mean(dim=2))
                bpos3, brope3 = binfo1[c3]
                ctx3 = l3_blk.decode_pre_enqueue(
                    h3, pm3, s1_slots, s1_sps, s1_seqlens, self.shareds[c3], bpos3, brope3,
                    use_solo_graph=use_g1, card_id=c3,
                )

                # 3. Wait CPU MoE for Half-0 L[k] + enqueue Half-0 L[k] Post-MoE
                h2, pm2 = l2_blk.decode_moe_finish_and_post_enqueue(ctx2, mh2)

                # 4. Launch CPU MoE ASYNC for Half-1 L[20+k] + Half-1 L1-Hot
                mh3 = l3_blk.decode_moe_launch(ctx3)

                # 5. IMMEDIATELY enqueue Half-0 L[k+1] Pre-MoE (hidden behind CPU running Half-1 L[20+k])
                if k + 1 < n_half:
                    nxt_lid = k + 1
                    nxt_c2 = self.pp_plan.layer_to_card[nxt_lid]
                    nxt_l2 = self.layers[nxt_lid]
                    if nxt_lid in self.pp_plan.stage_transitions:
                        h2, pm2 = self._sync_stage_transition(nxt_lid, h2, pm2, s0_slots, s0_sps, s0_seqlens, use_g0)
                    if nxt_lid == 1 and eng_buf0 is not None:
                        with torch.npu.device(self.devices[nxt_c2]):
                            self.cpu_eng.lib.dsv41_engram_wait()
                            h_ids1 = engram_hashes[:, :, 1, :].contiguous()
                            eng_buf1 = torch.empty(1, T0, h_ids1.size(-1), self.cfg.engram_head_dim, dtype=torch.float32)
                            self.cpu_eng.lib.dsv41_engram_launch_async(1, h_ids1.data_ptr(), h_ids1.numel(), eng_buf1.data_ptr())
                            h2 = nxt_l2.engram(h2, eng_buf0.flatten(-2), None)
                    elif nxt_lid == 14 and eng_buf1 is not None:
                        with torch.npu.device(self.devices[nxt_c2]):
                            self.cpu_eng.lib.dsv41_engram_wait()
                            h2 = nxt_l2.engram(h2, eng_buf1.flatten(-2), None)
                    bpos2_n, brope2_n = binfo0[nxt_c2]
                    ctx2 = nxt_l2.decode_pre_enqueue(
                        h2, pm2, s0_slots, s0_sps, s0_seqlens, self.shareds[nxt_c2], bpos2_n, brope2_n,
                        use_solo_graph=use_g0, card_id=nxt_c2,
                    )

                # 6. Wait CPU MoE for Half-1 L[20+k] + enqueue Half-1 L[20+k] Post-MoE
                h3, pm3 = l3_blk.decode_moe_finish_and_post_enqueue(ctx3, mh3)

            with torch.npu.device(self.devices[-1]):
                h_out = Dsv41Block.hc_pre(h3, pm3)
                logits_all = self.head(self.norm(h_out)).float()
                mh_all = torch.cat(main_hiddens, dim=-1) if main_hiddens else None
                logits_list, mh_list = [], []
                off = 0
                for si in s1_seqlens:
                    logits_list.append(logits_all[:, off : off + si])
                    mh_list.append(mh_all[:, off : off + si] if mh_all is not None else None)
                    off += si
            torch.npu.synchronize(self.devices[self.pp_plan.layer_to_card[n_half - 1]])
            return h2, pm2, logits_list, mh_list
        finally:
            if self.engram_ready:
                self.cpu_eng.lib.dsv41_engram_wait()

    @torch.inference_mode()
    def ingest_dspark_prefix(self, main_hidden: torch.Tensor, start_pos: int, slot_id: int = 0):
        if main_hidden is None or main_hidden.size(1) == 0:
            return
        last_dev = self.devices[-1]
        with torch.npu.device(last_dev):
            main_x = self.mtp[0].main_norm(self.mtp[0].main_proj(main_hidden))
            for blk in self.mtp:
                blk.ingest_dspark_kv(main_x, start_pos, slot_id=slot_id)

    @torch.inference_mode()
    def forward_dspark_draft(
        self, last_token_id: int, main_hidden: torch.Tensor, start_pos: int,
        temperature: float = 0.0, slot_id: int = 0,
    ):
        last_dev = self.devices[-1]
        with torch.npu.device(last_dev):
            main_x = self.mtp[0].main_norm(self.mtp[0].main_proj(main_hidden))
            bs = self.cfg.dspark_block_size
            draft_ids = torch.full((1, bs), self.cfg.dspark_noise_token_id, dtype=torch.long)
            draft_ids[0, 0] = last_token_id
            h = F.embedding(draft_ids, self._embed_cpu).to(last_dev)
            h = h.unsqueeze(2).repeat(1, 1, self.cfg.hc_mult, 1).contiguous()
            pm = torch.zeros(1, bs, self.cfg.hc_mult, dtype=torch.float32, device=last_dev)
            pm[:, :, 0] = 1.0
            for blk in self.mtp:
                h, pm = blk.forward_dspark(h, start_pos, pm, main_x, use_aclgraph=self.use_aclgraph, slot_id=slot_id)

            last_blk = self.mtp[-1]
            h_c = Dsv41Block.hc_pre(h, pm)
            logits = self.head(last_blk.norm(h_c)).float()
            out_ids = torch.empty(1, bs + 1, dtype=torch.long, device=last_dev)
            out_ids[0, 0] = last_token_id
            m_embeds = []
            for i in range(bs):
                l_bias, m_emb = last_blk.markov_head(out_ids[:, i])
                logits[:, i].add_(l_bias)
                m_embeds.append(m_emb)
                out_ids[:, i + 1] = sample_token(logits[:, i], temperature=temperature)
            conf = torch.sigmoid(last_blk.confidence_head(h_c, torch.stack(m_embeds, dim=1)))
            return out_ids[0, 1:].tolist(), conf[0].tolist()

    @torch.inference_mode()
    def generate_stream(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        eos_id: int = 1,
        use_dspark: Optional[bool] = None,
        prefill_chunk: int = 8192,
        enable_prefix_cache: bool = True,
    ) -> Iterator[dict]:
        do_spec = self.enable_dspark if use_dspark is None else (use_dspark and self.enable_dspark)
        if temperature > 1e-5:
            do_spec = False

        t_pf0 = time.perf_counter()
        n_prompt = len(prompt_ids)
        pos = 0
        kv_source = "miss"
        if enable_prefix_cache and self._cached_tokens and len(self._cached_tokens) < n_prompt:
            c_len = len(self._cached_tokens)
            if prompt_ids[:c_len] == self._cached_tokens:
                pos = c_len
                kv_source = "hbm"
        if pos == 0 and enable_prefix_cache and self.kv_store.enabled:
            hit = self.kv_store.find_longest_prefix(prompt_ids, self._kv_compat_tag())
            if hit is not None:
                h_key, h_len = hit
                snap = self.kv_store.load_snapshot(h_key)
                if snap is not None:
                    self._restore_kv_snapshot(snap, prompt_ids[:h_len])
                    pos = h_len
                    kv_source = "nvme"
        if pos == 0:
            self.reset_caches()
        cached_prefix_tokens = pos

        logits = None
        main_hidden = None
        win = self.cfg.window_size
        while pos < n_prompt:
            end = min(n_prompt, pos + prefill_chunk)
            if self.decoder_replay_mode == "bounded" and end < n_prompt and (n_prompt - end) < win:
                end = max(pos + 1, n_prompt - win)
            chunk = torch.tensor([prompt_ids[pos:end]], dtype=torch.long)
            c_logits, mh = self.forward_backbone(chunk, pos, return_all_logits=False, total_prompt_end=n_prompt)
            if c_logits is not None:
                logits = c_logits
            if self.enable_dspark and mh is not None:
                self.ingest_dspark_prefix(mh, end - mh.size(1))
            self._cached_tokens.extend(prompt_ids[pos:end])
            if mh is not None:
                main_hidden = mh[:, -1:]
            pos = end

        torch.npu.synchronize(self.devices[-1])
        t_pf = time.perf_counter() - t_pf0

        next_tok = int(sample_token(logits[0, 0], temperature=temperature, top_p=top_p).item())
        generated = [next_tok]
        yield {
            "token_id": next_tok, "phase": "prefill", "prefill_ms": t_pf * 1000.0,
            "prompt_tokens": n_prompt, "cached_prefix_tokens": cached_prefix_tokens,
            "kv_cache_source": kv_source,
        }
        cur_pos = n_prompt
        t_dec0 = time.perf_counter()
        n_dec_toks = 0
        spec_steps = 0
        spec_accepted_total = 0

        try:
            if next_tok == eos_id or max_new_tokens <= 1:
                return

            if not do_spec:
                while len(generated) < max_new_tokens:
                    inp = torch.tensor([[next_tok]], dtype=torch.long)
                    logits, mh_s = self.forward_backbone(inp, cur_pos, return_all_logits=False)
                    if self.enable_dspark and mh_s is not None:
                        self.ingest_dspark_prefix(mh_s, cur_pos)
                    self._cached_tokens.append(next_tok)
                    next_tok = int(sample_token(logits[0, 0], temperature=temperature, top_p=top_p).item())
                    cur_pos += 1
                    generated.append(next_tok)
                    n_dec_toks += 1
                    yield {"token_id": next_tok, "phase": "decode", "decode_tps": n_dec_toks / max(time.perf_counter() - t_dec0, 1e-6)}
                    if next_tok == eos_id:
                        break
            else:
                while len(generated) < max_new_tokens:
                    drafts, conf = self.forward_dspark_draft(next_tok, main_hidden, cur_pos - 1, temperature=0.0)
                    rem_budget = max_new_tokens - len(generated)
                    k_verify = self.draft_policy.choose_verify_len(conf, rem_budget)
                    if k_verify <= 1:
                        t_b1_0 = time.perf_counter()
                        inp = torch.tensor([[next_tok]], dtype=torch.long)
                        logits, mh = self.forward_backbone(inp, cur_pos, return_all_logits=False)
                        self.draft_policy.record(1, (time.perf_counter() - t_b1_0) * 1000.0, 1)
                        self._cached_tokens.append(next_tok)
                        next_tok = int(logits[0, 0].argmax().item())
                        main_hidden = mh[:, -1:]
                        cur_pos += 1
                        generated.append(next_tok)
                        n_dec_toks += 1
                        yield {
                            "token_id": next_tok, "phase": "decode_b1_adapt",
                            "decode_tps": n_dec_toks / max(time.perf_counter() - t_dec0, 1e-6),
                            "avg_accept": spec_accepted_total / max(spec_steps, 1),
                        }
                        if next_tok == eos_id:
                            break
                        continue

                    k_draft = k_verify - 1
                    verify_ids = [next_tok] + drafts[:k_draft]
                    snap = self._snapshot_decode_state()
                    t_v0 = time.perf_counter()
                    inp_v = torch.tensor([verify_ids], dtype=torch.long)
                    logits_v, mh_v = self.forward_backbone(inp_v, cur_pos, return_all_logits=True)
                    preds = logits_v[0].argmax(dim=-1).tolist()

                    n_acc = 0
                    for j in range(k_draft):
                        if preds[j] == eos_id or (j + 1) >= rem_budget:
                            break
                        if preds[j] == drafts[j]:
                            n_acc += 1
                        else:
                            break
                    emitted = preds[: n_acc + 1]
                    self.draft_policy.record(k_verify, (time.perf_counter() - t_v0) * 1000.0, len(emitted), conf)
                    spec_steps += 1
                    spec_accepted_total += len(emitted)

                    if n_acc < k_draft:
                        self._rollback_stage_layers(0, self.cfg.n_layers, 0, cur_pos, n_acc + 1, k_verify, snap)

                    old_cur_pos = cur_pos
                    acc_mh = mh_v[:, : n_acc + 1]
                    self._cached_tokens.extend(verify_ids[: n_acc + 1])
                    cur_pos += n_acc + 1
                    main_hidden = acc_mh[:, -1:]
                    next_tok = emitted[-1]
                    if n_acc > 0:
                        self.ingest_dspark_prefix(acc_mh[:, :-1], old_cur_pos)

                    hit_eos = False
                    for tok_i in emitted:
                        generated.append(tok_i)
                        n_dec_toks += 1
                        yield {
                            "token_id": tok_i, "phase": f"decode_dspark_b{k_verify}",
                            "decode_tps": n_dec_toks / max(time.perf_counter() - t_dec0, 1e-6),
                            "avg_accept": spec_accepted_total / max(spec_steps, 1),
                        }
                        if tok_i == eos_id or len(generated) >= max_new_tokens:
                            hit_eos = True
                            break
                    if hit_eos:
                        break
        finally:
            if enable_prefix_cache and self.kv_store.enabled and len(self._cached_tokens) >= self.kv_store.min_tokens:
                if len(self._cached_tokens) > cached_prefix_tokens:
                    if self.enable_dspark and main_hidden is not None and cur_pos > 0:
                        self.ingest_dspark_prefix(main_hidden, cur_pos - 1)
                    snap_cpu = self._capture_kv_snapshot_cpu()
                    self.kv_store.save_snapshot_async(self._cached_tokens, self._kv_compat_tag(), snap_cpu)

    def save_tier_plan(self, path: str = "./data/tier_plan.json") -> dict[str, list[int]]:
        plan: dict[str, list[int]] = {}
        for lid, blk in enumerate(self.layers):
            cnts = blk.ffn.expert_counts.astype(np.int64)
            bias = blk.ffn.gate.bias.detach().cpu().numpy()
            plan[str(lid)] = sorted(range(len(cnts)), key=lambda e: (-int(cnts[e]), float(bias[e])))
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(plan, f)
        if self.mtp:
            dplan: dict[str, list[int]] = {}
            for sid, blk in enumerate(self.mtp):
                cnts = blk.ffn.expert_counts.astype(np.int64)
                bias = blk.ffn.gate.bias.detach().cpu().numpy()
                dplan[str(sid)] = sorted(range(len(cnts)), key=lambda e: (-int(cnts[e]), float(bias[e])))
            dpath = os.path.join(os.path.dirname(os.path.abspath(path)), "tier_plan_dspark.json")
            with open(dpath, "w") as f:
                json.dump(dplan, f)
        return plan

    def start_scheduler(self) -> "ContinuousBatchScheduler":
        if self.scheduler is None:
            self.scheduler = ContinuousBatchScheduler(self)
            self.scheduler.start()
        return self.scheduler

    def shutdown(self):
        if self.scheduler is not None:
            self.scheduler.stop()
            self.scheduler = None
        self.kv_store.flush()
        for blk in self.layers:
            for gb in blk._decode_graphs.values():
                gb.reset_graphs()
            blk._decode_graphs.clear()
            for gb in blk._batch_graphs.values():
                gb.reset_graphs()
            blk._batch_graphs.clear()
        for mb in self.mtp:
            if mb._dspark_graph is not None:
                mb._dspark_graph.reset_graphs()
                mb._dspark_graph = None
        self.cpu_eng.shutdown()


# ============================================================================
# Continuous Batching + Generic PP=N (1 / 2 / 4 / 8) Micro-Batch Scheduler
# ============================================================================

@dataclass
class _UserSession:
    req_id: str
    prompt_ids: list[int]
    max_new_tokens: int
    temperature: float
    top_p: float
    eos_id: int
    do_spec: bool
    enable_prefix_cache: bool
    out_q: queue.Queue = field(default_factory=queue.Queue)
    cancel_ev: threading.Event = field(default_factory=threading.Event)
    slot_id: int = -1
    prefill_pos: int = 0
    cached_prefix_tokens: int = 0
    kv_source: str = "miss"
    t_pf0: float = 0.0
    t_dec0: float = 0.0
    cur_pos: int = 0
    next_tok: int = -1
    main_hidden: Optional[torch.Tensor] = None
    drafts: Optional[list[int]] = None
    conf: Optional[list[float]] = None
    generated: list[int] = field(default_factory=list)
    n_dec_toks: int = 0
    spec_steps: int = 0
    spec_accepted_total: int = 0
    done: bool = False


@dataclass
class _MBItem:
    sess: _UserSession
    token_ids: list[int]
    start_pos: int
    k_verify: int
    drafts: Optional[list[int]]
    conf: Optional[list[float]]
    snap_h0: Optional[list]
    snap_h1: Optional[list]


class ContinuousBatchScheduler:
    """Token-Level Continuous Batching Scheduler for PP=1 (fused multi-slot) and PP=2/4/8 (Lockstep Dual-Wave PP)."""
    def __init__(self, model: DeepSeekV41HybridModel, prefill_chunk_solo: int = 8192, prefill_chunk_shared: int = 4096):
        self.model = model
        self.max_slots = model.cfg.max_batch_slots
        self.prefill_chunk_solo = prefill_chunk_solo
        self.prefill_chunk_shared = prefill_chunk_shared

        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._waiting: list[_UserSession] = []
        self._exclusive_reqs: list[tuple[Any, threading.Event, list]] = []
        self._stop = False
        self._thread: Optional[threading.Thread] = None

        self._active_by_slot: dict[int, _UserSession] = {}
        self._slot_last_used: list[float] = [0.0] * self.max_slots

        self.total_requests_served: int = 0
        self.total_tokens_emitted: int = 0
        self.pp_overlapped_cycles: int = 0
        self.batched_decode_steps: int = 0
        self.solo_decode_steps: int = 0
        self.hbm_prefix_hits: int = 0

    def start(self):
        if self._thread is None:
            self._stop = False
            self._thread = threading.Thread(target=self._run_loop, name="dsv41-cb-scheduler", daemon=True)
            self._thread.start()

    def stop(self):
        with self._wake:
            self._stop = True
            self._wake.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=30.0)
            self._thread = None

    def submit(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        eos_id: int = 1,
        use_dspark: Optional[bool] = None,
        enable_prefix_cache: bool = True,
    ) -> tuple[queue.Queue, threading.Event]:
        do_spec = self.model.enable_dspark if use_dspark is None else (use_dspark and self.model.enable_dspark)
        if temperature > 1e-5:
            do_spec = False
        sess = _UserSession(
            req_id=f"r-{time.monotonic_ns()}",
            prompt_ids=list(prompt_ids),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            eos_id=eos_id,
            do_spec=do_spec,
            enable_prefix_cache=enable_prefix_cache,
        )
        with self._wake:
            self._waiting.append(sess)
            self._wake.notify_all()
        return sess.out_q, sess.cancel_ev

    def run_exclusive(self, fn):
        ev = threading.Event()
        res_box: list = []
        with self._wake:
            self._exclusive_reqs.append((fn, ev, res_box))
            self._wake.notify_all()
        ev.wait()
        if res_box and isinstance(res_box[0], BaseException):
            raise res_box[0]
        return res_box[0] if res_box else None

    def stats(self) -> dict:
        with self._lock:
            n_wait = len(self._waiting)
        return {
            "num_npus": self.model.num_npus,
            "lockstep_dual_wave": self.model.pp_plan.supports_lockstep_dual_wave,
            "max_batch_slots": self.max_slots,
            "active_users": len(self._active_by_slot),
            "waiting_users": n_wait,
            "total_requests_served": self.total_requests_served,
            "total_tokens_emitted": self.total_tokens_emitted,
            "pp_overlapped_cycles": self.pp_overlapped_cycles,
            "batched_decode_steps": self.batched_decode_steps,
            "solo_decode_steps": self.solo_decode_steps,
            "hbm_prefix_hits": self.hbm_prefix_hits,
        }

    def _alloc_slot_and_restore_prefix(self, sess: _UserSession) -> int:
        idle = [s for s in range(self.max_slots) if s not in self._active_by_slot]
        assert idle, "No idle slot available"
        n_prompt = len(sess.prompt_ids)
        sess.t_pf0 = time.perf_counter()

        best_hbm_slot = -1
        best_hbm_len = 0
        if sess.enable_prefix_cache:
            for s in idle:
                toks = self.model._slot_tokens[s]
                c_len = len(toks)
                if 0 < c_len < n_prompt and c_len > best_hbm_len and sess.prompt_ids[:c_len] == toks:
                    best_hbm_slot = s
                    best_hbm_len = c_len
        if best_hbm_slot >= 0:
            sess.slot_id = best_hbm_slot
            sess.prefill_pos = best_hbm_len
            sess.cached_prefix_tokens = best_hbm_len
            sess.kv_source = "hbm"
            self.hbm_prefix_hits += 1
            self._slot_last_used[best_hbm_slot] = time.monotonic()
            return best_hbm_slot

        if 0 in idle and not self.model._slot_tokens[0]:
            chosen = 0
        else:
            empty_idle = [s for s in idle if not self.model._slot_tokens[s]]
            chosen = min(empty_idle) if empty_idle else min(idle, key=lambda s: self._slot_last_used[s])
        sess.slot_id = chosen
        self._slot_last_used[chosen] = time.monotonic()

        if sess.enable_prefix_cache and self.model.kv_store.enabled:
            hit = self.model.kv_store.find_longest_prefix(sess.prompt_ids, self.model._kv_compat_tag())
            if hit is not None:
                h_key, h_len = hit
                snap = self.model.kv_store.load_snapshot(h_key)
                if snap is not None:
                    self.model._restore_kv_snapshot(snap, sess.prompt_ids[:h_len], slot_id=chosen)
                    sess.prefill_pos = h_len
                    sess.cached_prefix_tokens = h_len
                    sess.kv_source = "nvme"
                    return chosen

        self.model.reset_slot(chosen)
        sess.prefill_pos = 0
        sess.cached_prefix_tokens = 0
        sess.kv_source = "miss"
        return chosen

    def _finalize_session(self, sess: _UserSession):
        slot = sess.slot_id
        try:
            if (
                sess.enable_prefix_cache
                and self.model.kv_store.enabled
                and len(self.model._slot_tokens[slot]) >= self.model.kv_store.min_tokens
                and len(self.model._slot_tokens[slot]) > sess.cached_prefix_tokens
            ):
                if self.model.enable_dspark and sess.main_hidden is not None and sess.cur_pos > 0:
                    self.model.ingest_dspark_prefix(sess.main_hidden, sess.cur_pos - 1, slot_id=slot)
                snap_cpu = self.model._capture_kv_snapshot_cpu(slot_id=slot)
                self.model.kv_store.save_snapshot_async(
                    self.model._slot_tokens[slot], self.model._kv_compat_tag(), snap_cpu
                )
        except Exception as ex:
            print(f"[SCHED] KV persist warning slot={slot}: {ex}", flush=True)
        finally:
            self._slot_last_used[slot] = time.monotonic()
            self._active_by_slot.pop(slot, None)
            self.total_requests_served += 1
            sess.out_q.put(None)

    def _run_prefill_one_chunk(self, sess: _UserSession, chunk_sz: int):
        n_prompt = len(sess.prompt_ids)
        pos = sess.prefill_pos
        win = self.model.cfg.window_size
        end = min(n_prompt, pos + chunk_sz)
        if self.model.decoder_replay_mode == "bounded" and end < n_prompt and (n_prompt - end) < win:
            end = max(pos + 1, n_prompt - win)
        chunk = torch.tensor([sess.prompt_ids[pos:end]], dtype=torch.long)
        c_logits, mh = self.model.forward_backbone(
            chunk, pos, return_all_logits=False, total_prompt_end=n_prompt, slot_id=sess.slot_id
        )
        if self.model.enable_dspark and mh is not None:
            self.model.ingest_dspark_prefix(mh, end - mh.size(1), slot_id=sess.slot_id)
        self.model._slot_tokens[sess.slot_id].extend(sess.prompt_ids[pos:end])
        if mh is not None:
            sess.main_hidden = mh[:, -1:]
        sess.prefill_pos = end

        if sess.prefill_pos >= n_prompt:
            torch.npu.synchronize(self.model.devices[-1])
            t_pf = time.perf_counter() - sess.t_pf0
            next_tok = int(sample_token(c_logits[0, 0], temperature=sess.temperature, top_p=sess.top_p).item())
            sess.next_tok = next_tok
            sess.cur_pos = n_prompt
            sess.t_dec0 = time.perf_counter()
            sess.generated.append(next_tok)
            self.total_tokens_emitted += 1
            sess.out_q.put({
                "token_id": next_tok, "phase": "prefill", "prefill_ms": t_pf * 1000.0,
                "prompt_tokens": n_prompt, "cached_prefix_tokens": sess.cached_prefix_tokens,
                "kv_cache_source": sess.kv_source,
            })
            if next_tok == sess.eos_id or sess.max_new_tokens <= 1 or sess.cancel_ev.is_set():
                sess.done = True
                self._finalize_session(sess)
            elif sess.do_spec and sess.main_hidden is not None:
                sess.drafts, sess.conf = self.model.forward_dspark_draft(
                    sess.next_tok, sess.main_hidden, sess.cur_pos - 1, temperature=0.0, slot_id=sess.slot_id
                )

    def _prepare_mb(self, sessions: list[_UserSession], max_verify_b: int) -> list[_MBItem]:
        items: list[_MBItem] = []
        for sess in sessions:
            rem_budget = sess.max_new_tokens - len(sess.generated)
            if sess.do_spec and sess.drafts is not None and sess.conf is not None and rem_budget > 1:
                k_ver = self.model.draft_policy.choose_verify_len(sess.conf, min(rem_budget, max_verify_b))
                if k_ver > max_verify_b:
                    k_ver = max_verify_b
                if k_ver > 1:
                    k_draft = k_ver - 1
                    toks = [sess.next_tok] + sess.drafts[:k_draft]
                    snap_h0 = self.model._snapshot_stage0_state(sess.slot_id)
                    snap_h1 = self.model._snapshot_stage1_state(sess.slot_id) if self.model.split_layer < self.model.cfg.n_layers else None
                    items.append(_MBItem(sess, toks, sess.cur_pos, k_ver, sess.drafts[:k_draft], sess.conf, snap_h0, snap_h1))
                    continue
            items.append(_MBItem(sess, [sess.next_tok], sess.cur_pos, 1, None, None, None, None))
        return items

    def _finish_stage1(
        self, items: list[_MBItem], logits_list: list[torch.Tensor], mh_list: list[Optional[torch.Tensor]],
        dt_ms: float, update_ema: bool = True,
    ) -> tuple[list[tuple], list[_UserSession]]:
        pending_h0_rollbacks: list[tuple] = []
        finished: list[_UserSession] = []
        per_req_dt = dt_ms / max(len(items), 1)
        for item, logits_i, mh_i in zip(items, logits_list, mh_list):
            sess = item.sess
            slot = sess.slot_id
            rem_budget = sess.max_new_tokens - len(sess.generated)
            if item.k_verify <= 1:
                new_tok = int(sample_token(logits_i[0, 0], temperature=sess.temperature, top_p=sess.top_p).item())
                if sess.do_spec:
                    self.model.draft_policy.record(1, per_req_dt, 1, update_ema=update_ema)
                if self.model.enable_dspark and mh_i is not None and not sess.do_spec:
                    self.model.ingest_dspark_prefix(mh_i, sess.cur_pos, slot_id=slot)
                self.model._slot_tokens[slot].append(sess.next_tok)
                sess.cur_pos += 1
                if mh_i is not None:
                    sess.main_hidden = mh_i[:, -1:]
                sess.next_tok = new_tok
                sess.generated.append(new_tok)
                sess.n_dec_toks += 1
                self.total_tokens_emitted += 1
                sess.out_q.put({
                    "token_id": new_tok,
                    "phase": "decode_b1_adapt" if sess.do_spec else "decode",
                    "decode_tps": sess.n_dec_toks / max(time.perf_counter() - sess.t_dec0, 1e-6),
                    "avg_accept": sess.spec_accepted_total / max(sess.spec_steps, 1),
                })
                if new_tok == sess.eos_id or len(sess.generated) >= sess.max_new_tokens or sess.cancel_ev.is_set():
                    sess.done = True
                    finished.append(sess)
                elif sess.do_spec and sess.main_hidden is not None:
                    sess.drafts, sess.conf = self.model.forward_dspark_draft(
                        sess.next_tok, sess.main_hidden, sess.cur_pos - 1, temperature=0.0, slot_id=slot
                    )
            else:
                k_draft = item.k_verify - 1
                preds = logits_i[0].argmax(dim=-1).tolist()
                n_acc = 0
                for j in range(k_draft):
                    if preds[j] == sess.eos_id or (j + 1) >= rem_budget:
                        break
                    if preds[j] == item.drafts[j]:
                        n_acc += 1
                    else:
                        break
                emitted = preds[: n_acc + 1]
                self.model.draft_policy.record(item.k_verify, per_req_dt, len(emitted), item.conf, update_ema=update_ema)
                sess.spec_steps += 1
                sess.spec_accepted_total += len(emitted)

                if n_acc < k_draft:
                    if item.snap_h1 is not None:
                        self.model._rollback_stage_layers(
                            self.model.split_layer, self.model.cfg.n_layers,
                            slot, item.start_pos, n_acc + 1, item.k_verify, item.snap_h1,
                        )
                    pending_h0_rollbacks.append((slot, item.start_pos, n_acc + 1, item.k_verify, item.snap_h0))

                old_pos = sess.cur_pos
                acc_mh = mh_i[:, : n_acc + 1] if mh_i is not None else None
                self.model._slot_tokens[slot].extend(item.token_ids[: n_acc + 1])
                sess.cur_pos += n_acc + 1
                if acc_mh is not None:
                    sess.main_hidden = acc_mh[:, -1:]
                sess.next_tok = emitted[-1]
                if n_acc > 0 and acc_mh is not None:
                    self.model.ingest_dspark_prefix(acc_mh[:, :-1], old_pos, slot_id=slot)

                hit_end = sess.cancel_ev.is_set()
                for tok_i in emitted:
                    sess.generated.append(tok_i)
                    sess.n_dec_toks += 1
                    self.total_tokens_emitted += 1
                    sess.out_q.put({
                        "token_id": tok_i,
                        "phase": f"decode_dspark_b{item.k_verify}",
                        "decode_tps": sess.n_dec_toks / max(time.perf_counter() - sess.t_dec0, 1e-6),
                        "avg_accept": sess.spec_accepted_total / max(sess.spec_steps, 1),
                    })
                    if tok_i == sess.eos_id or len(sess.generated) >= sess.max_new_tokens:
                        hit_end = True
                        break
                if hit_end:
                    sess.done = True
                    finished.append(sess)
                elif sess.do_spec and sess.main_hidden is not None:
                    sess.drafts, sess.conf = self.model.forward_dspark_draft(
                        sess.next_tok, sess.main_hidden, sess.cur_pos - 1, temperature=0.0, slot_id=slot
                    )
        return pending_h0_rollbacks, finished

    def _apply_h0_rollbacks_and_finalize(self, rollbacks: list[tuple], finished: list[_UserSession]):
        for slot, sp, n_kept, k_ver, snap_h0 in rollbacks:
            self.model._rollback_stage_layers(0, self.model.split_layer, slot, sp, n_kept, k_ver, snap_h0)
        for sess in finished:
            self._finalize_session(sess)

    @torch.inference_mode()
    def _run_loop(self):
        inflight: Optional[tuple[list[_MBItem], torch.Tensor, torch.Tensor, float]] = None
        use_dual_wave = self.model.pp_plan.supports_lockstep_dual_wave

        while True:
            with self._wake:
                while not self._stop and not self._active_by_slot and not self._waiting and not self._exclusive_reqs and inflight is None:
                    self._wake.wait(timeout=0.5)
                if self._stop:
                    break
                excl = self._exclusive_reqs.pop(0) if (self._exclusive_reqs and inflight is None) else None
                can_admit = (len(self._active_by_slot) < self.max_slots) and bool(self._waiting) and (inflight is None)
                new_sess = self._waiting.pop(0) if can_admit else None

            if excl is not None:
                fn, ev, res_box = excl
                try:
                    res_box.append(fn())
                except BaseException as ex:
                    res_box.append(ex)
                finally:
                    ev.set()
                continue

            if new_sess is not None:
                if new_sess.cancel_ev.is_set():
                    new_sess.out_q.put(None)
                else:
                    try:
                        slot = self._alloc_slot_and_restore_prefix(new_sess)
                        self._active_by_slot[slot] = new_sess
                    except BaseException as ex:
                        new_sess.out_q.put({"error": str(ex)})
                        new_sess.out_q.put(None)
                continue

            if inflight is None:
                for sess in list(self._active_by_slot.values()):
                    if sess.cancel_ev.is_set():
                        sess.done = True
                        self._finalize_session(sess)

            prefilling = [s for s in self._active_by_slot.values() if s.prefill_pos < len(s.prompt_ids)]
            decoding = [s for s in self._active_by_slot.values() if s.prefill_pos >= len(s.prompt_ids)]

            if prefilling and inflight is None:
                pf_sess = prefilling[0]
                rem_pf = len(pf_sess.prompt_ids) - pf_sess.prefill_pos
                chunk_sz = self.prefill_chunk_shared if decoding else self.prefill_chunk_solo
                try:
                    self._run_prefill_one_chunk(pf_sess, chunk_sz)
                except BaseException as ex:
                    pf_sess.out_q.put({"error": str(ex)})
                    self._finalize_session(pf_sess)
                more_short_pf = any(
                    0 < (len(s.prompt_ids) - s.prefill_pos) <= 1024 for s in self._active_by_slot.values()
                )
                if rem_pf <= 1024 and more_short_pf:
                    continue
                decoding = [s for s in self._active_by_slot.values() if s.prefill_pos >= len(s.prompt_ids)]
                if not decoding:
                    continue

            if not decoding and inflight is None:
                continue

            # Path A: Single-Card (PP=1) OR Single-User Solo Fast Path (U == 1)
            if (not use_dual_wave) or (len(decoding) == 1 and inflight is None):
                decoding_sorted = sorted(decoding, key=lambda s: s.slot_id)
                is_solo = (len(decoding_sorted) == 1)
                max_b = 5 if is_solo else 3
                t0 = time.perf_counter()
                items = self._prepare_mb(decoding_sorted, max_verify_b=max_b)
                try:
                    if not use_dual_wave:
                        logits_l, mh_l = self.model.forward_full_batch(
                            [it.token_ids for it in items], [it.sess.slot_id for it in items], [it.start_pos for it in items]
                        )
                    else:
                        h0, pm0 = self.model.forward_stage0_batch(
                            [it.token_ids for it in items], [it.sess.slot_id for it in items], [it.start_pos for it in items]
                        )
                        logits_l, mh_l = self.model.forward_stage1_batch(
                            h0, pm0, [it.sess.slot_id for it in items], [it.start_pos for it in items], [len(it.token_ids) for it in items]
                        )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    rbs, fins = self._finish_stage1(items, logits_l, mh_l, dt_ms, update_ema=is_solo)
                    self._apply_h0_rollbacks_and_finalize(rbs, fins)
                    if is_solo:
                        self.solo_decode_steps += 1
                    else:
                        self.batched_decode_steps += 1
                except BaseException as ex:
                    for it in items:
                        it.sess.out_q.put({"error": str(ex)})
                        if it.sess.slot_id in self._active_by_slot:
                            self._finalize_session(it.sess)
                continue

            # Path B: Multi-Card Lockstep Dual-Wave PP (PP=2 / PP=4 / PP=8, U >= 2)
            has_bg_pf = bool(prefilling)
            pp_budget = 6 if (has_bg_pf or self._waiting or self._exclusive_reqs) else 64
            for step_i in range(pp_budget):
                decoding = sorted(
                    [s for s in self._active_by_slot.values() if s.prefill_pos >= len(s.prompt_ids) and not s.done],
                    key=lambda s: s.slot_id,
                )
                if inflight is None:
                    if len(decoding) < 2:
                        break
                    half = (len(decoding) + 1) // 2
                    g_a = decoding[:half]
                    max_b_a = 5 if len(g_a) == 1 else 3
                    items_a = self._prepare_mb(g_a, max_verify_b=max_b_a)
                    t_a0 = time.perf_counter()
                    h_a, pm_a = self.model.forward_stage0_batch(
                        [it.token_ids for it in items_a], [it.sess.slot_id for it in items_a], [it.start_pos for it in items_a]
                    )
                    inflight = (items_a, h_a, pm_a, t_a0)
                    continue

                inf_items, inf_h, inf_pm, inf_t0 = inflight
                inf_slots = {it.sess.slot_id for it in inf_items}
                need_drain = (
                    self._stop
                    or bool(self._exclusive_reqs)
                    or (len(self._active_by_slot) < self.max_slots and bool(self._waiting))
                    or (has_bg_pf and step_i >= pp_budget - 1)
                )
                g_next = [] if need_drain else [s for s in decoding if s.slot_id not in inf_slots]

                if not g_next:
                    logits_l, mh_l = self.model.forward_stage1_batch(
                        inf_h, inf_pm, [it.sess.slot_id for it in inf_items],
                        [it.start_pos for it in inf_items], [len(it.token_ids) for it in inf_items],
                    )
                    dt_ms = (time.perf_counter() - inf_t0) * 1000.0
                    rbs, fins = self._finish_stage1(inf_items, logits_l, mh_l, dt_ms, update_ema=False)
                    self._apply_h0_rollbacks_and_finalize(rbs, fins)
                    self.batched_decode_steps += 1
                    inflight = None
                    break

                max_b_n = 5 if len(g_next) == 1 else 3
                next_items = self._prepare_mb(g_next, max_verify_b=max_b_n)
                t_n0 = time.perf_counter()
                try:
                    h_n, pm_n, logits_l, mh_l = self.model.forward_pp_lockstep_half_cycle(
                        [it.token_ids for it in next_items], [it.sess.slot_id for it in next_items],
                        [it.start_pos for it in next_items],
                        inf_h, inf_pm, [it.sess.slot_id for it in inf_items],
                        [it.start_pos for it in inf_items], [len(it.token_ids) for it in inf_items],
                    )
                    dt_ms = (time.perf_counter() - inf_t0) * 1000.0
                    rbs, fins = self._finish_stage1(inf_items, logits_l, mh_l, dt_ms, update_ema=False)
                    self._apply_h0_rollbacks_and_finalize(rbs, fins)
                    inflight = (next_items, h_n, pm_n, t_n0)
                    self.pp_overlapped_cycles += 1
                    self.batched_decode_steps += 1
                except BaseException as ex:
                    print(f"[SCHED-PP] Error in lockstep half-cycle: {ex}", flush=True)
                    for it in inf_items + next_items:
                        it.sess.out_q.put({"error": str(ex)})
                        if it.sess.slot_id in self._active_by_slot:
                            self._finalize_session(it.sess)
                    inflight = None
                    break

            with self.model.cpu_eng.cpu_moe_lock:
                self.model.cpu_eng.finish_decode_cold_prefetch()
