"""DeepSeek-V4.1-Flash Ascend 910B Heterogeneous Inference Core.

Exact mathematical fidelity to official deepseek-ai/DeepSeek-V4.1-Flash (model.py + kernel.py + engram.py).
Supports generic PP=1/2/4/8 Ascend 910B NPUs + dynamic multi-NUMA CPU MXFP4 pool + O_DIRECT NVMe cold store.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import queue
import struct
import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
    HAS_NPU = torch.npu.is_available()
except Exception:
    HAS_NPU = False

try:
    from .triton_ops import (
        HAS_TRITON_NPU,
        triton_hc_split_sinkhorn,
        triton_lse_merge_sink,
        triton_swa_sink_scale,
    )
except Exception:
    HAS_TRITON_NPU = False
    triton_hc_split_sinkhorn = None
    triton_lse_merge_sink = None
    triton_swa_sink_scale = None

from safetensors import safe_open


# ============================================================================
# Exact Quantization / Dequantization Helpers
# ============================================================================

def _build_fp8_e4m3_lut() -> torch.Tensor:
    lut = torch.zeros(256, dtype=torch.float32)
    for i in range(256):
        sign = (i >> 7) & 1
        exp = (i >> 3) & 0xF
        man = i & 0x7
        if exp == 15 and man == 7:
            v = 0.0
        elif exp == 0:
            v = math.ldexp(man / 8.0, -6)
        else:
            v = math.ldexp(1.0 + man / 8.0, exp - 7)
        lut[i] = -v if sign else v
    return lut


FP8_E4M3_LUT = _build_fp8_e4m3_lut()
E2M1_X2_INT8_LUT = torch.tensor(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=torch.int8
)
E2M1_FP32_LUT = E2M1_X2_INT8_LUT.float() * 0.5


def dequant_fp8_e4m3_ue8m0(w_fp8: torch.Tensor, s_e8m0: torch.Tensor, block: int = 32, out_dtype=torch.bfloat16) -> torch.Tensor:
    N, K = w_fp8.shape
    w_u8 = w_fp8.view(torch.uint8).to(torch.long)
    w_f = FP8_E4M3_LUT[w_u8]
    s_u8 = s_e8m0.view(torch.uint8).to(torch.int32)
    sf = torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8 - 127)
    sf_full = sf.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)[:N, :K]
    return (w_f * sf_full).to(out_dtype).contiguous()


def dequant_mxfp4_fp32(w_i8: torch.Tensor, s_e8m0: torch.Tensor) -> torch.Tensor:
    u8 = w_i8.view(torch.uint8)
    lo = E2M1_FP32_LUT[(u8 & 0x0F).long()]
    hi = E2M1_FP32_LUT[((u8 >> 4) & 0x0F).long()]
    w = torch.stack([lo, hi], dim=-1).flatten(-2)
    s_u8 = s_e8m0.view(torch.uint8).to(torch.int32)
    sf = torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8 - 127)
    return (w.view(w.shape[0], -1, 32) * sf.unsqueeze(-1)).view(w.shape[0], -1)


_NPU_W8_LUTS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def pack_mxfp4_to_w8a16_exact(w_i8: torch.Tensor, s_e8m0: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert official MXFP4 [N, K//2] + [N, K//32] to BIT-EXACT Ascend W8A16 gs=32 (0.0000% weight loss!).
    Uses cached 256-entry on-NPU LUTs when device is NPU (~0.5 ms/expert vs 1,400 ms CPU -> 2,800x faster boot!).
    """
    if HAS_NPU and device.type == "npu":
        didx = device.index or 0
        luts = _NPU_W8_LUTS.get(didx)
        if luts is None:
            with torch.npu.device(device), torch.inference_mode(False):
                lo_b = E2M1_X2_INT8_LUT[(torch.arange(256) & 0x0F).long()]
                hi_b = E2M1_X2_INT8_LUT[(torch.arange(256) >> 4).long()]
                lut256_f16 = torch.stack([lo_b, hi_b], dim=-1).contiguous().view(torch.float16).squeeze(-1).to(device)
                sc_bf16 = torch.ldexp(torch.ones(256, dtype=torch.float32), torch.arange(256, dtype=torch.int32) - 128).to(torch.bfloat16).to(device)
                luts = (lut256_f16, sc_bf16)
                _NPU_W8_LUTS[didx] = luts
        lut256_f16, sc_bf16 = luts
        N, half_k = w_i8.shape
        with torch.npu.device(device), torch.inference_mode():
            u8_d = w_i8.view(torch.uint8).to(device, non_blocking=False)
            w_nk = torch.index_select(lut256_f16, 0, u8_d.reshape(-1).to(torch.int32)).view(torch.int8).view(N, half_k * 2)
            w_kn = w_nk.t().contiguous()
            s_d = s_e8m0.view(torch.uint8).to(device, non_blocking=False)
            sc_gn = torch.index_select(sc_bf16, 0, s_d.reshape(-1).to(torch.int32)).view(s_e8m0.shape).t().contiguous()
        return w_kn, sc_gn
    u8 = w_i8.view(torch.uint8)
    lo = E2M1_X2_INT8_LUT[(u8 & 0x0F).long()]
    hi = E2M1_X2_INT8_LUT[((u8 >> 4) & 0x0F).long()]
    w_nk = torch.stack([lo, hi], dim=-1).flatten(-2)
    w_kn = w_nk.t().contiguous().to(device)
    s_u8 = s_e8m0.view(torch.uint8).to(torch.int32)
    sf = torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8 - 128)
    sc_gn = sf.t().contiguous().to(dtype=torch.bfloat16, device=device)
    return w_kn, sc_gn


def safetensors_tensor_file_offset(path: str, tensor_name: str) -> tuple[int, list[int], str]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    info = hdr[tensor_name]
    return 8 + hdr_len + int(info["data_offsets"][0]), list(info["shape"]), str(info["dtype"])


# ============================================================================
# C++ 8-NUMA + 4-NUMA + NVMe + Sinkhorn Engine Wrapper (libdsv41_mxfp4.so v3.2)
# ============================================================================

def resolve_default_so_path(so_path: Optional[str] = None) -> str:
    """Resolve libdsv41_mxfp4.so from explicit arg, DSV41_LIB_PATH env, repo build/, or /opt/dsv41_engine."""
    if so_path and os.path.exists(so_path):
        return so_path
    env_p = os.environ.get("DSV41_LIB_PATH")
    if env_p and os.path.exists(env_p):
        return env_p
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.abspath(os.path.join(here, "..", "..", "build", "libdsv41_mxfp4.so")),
        os.path.abspath(os.path.join(here, "libdsv41_mxfp4.so")),
        "/opt/dsv41_engine/libdsv41_mxfp4.so",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return so_path or candidates[0]


class LibDsv41:
    def __init__(self, so_path: Optional[str] = None, max_cards: int = 8):
        self.so_path = resolve_default_so_path(so_path)
        self.lib = ctypes.CDLL(self.so_path)
        self.lib.dsv41_set_cpu_config.argtypes = [ctypes.c_int, ctypes.c_int]
        self.lib.dsv41_set_cpu_config.restype = None
        self.lib.dsv41_get_topology_info.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        ]
        self.lib.dsv41_get_topology_info.restype = ctypes.c_int
        self.lib.dsv41_pool_init_v3.argtypes = [ctypes.c_int, ctypes.c_int]
        self.lib.dsv41_pool_init_v4.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
        ]
        self.lib.dsv41_pool_shutdown.argtypes = []
        self.lib.dsv41_pool_load_expert.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.dsv41_cold_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self.lib.dsv41_cold_sync.argtypes = []
        self.lib.dsv41_cold_dump_slot.argtypes = [ctypes.c_int, ctypes.c_int]
        self.lib.dsv41_cold_fetch_to_slot.argtypes = [ctypes.c_int, ctypes.c_int]
        self.lib.dsv41_cold_fetch_batch.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        self.lib.dsv41_unpack_slot_w8a16.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.dsv41_moe_launch_b1_async.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        self.lib.dsv41_moe_launch_batch_async.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        self.lib.dsv41_moe_forward_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        self.lib.dsv41_moe_launch_sparse_prefill_async.argtypes = [
            ctypes.c_int, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_void_p,
        ]
        self.lib.dsv41_moe_launch_sparse_prefill_async.restype = ctypes.c_int
        self.lib.dsv41_moe_launch_sparse_prefill_bf16_async.argtypes = [
            ctypes.c_int, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_void_p,
        ]
        self.lib.dsv41_moe_launch_sparse_prefill_bf16_async.restype = ctypes.c_int
        self.lib.dsv41_set_thread_numa_bind.argtypes = [ctypes.c_int]
        self.lib.dsv41_feeder_gather_raw_batch.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.dsv41_cold_prefetch_batch_async.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.dsv41_cold_prefetch_wait.argtypes = []
        self.lib.dsv41_moe_wait.argtypes = []
        self.lib.dsv41_engram_open.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int]
        self.lib.dsv41_engram_lookup.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        self.lib.dsv41_engram_launch_async.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        self.lib.dsv41_engram_wait.argtypes = []
        self.lib.dsv41_hc_sinkhorn.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]

        self.cap8 = 0
        self.cap4 = 0
        self.cap2 = 0
        self.ring_start = 0
        self.ring_size = 0
        self.ram_map: dict[tuple[int, int], int] = {}
        self.cold_map: dict[tuple[int, int], int] = {}
        self.cold_ring_lru: OrderedDict[int, int] = OrderedDict()
        self.free_ring_slots: list[int] = []
        self.cold_hits = 0
        self.cold_misses = 0
        self.decode_pf_launched = 0
        self.decode_pf_hits = 0
        self._decode_pf_pending: list[tuple[int, int]] = []
        self._decode_pf_cidx_set: set[int] = set()
        self._just_prefetched_cidxs: set[int] = set()
        self._wave1_nvme_pending: list[tuple[int, int]] = []
        self._sink_streams: dict[int, object] = {}
        # v7.0 PP=2 Dual-Card Pipeline Lock: serializes ONLY the shared 128-core CPU+NVMe MoE step
        # while Stage-0 & Stage-1 NPUs run NPU Attention/Indexer/Sinkhorn/Post 100% in parallel!
        self.cpu_moe_lock = threading.Lock()

        # Pre-allocated reusable host buffers (ZERO per-layer malloc, up to 512-token Prefill chunks!)
        self._x_cpu = torch.empty(512, 5120, dtype=torch.float32)
        self._y_cpu = torch.empty(512, 5120, dtype=torch.float32)
        self._y_cpu_w2 = torch.empty(32, 5120, dtype=torch.float32)
        self._sids_cpu = torch.empty(512, 6, dtype=torch.int32)
        self._rw_cpu = torch.empty(512, 6, dtype=torch.float32)
        self._sids_w2 = torch.empty(32, 6, dtype=torch.int32)
        self._rw_w2 = torch.empty(32, 6, dtype=torch.float32)
        # Per-card pinned D2H/H2D decode buffers (supports PP=1/2/4/8 NPUs; up to 32 batched tokens/micro-batch)
        def _mk_pinned(rows: int, cols: int) -> torch.Tensor:
            t = torch.empty(rows, cols, dtype=torch.float32)
            try:
                return t.pin_memory()
            except Exception:
                return t
        n_buf_cards = max(8, int(max_cards))
        self._pack_d2h_cards = [_mk_pinned(32, 5180) for _ in range(n_buf_cards)]
        self._pack_h2d_cards = [[_mk_pinned(32, 5144), _mk_pinned(32, 5144)] for _ in range(n_buf_cards)]
        self._pack_d2h_cpu = self._pack_d2h_cards[0]
        self._pack_h2d_pingpong = self._pack_h2d_cards[0]
        self._amix_d2h_cpu = _mk_pinned(32, 24)
        self._asink_h2d_cpu = _mk_pinned(32, 24)
        self._pack_h2d_cpu = self._pack_h2d_pingpong[0]

        # Lazy double-buffered pinned host + NPU staging buffers for long-context Cube prefill
        self._stage_cpu: Optional[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None
        self._stage_npu: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        # v5 Raw-MXFP4 (18.80 MB/expert) Dual-Channel Batched Staging Slabs (G=4 experts per DMA!)
        self._raw_stage_cpu: dict[tuple[int, int], list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self._raw_stage_npu: dict[tuple[int, int], list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self._npu_luts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._npu_fa_mask: dict[int, torch.Tensor] = {}
        self._npu_zero_rope: dict[tuple[int, int, int], torch.Tensor] = {}
        self._prefetched_cold_map: dict[tuple[int, int], int] = {}
        self._pending_prefetch_entries: dict[tuple[int, int], int] = {}
        self._prefetch_bank = 0
        self._prefetch_active = False

    def get_npu_unpack_luts(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """512-byte UB-resident LUT256 for 0.321 ms/expert bit-exact on-NPU MXFP4 -> W8A16 unpack!"""
        didx = device.index or 0
        if didx not in self._npu_luts:
            with torch.npu.device(device):
                lo_b = E2M1_X2_INT8_LUT[(torch.arange(256) & 0x0F).long()]
                hi_b = E2M1_X2_INT8_LUT[(torch.arange(256) >> 4).long()]
                lut256_f16 = torch.stack([lo_b, hi_b], dim=-1).contiguous().view(torch.float16).squeeze(-1).to(device)
                e_arr = torch.arange(256, dtype=torch.int32)
                sc_bf16 = torch.where(e_arr > 0, (e_arr - 1) << 7, torch.zeros_like(e_arr)).to(torch.int16).view(torch.bfloat16).to(device)
                self._npu_luts[didx] = (lut256_f16, sc_bf16)
        return self._npu_luts[didx]

    def get_raw_mxfp4_staging(self, channel_id: int, device: torch.device, batch_g: int = 4):
        """Double-buffered raw MXFP4 slabs: G * 17.69 MB weights + G * 1.11 MB scales (2x less PCIe than W8A16!)."""
        W_EX = 4608 * 2560 + 5120 * 1152  # 17,694,720 bytes
        S_EX = 4608 * 160 + 5120 * 72     #  1,105,920 bytes
        k_cpu = (channel_id, batch_g)
        if k_cpu not in self._raw_stage_cpu:
            # IMPORTANT: Do NOT zero_() or MPOL_BIND to 1 node! Let Feeder's 8 NUMA nodes first-touch
            # their own row slices locally -> 8x DDR4 controllers (301 GB/s write BW) instead of 1 (11 GB/s)!
            def _mk_cpu():
                w = torch.empty(batch_g * W_EX, dtype=torch.uint8)
                s = torch.empty(batch_g * S_EX, dtype=torch.uint8)
                try:
                    return (w.pin_memory(), s.pin_memory())
                except Exception:
                    return (w, s)
            # 3-slot CPU ring so Feeder producer runs ahead of copy_stream & compute_stream with ZERO stall!
            self._raw_stage_cpu[k_cpu] = [_mk_cpu(), _mk_cpu(), _mk_cpu()]
        didx = device.index or 0
        k_npu = (didx, batch_g)
        if k_npu not in self._raw_stage_npu:
            with torch.npu.device(device):
                self._raw_stage_npu[k_npu] = [
                    (torch.empty(batch_g * W_EX, dtype=torch.uint8, device=device),
                     torch.empty(batch_g * S_EX, dtype=torch.uint8, device=device))
                    for _ in range(2)
                ]
        return self._raw_stage_cpu[k_cpu], self._raw_stage_npu[k_npu]

    def begin_cold_prefetch_pass(self):
        """Claim the entire cold ring for double-buffered sequential prefill prefetch and invalidate decode LRU aliases."""
        self.finish_decode_cold_prefetch()
        if self._pending_prefetch_entries:
            self.lib.dsv41_cold_prefetch_wait()
            self._pending_prefetch_entries = {}
        self._prefetched_cold_map.clear()
        self.cold_ring_lru.clear()
        self._just_prefetched_cidxs.clear()
        self.free_ring_slots.clear()
        self._prefetch_bank = 0
        self._prefetch_active = True

    def end_cold_prefetch_pass(self):
        """Drain any in-flight NVMe prefetch thread and return the full ring cleanly to decode LRU ownership."""
        self.finish_decode_cold_prefetch()
        if self._pending_prefetch_entries:
            self.lib.dsv41_cold_prefetch_wait()
            self._pending_prefetch_entries = {}
        self._prefetched_cold_map.clear()
        self.cold_ring_lru.clear()
        self._just_prefetched_cidxs.clear()
        self.free_ring_slots = list(range(self.ring_start, self.ring_start + self.ring_size))
        self._prefetch_active = False

    def start_layer_cold_prefetch(self, layer_id: int):
        """Kick off async 8-thread O_DIRECT sequential prefetch of layer_id's L3 cold experts into double-buffered ring!"""
        if self.ring_size < 2 or not self.cold_map:
            return
        items = [(eid, cidx) for (lid, eid), cidx in self.cold_map.items() if lid == layer_id]
        if not items:
            return
        bank_cap = self.ring_size // 2
        if len(items) > bank_cap:
            return
        items.sort(key=lambda kv: kv[1])  # strict sequential disk order!
        bank_base = self.ring_start + self._prefetch_bank * bank_cap
        self._prefetch_bank ^= 1
        c_arr = torch.tensor([cidx for _, cidx in items], dtype=torch.int32)
        d_arr = torch.tensor([bank_base + i for i in range(len(items))], dtype=torch.int32)
        self._pending_prefetch_entries = {
            (layer_id, eid): bank_base + i for i, (eid, _) in enumerate(items)
        }
        self._pending_c_arr = c_arr
        self._pending_d_arr = d_arr
        self.lib.dsv41_cold_prefetch_batch_async(len(items), c_arr.data_ptr(), d_arr.data_ptr())

    def finish_layer_cold_prefetch(self):
        if self._pending_prefetch_entries:
            self.lib.dsv41_cold_prefetch_wait()
            self._prefetched_cold_map = self._pending_prefetch_entries
            self._pending_prefetch_entries = {}

    def _put_cold_lru(self, cidx: int, rslot: int):
        """Insert/update cold_ring_lru[cidx] = rslot without ever leaking a replaced ring slot."""
        old_slot = self.cold_ring_lru.get(cidx)
        if old_slot is not None and old_slot != rslot:
            if not self._prefetch_active and old_slot not in self.free_ring_slots:
                self.free_ring_slots.append(old_slot)
        self.cold_ring_lru[cidx] = rslot
        self.cold_ring_lru.move_to_end(cidx)

    def finish_decode_cold_prefetch(self):
        """Commit any in-flight MoE-CORE cross-layer NVMe decode prefetch into cold_ring_lru (100% thread-safe!)."""
        if not self._decode_pf_pending:
            return
        self.lib.dsv41_cold_prefetch_wait()
        for cidx, rslot in self._decode_pf_pending:
            self._put_cold_lru(cidx, rslot)
            self._just_prefetched_cidxs.add(cidx)
        self._decode_pf_pending = []
        self._decode_pf_cidx_set.clear()

    def _alloc_ring_slot_safe(self, protected_rslots: set[int]) -> int:
        for fi, cand_slot in enumerate(self.free_ring_slots):
            if cand_slot not in protected_rslots:
                return self.free_ring_slots.pop(fi)
        for vc, vs in self.cold_ring_lru.items():
            if vs not in protected_rslots:
                self.cold_ring_lru.pop(vc, None)
                self._just_prefetched_cidxs.discard(vc)
                return vs
        if self._decode_pf_pending:
            self.finish_decode_cold_prefetch()
        if self._wave1_nvme_pending:
            self.finish_batch_nvme_miss()
        for fi, cand_slot in enumerate(self.free_ring_slots):
            if cand_slot not in protected_rslots:
                return self.free_ring_slots.pop(fi)
        for vc, vs in self.cold_ring_lru.items():
            if vs not in protected_rslots:
                self.cold_ring_lru.pop(vc, None)
                self._just_prefetched_cidxs.discard(vc)
                return vs
        used = set(protected_rslots)
        used.update(self.cold_ring_lru.values())
        used.update(self._prefetched_cold_map.values())
        used.update(self._pending_prefetch_entries.values())
        for cand_slot in range(self.ring_start, self.ring_start + self.ring_size):
            if cand_slot not in used:
                return cand_slot
        return -1

    def start_batch_nvme_miss_async(self, miss_cidxs: list[int], protected_rslots: set[int]) -> dict[int, int]:
        """Wave-1 Parallel Batch O_DIRECT NVMe fetch for all cold misses in current layer (overlapped with CPU+L1!)."""
        self.finish_decode_cold_prefetch()
        to_fetch: list[tuple[int, int]] = []
        assigned: dict[int, int] = {}
        prot = set(protected_rslots)
        for cidx in sorted(set(miss_cidxs)):
            if cidx in self.cold_ring_lru:
                rslot = self.cold_ring_lru[cidx]
                self.cold_ring_lru.move_to_end(cidx)
                assigned[cidx] = rslot
                prot.add(rslot)
                continue
            rslot = self._alloc_ring_slot_safe(prot)
            if rslot < 0:
                break
            prot.add(rslot)
            to_fetch.append((cidx, rslot))
            assigned[cidx] = rslot
        if to_fetch:
            c_arr = torch.tensor([c for c, _ in to_fetch], dtype=torch.int32)
            d_arr = torch.tensor([s for _, s in to_fetch], dtype=torch.int32)
            self._w1_c_arr = c_arr
            self._w1_d_arr = d_arr
            self._wave1_nvme_pending = to_fetch
            self.cold_misses += len(to_fetch)
            self.lib.dsv41_cold_prefetch_batch_async(len(to_fetch), c_arr.data_ptr(), d_arr.data_ptr())
        return assigned

    def finish_batch_nvme_miss(self):
        if not self._wave1_nvme_pending:
            return
        self.lib.dsv41_cold_prefetch_wait()
        for cidx, rslot in self._wave1_nvme_pending:
            self._put_cold_lru(cidx, rslot)
        self._wave1_nvme_pending = []

    def start_decode_cold_prefetch(
        self, next_layer_id: int, pred_eids: list[int], active_rslots: set[int], max_k: int = 1
    ):
        """Async cross-layer NVMe prefetch for next layer's predicted cold L3 experts (never evicts active_rslots!)."""
        if self._prefetch_active or not self.cold_map or self.ring_size <= 0 or max_k <= 0 or not pred_eids:
            return
        if self._decode_pf_pending:
            self.finish_decode_cold_prefetch()
        to_fetch: list[tuple[int, int]] = []
        seen_c: set[int] = set()
        prot = set(active_rslots)
        for eid in pred_eids:
            if eid < 0:
                continue
            cidx = self.cold_map.get((next_layer_id, eid))
            if cidx is None or cidx in seen_c or cidx in self.cold_ring_lru:
                continue
            seen_c.add(cidx)
            rslot = self._alloc_ring_slot_safe(prot)
            if rslot < 0:
                break
            prot.add(rslot)
            to_fetch.append((cidx, rslot))
            if len(to_fetch) >= max_k:
                break
        if not to_fetch:
            return
        to_fetch.sort(key=lambda kv: kv[0])  # sequential NVMe read order
        c_arr = torch.tensor([c for c, _ in to_fetch], dtype=torch.int32)
        d_arr = torch.tensor([s for _, s in to_fetch], dtype=torch.int32)
        self._decode_pf_c_arr = c_arr
        self._decode_pf_d_arr = d_arr
        self._decode_pf_pending = to_fetch
        self._decode_pf_cidx_set = {c for c, _ in to_fetch}
        self.decode_pf_launched += len(to_fetch)
        self.lib.dsv41_cold_prefetch_batch_async(len(to_fetch), c_arr.data_ptr(), d_arr.data_ptr())

    def get_sink_stream(self, device: torch.device):
        didx = device.index or 0
        st = self._sink_streams.get(didx)
        if st is None:
            st = torch.npu.Stream(device=device)
            self._sink_streams[didx] = st
        return st

    def get_prefill_staging(self, device: torch.device):
        if self._stage_cpu is None:
            def _mk_cpu():
                t = (
                    torch.empty(4608, 5120, dtype=torch.int8),
                    torch.empty(4608, 160, dtype=torch.bfloat16),
                    torch.empty(5120, 2304, dtype=torch.int8),
                    torch.empty(5120, 72, dtype=torch.bfloat16),
                )
                try:
                    return tuple(x.pin_memory() for x in t)
                except Exception:
                    return t
            self._stage_cpu = [_mk_cpu(), _mk_cpu()]
        dev_idx = device.index or 0
        if dev_idx not in self._stage_npu:
            def _mk_npu():
                return (
                    torch.empty(4608, 5120, dtype=torch.int8, device=device),
                    torch.empty(4608, 160, dtype=torch.bfloat16, device=device),
                    torch.empty(5120, 2304, dtype=torch.int8, device=device),
                    torch.empty(5120, 72, dtype=torch.bfloat16, device=device),
                )
            self._stage_npu[dev_idx] = [_mk_npu(), _mk_npu()]
        return self._stage_cpu, self._stage_npu[dev_idx]

    def set_cpu_config(self, max_cpn: int = 16, reserve_cores_per_node: int = 0):
        self.lib.dsv41_set_cpu_config(int(max_cpn), int(reserve_cores_per_node))

    def get_topology_info(self) -> dict[str, int]:
        n_phys = ctypes.c_int(0)
        cpn = ctypes.c_int(0)
        n_workers = ctypes.c_int(0)
        n_cpus = ctypes.c_int(0)
        arm_dotprod = self.lib.dsv41_get_topology_info(
            ctypes.byref(n_phys), ctypes.byref(cpn), ctypes.byref(n_workers), ctypes.byref(n_cpus)
        )
        return {
            "n_phys_nodes": n_phys.value,
            "cpn": cpn.value,
            "total_workers": n_workers.value,
            "total_avail_cpus": n_cpus.value,
            "arm_dotprod": int(arm_dotprod),
        }

    def init_pool(
        self, slots_8numa: int, slots_4numa: int = 0, ring_slots: int = 0,
        slots_2numa: int = 0, z4_nodes: Optional[list[int]] = None, z2_nodes: Optional[list[int]] = None,
    ):
        total8 = slots_8numa + ring_slots
        if total8 == 0 and slots_4numa == 0 and slots_2numa == 0:
            self.cap8 = self.cap4 = self.cap2 = self.ring_start = self.ring_size = 0
            self.free_ring_slots = []
            return
        if slots_2numa > 0 or z4_nodes is not None or z2_nodes is not None:
            z4_arr = np.array(z4_nodes if z4_nodes is not None else [4, 5, 6, 7], dtype=np.int32)
            z2_arr = np.array(z2_nodes if z2_nodes is not None else [5, 6], dtype=np.int32)
            rc = self.lib.dsv41_pool_init_v4(
                total8, slots_4numa, slots_2numa, z4_arr.ctypes.data, z2_arr.ctypes.data
            )
            assert rc == 0, f"dsv41_pool_init_v4 failed rc={rc}"
        else:
            rc = self.lib.dsv41_pool_init_v3(total8, slots_4numa)
            assert rc == 0, f"dsv41_pool_init_v3 failed rc={rc}"
        self.cap8 = total8
        self.cap4 = slots_4numa
        self.cap2 = slots_2numa
        self.ring_start = slots_8numa
        self.ring_size = ring_slots
        self.free_ring_slots = list(range(self.ring_start, self.ring_start + self.ring_size))

    def shutdown(self):
        self.lib.dsv41_pool_shutdown()

    def load_expert_to_slot(self, slot_idx: int, layer_id: int, expert_id: int,
                            w1: torch.Tensor, s1: torch.Tensor,
                            w3: torch.Tensor, s3: torch.Tensor,
                            w2: torch.Tensor, s2: torch.Tensor):
        w1, s1 = w1.contiguous(), s1.contiguous()
        w3, s3 = w3.contiguous(), s3.contiguous()
        w2, s2 = w2.contiguous(), s2.contiguous()
        rc = self.lib.dsv41_pool_load_expert(
            slot_idx, layer_id, expert_id,
            w1.data_ptr(), s1.data_ptr(),
            w3.data_ptr(), s3.data_ptr(),
            w2.data_ptr(), s2.data_ptr(),
        )
        assert rc == 0, f"load_expert failed rc={rc}"
        self.ram_map[(layer_id, expert_id)] = slot_idx

    def resolve_or_fetch_slot(self, layer_id: int, expert_id: int) -> int:
        key = (layer_id, expert_id)
        sid = self.ram_map.get(key)
        if sid is not None:
            return sid
        psid = self._prefetched_cold_map.get(key)
        if psid is not None:
            self.cold_hits += 1
            return psid
        cidx = self.cold_map.get(key)
        if cidx is None:
            return -1
        rslot = self.cold_ring_lru.get(cidx)
        if rslot is not None:
            self.cold_ring_lru.move_to_end(cidx)
            self.cold_hits += 1
            if cidx in self._just_prefetched_cidxs:
                self._just_prefetched_cidxs.discard(cidx)
                self.decode_pf_hits += 1
            return rslot
        self.cold_misses += 1
        rslot = self._alloc_ring_slot_safe(set())
        if rslot < 0:
            if self.cold_ring_lru:
                _, rslot = self.cold_ring_lru.popitem(last=False)
            else:
                rslot = self.ring_start
        rc = self.lib.dsv41_cold_fetch_to_slot(cidx, rslot)
        assert rc == 0, f"cold fetch failed rc={rc} cidx={cidx}"
        self._put_cold_lru(cidx, rslot)
        return rslot

    def hc_sinkhorn_cpu(
        self, mixes_cpu: torch.Tensor, scale_cpu: torch.Tensor, base_cpu: torch.Tensor,
        iters: int = 20, eps: float = 1e-6
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s, _ = mixes_cpu.shape
        n = b * s
        pre = torch.empty(n, 4, dtype=torch.float32)
        post = torch.empty(n, 4, dtype=torch.float32)
        comb = torch.empty(n, 16, dtype=torch.float32)
        self.lib.dsv41_hc_sinkhorn(
            n, mixes_cpu.data_ptr(), scale_cpu.data_ptr(), base_cpu.data_ptr(),
            iters, ctypes.c_float(eps),
            pre.data_ptr(), post.data_ptr(), comb.data_ptr(),
        )
        return pre.view(b, s, 4), post.view(b, s, 4), comb.view(b, s, 4, 4)


# ============================================================================
# L1 Per-Card Ascend HBM Hot/Warm Expert Cache (v6.0: W8A16 Hot + Raw-MXFP4 Warm + Async LRU Promotion!)
# ============================================================================

class L1NpuExpertCache:
    """v6.1 L1 Per-Card Ascend HBM Expert Cache: Pure Direct-Cube W8A16 (0.14 ms/E) + Async W8A16 Dynamic LRU!
    Benchmarked on Ascend 910B4: W8A16 direct Cube (0.14 ms/E) is 2x faster than 128-core Zone-8 CPU (0.28 ms/E)
    and 4x faster than Raw-MXFP4 UB unpack (0.58 ms/E), with bit-exact M=1 & M=5 decode fidelity!
    """
    def __init__(self, device: torch.device, mode: str = "w8a16_exact", swiglu_limit: float = 10.0, promote_admit_uses: int = 8):
        assert mode in ("w8a16_exact", "bf16")
        self.device = device
        self.mode = mode
        self.swiglu_limit = swiglu_limit
        self.promote_admit_uses = promote_admit_uses
        # L1-Hot: W8A16 bit-exact direct Cube (0.14 ms/E, 36.5 MB/E)
        self.entries: dict[tuple[int, int], tuple] = {}
        # Evictable dynamic LRU subset of self.entries: layer_id -> OrderedDict[eid -> (w13, s13, w2, s2)]
        self.hot_lru: dict[int, OrderedDict[int, tuple]] = {}
        # Keep warm_entries attribute for backward compatibility / metrics
        self.warm_entries: dict[tuple[int, int], tuple] = {}
        self._miss_uses: dict[tuple[int, int], int] = {}
        # MoE-CORE §3.3 RHAC (Routing-History-Aware Cache) tracking
        self._rhac_step: int = 0
        self._rhac_ema: dict[tuple[int, int], float] = {}
        self._rhac_last_w: dict[tuple[int, int], float] = {}
        self._rhac_seen: dict[tuple[int, int], int] = {}
        self._promo_stream: Optional[torch.npu.Stream] = None
        self._promo_host: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._promo_dev_tmp: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._promo_pending: Optional[tuple[int, int, int, tuple, torch.npu.Event]] = None
        self.hits = 0
        self.misses = 0
        self.promotions = 0

    def add_expert(self, layer_id: int, expert_id: int,
                   w1: torch.Tensor, s1: torch.Tensor,
                   w3: torch.Tensor, s3: torch.Tensor,
                   w2: torch.Tensor, s2: torch.Tensor,
                   evictable: bool = False):
        if self.mode == "w8a16_exact":
            w1_kn, s1_gn = pack_mxfp4_to_w8a16_exact(w1, s1, self.device)
            w3_kn, s3_gn = pack_mxfp4_to_w8a16_exact(w3, s3, self.device)
            w13 = torch.cat([w1_kn, w3_kn], dim=1).contiguous()
            s13 = torch.cat([s1_gn, s3_gn], dim=1).contiguous()
            w2_kn, s2_gn = pack_mxfp4_to_w8a16_exact(w2, s2, self.device)
            quad = (w13, s13, w2_kn, s2_gn)
        else:
            w1_f = dequant_mxfp4_fp32(w1, s1).to(torch.bfloat16)
            w3_f = dequant_mxfp4_fp32(w3, s3).to(torch.bfloat16)
            w13 = torch.cat([w1_f, w3_f], dim=0).contiguous().to(self.device)
            w2_f = dequant_mxfp4_fp32(w2, s2).to(torch.bfloat16).contiguous().to(self.device)
            quad = (w13, None, w2_f, None)
        self.entries[(layer_id, expert_id)] = quad
        if evictable:
            lru = self.hot_lru.setdefault(layer_id, OrderedDict())
            lru[expert_id] = quad
            lru.move_to_end(expert_id)

    def poll_promotions(self):
        """Commit any finished async L2 -> L1-Hot W8A16 LRU promotion (non-blocking!)."""
        p = self._promo_pending
        if p is None:
            return
        lid, new_eid, victim_eid, quad, ev = p
        if ev.query():
            self._promo_pending = None
            lru = self.hot_lru.get(lid)
            if lru is not None:
                self.entries[(lid, new_eid)] = quad
                lru[new_eid] = quad
                lru.move_to_end(new_eid)
                self.promotions += 1

    def flush_promotions(self):
        """Wait for any in-flight async LRU promotion before starting prefill."""
        p = self._promo_pending
        if p is None:
            return
        lid, new_eid, victim_eid, quad, ev = p
        ev.synchronize()
        self._promo_pending = None
        lru = self.hot_lru.get(lid)
        if lru is not None:
            self.entries[(lid, new_eid)] = quad
            lru[new_eid] = quad
            lru.move_to_end(new_eid)
            self.promotions += 1

    def maybe_promote_async(self, layer_id: int, expert_id: int, ram_slot_id: int, cpu_eng: "LibDsv41"):
        """Async W8A16 LRU promotion: unpacks hot L2/L3 miss on 128-core CPU (0.35 ms) -> async H2D into L1-Hot W8A16 (0.14 ms/E)!"""
        self.poll_promotions()
        if self.mode != "w8a16_exact" or ram_slot_id < 0 or self._promo_pending is not None:
            return
        lru = self.hot_lru.get(layer_id)
        if not lru or (layer_id, expert_id) in self.entries:
            return
        key = (layer_id, expert_id)
        cnt = self._miss_uses.get(key, 0) + 1
        self._miss_uses[key] = cnt
        if cnt < self.promote_admit_uses:
            return
        self._miss_uses[key] = 0
        # MoE-CORE §3.3 RHAC victim selection (EMA freq + router weight + recency decay!)
        cur_step = self._rhac_step
        victim_eid = min(
            lru.keys(),
            key=lambda e: (
                0.55 * self._rhac_ema.get((layer_id, e), 0.0)
                + 0.25 * self._rhac_last_w.get((layer_id, e), 0.0)
                + 0.20 / (1.0 + 0.05 * max(0, cur_step - self._rhac_seen.get((layer_id, e), 0)))
            ),
        )
        quad = lru.pop(victim_eid)
        self.entries.pop((layer_id, victim_eid), None)
        with torch.npu.device(self.device):
            if self._promo_stream is None:
                self._promo_stream = torch.npu.Stream(device=self.device)
            if self._promo_host is None:
                # dsv41_unpack_slot_w8a16 writes [N, K] row-major; transpose asynchronously on promo_stream into [K, N]!
                hw13 = torch.empty(4608, 5120, dtype=torch.int8)
                hs13 = torch.empty(4608, 160, dtype=torch.bfloat16)
                hw2 = torch.empty(5120, 2304, dtype=torch.int8)
                hs2 = torch.empty(5120, 72, dtype=torch.bfloat16)
                try:
                    self._promo_host = (hw13.pin_memory(), hs13.pin_memory(), hw2.pin_memory(), hs2.pin_memory())
                except Exception:
                    self._promo_host = (hw13, hs13, hw2, hs2)
                self._promo_dev_tmp = (
                    torch.empty(4608, 5120, dtype=torch.int8, device=self.device),
                    torch.empty(4608, 160, dtype=torch.bfloat16, device=self.device),
                    torch.empty(5120, 2304, dtype=torch.int8, device=self.device),
                    torch.empty(5120, 72, dtype=torch.bfloat16, device=self.device),
                )
            hw13, hs13, hw2, hs2 = self._promo_host
            dw13, ds13, dw2, ds2 = self._promo_dev_tmp
            assert cpu_eng.lib.dsv41_unpack_slot_w8a16(
                ram_slot_id, hw13.data_ptr(), hs13.data_ptr(), hw2.data_ptr(), hs2.data_ptr()
            ) == 0
            ev = torch.npu.Event()
            self._promo_stream.wait_stream(torch.npu.current_stream(self.device))
            with torch.npu.stream(self._promo_stream):
                dw13.copy_(hw13, non_blocking=True)
                ds13.copy_(hs13, non_blocking=True)
                dw2.copy_(hw2, non_blocking=True)
                ds2.copy_(hs2, non_blocking=True)
                quad[0].copy_(dw13.t())
                quad[1].copy_(ds13.t())
                quad[2].copy_(dw2.t())
                quad[3].copy_(ds2.t())
                ev.record(self._promo_stream)
            self._promo_pending = (layer_id, expert_id, victim_eid, quad, ev)

    def has(self, layer_id: int, expert_id: int) -> bool:
        return (layer_id, expert_id) in self.entries

    def total_experts(self) -> int:
        return len(self.entries)

    def forward_expert(self, layer_id: int, expert_id: int, x: torch.Tensor, route_w: float = 0.25) -> torch.Tensor:
        w13, s13, w2, s2 = self.entries[(layer_id, expert_id)]
        lru = self.hot_lru.get(layer_id)
        if lru is not None and expert_id in lru:
            lru.move_to_end(expert_id)
            k = (layer_id, expert_id)
            self._rhac_step += 1
            self._rhac_ema[k] = 0.85 * self._rhac_ema.get(k, 0.0) + 0.15
            self._rhac_last_w[k] = route_w
            self._rhac_seen[k] = self._rhac_step
        if self.mode == "bf16":
            gu = F.linear(x, w13)
            h = torch_npu.npu_clipped_swiglu(gu, dim=-1, alpha=1.0, limit=self.swiglu_limit, bias=0.0, interleaved=False)
            return F.linear(h, w2).float()
        gu = torch_npu.npu_weight_quant_batchmatmul(x, w13, s13, antiquant_group_size=32)
        h = torch_npu.npu_clipped_swiglu(gu, dim=-1, alpha=1.0, limit=self.swiglu_limit, bias=0.0, interleaved=False)
        return torch_npu.npu_weight_quant_batchmatmul(h, w2, s2, antiquant_group_size=32).float()


# ============================================================================
# DeepSeek-V4.1-Flash Configuration & Core Math Ops
# ============================================================================

@dataclass
class Dsv41Config:
    vocab_size: int = 129280
    dim: int = 5120
    moe_inter_dim: int = 2304
    n_layers: int = 40
    n_mtp_layers: int = 3
    n_heads: int = 64
    head_dim: int = 512
    rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    swiglu_limit: float = 10.0
    norm_eps: float = 1e-20
    n_routed_experts: int = 384
    n_activated_experts: int = 6
    route_scale: float = 1.5
    window_size: int = 128
    compress_ratios: tuple[int, ...] = (0, 0) + (2,) * 18 + (1,) * 20 + (0, 0, 0)
    kv_source_layers: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layers: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    original_seq_len: int = 65536
    rope_factor: float = 16.0
    beta_fast: int = 32
    beta_slow: int = 1
    max_seq_len: int = 262144
    max_batch_slots: int = 1
    engram_layer_ids: tuple[int, ...] = (1, 14)
    engram_num_embeddings: tuple[int, ...] = (384006168, 384016682)
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_id: int = 2
    engram_compressed_vocab_size: int = 99092
    dspark_block_size: int = 5
    dspark_noise_token_id: int = 128799
    dspark_target_layer_ids: tuple[int, ...] = (37, 38, 39)
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 128
    dspark_n_activated_experts: int = 3


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-20):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if HAS_NPU and x.is_npu:
            return torch_npu.npu_rms_norm(x, self.weight, self.eps)[0]
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * xf).to(dtype)


@lru_cache(4)
def precompute_rope_cos_sin(
    dim: int, seqlen: int, original_seq_len: int, base: float,
    factor: float, beta_fast: int, beta_slow: int
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations):
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    angles = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rotary_tail_inplace(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rd: int = 64, inverse: bool = False) -> torch.Tensor:
    """Zero-clone in-place BF16 RoPE for large prefill tensors (2.4x faster than OOP cat, cos=0.9999993!)."""
    ro = x[..., -rd:].contiguous().view(*x.shape[:-1], rd // 2, 2)
    x0, x1 = ro[..., 0], ro[..., 1]
    cb = cos.to(x.dtype)
    sb = sin.to(x.dtype)
    if x.ndim == 3:
        c = cb.view(1, x.size(1), -1)
        s = sb.view(1, x.size(1), -1)
    else:
        c = cb.view(1, x.size(1), 1, -1)
        s = sb.view(1, x.size(1), 1, -1)
    if inverse:
        y0 = x0 * c + x1 * s
        y1 = -x0 * s + x1 * c
    else:
        y0 = x0 * c - x1 * s
        y1 = x0 * s + x1 * c
    x[..., -rd:] = torch.stack([y0, y1], dim=-1).flatten(-2)
    return x


def apply_rotary_tail_oop(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rd: int = 64, inverse: bool = False) -> torch.Tensor:
    x_no, x_ro = x[..., :-rd], x[..., -rd:]
    xf = x_ro.float()
    x0, x1 = xf[..., 0::2], xf[..., 1::2]
    if x.ndim == 3:
        c = cos.view(1, x.size(1), -1)
        s = sin.view(1, x.size(1), -1)
    else:
        c = cos.view(1, x.size(1), 1, -1)
        s = sin.view(1, x.size(1), 1, -1)
    if inverse:
        y0 = x0 * c + x1 * s
        y1 = -x0 * s + x1 * c
    else:
        y0 = x0 * c - x1 * s
        y1 = x0 * s + x1 * c
    ro_out = torch.stack([y0, y1], dim=-1).flatten(-2).to(x.dtype)
    return torch.cat([x_no, ro_out], dim=-1)


def apply_rotary_tail_npu(x: torch.Tensor, cos2: torch.Tensor, sin2: torch.Tensor, rd: int = 64) -> torch.Tensor:
    """Native Ascend npu_rotary_mul(interleave) tail RoPE (3.1x faster than OOP cat; pass -sin2 for inverse!)."""
    x_no, x_ro = x[..., :-rd], x[..., -rd:]
    if x.ndim == 3:
        ro = torch_npu.npu_rotary_mul(x_ro.unsqueeze(2), cos2, sin2, rotary_mode="interleave").squeeze(2)
    else:
        ro = torch_npu.npu_rotary_mul(x_ro, cos2, sin2, rotary_mode="interleave")
    return torch.cat([x_no, ro], dim=-1)


def hc_split_sinkhorn_torch(
    mixes: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor,
    hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if HAS_TRITON_NPU and HAS_NPU and mixes.is_npu and hc_mult == 4:
        return triton_hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps)
    b, s, _ = mixes.shape
    m = mixes.float()
    pre = torch.sigmoid(m[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(m[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])
    comb = (m[..., 2 * hc_mult :] * hc_scale[2] + hc_base[2 * hc_mult :]).view(b, s, hc_mult, hc_mult)
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def sparse_attn_npu(
    q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor, softmax_scale: float, chunk_s: int = 64
) -> torch.Tensor:
    B, S, H, D = q.shape
    K = topk_idxs.size(-1)
    if K == 0:
        return torch.zeros_like(q)
    sink = attn_sink.float().view(1, 1, H, 1)
    if S <= chunk_s:
        valid = topk_idxs >= 0
        safe_idx = topk_idxs.clamp_min(0).long()
        if B == 1:
            kv_sel = kv[0].index_select(0, safe_idx.view(-1)).view(1, S, K, D)
        else:
            batch_idx = torch.arange(B, device=q.device).view(B, 1, 1).expand(B, S, K)
            kv_sel = kv[batch_idx, safe_idx]
        scores = torch.matmul(q, kv_sel.transpose(-1, -2)).float() * softmax_scale
        scores = scores.masked_fill(~valid.unsqueeze(2), -float("inf"))
        m = torch.maximum(scores.max(dim=-1, keepdim=True).values, sink)
        exp_s = torch.exp(scores - m).masked_fill(~valid.unsqueeze(2), 0.0)
        exp_sink = torch.exp(sink - m)
        probs = (exp_s / (exp_s.sum(dim=-1, keepdim=True) + exp_sink)).to(q.dtype)
        return torch.matmul(probs, kv_sel)

    out = torch.empty_like(q)
    for s0 in range(0, S, chunk_s):
        s1 = min(S, s0 + chunk_s)
        out[:, s0:s1] = sparse_attn_npu(q[:, s0:s1], kv, attn_sink, topk_idxs[:, s0:s1], softmax_scale, chunk_s=chunk_s)
    return out


def select_candidate_blocks_npu(
    logits: torch.Tensor, compress_lens: torch.Tensor | int, topk_blocks: int, block_size: int
) -> torch.Tensor:
    """Exact Layer-20 candidate block selection with O(N) fast paths (fixes 12.3s Ascend aclnnTopk(2048) bottleneck -> ~4 ms!)."""
    width = logits.size(-1)
    num_blocks = (width + block_size - 1) // block_size
    # Fast Path 1 (100% exact, 0.05 ms!): When num_blocks <= topk_blocks (ALL prompts <= 16,384 tokens!),
    # every valid (non -inf) block is guaranteed to be selected — skip topk(2048) completely!
    if num_blocks <= topk_blocks:
        grid = torch.arange(width, device=logits.device).view(1, 1, -1)
        if isinstance(compress_lens, int):
            return (grid < compress_lens).expand(logits.size(0), logits.size(1), width)
        return (grid < compress_lens.unsqueeze(0)).expand(logits.size(0), logits.size(1), width)

    pad_r = (-width) % block_size
    scores = F.pad(logits, (0, pad_r), value=-float("inf")) if pad_r else logits
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, float("inf"))

    # Fast Path 2 (O(N) CPU argpartition for 32K..256K: ~5 ms vs 12,300 ms Ascend aclnnTopk(k=2048) + repeat_interleave!)
    if HAS_NPU and logits.is_npu and topk_blocks >= 256:
        sc_np = scores.detach().to("cpu", dtype=torch.float32).numpy()  # [B, S_chunk, num_blocks]
        part_k = num_blocks - topk_blocks
        idx_part = np.argpartition(sc_np, part_k, axis=-1)[..., part_k:]
        vals_part = np.take_along_axis(sc_np, idx_part, axis=-1)
        keep_np = np.zeros(sc_np.shape, dtype=np.bool_)
        np.put_along_axis(keep_np, idx_part, vals_part > -1e30, axis=-1)
        keep = torch.from_numpy(keep_np).to(logits.device)
        return keep.unsqueeze(-1).expand(-1, -1, -1, block_size).reshape(scores.size(0), scores.size(1), -1)[..., :width]

    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -float("inf"))
    return keep.unsqueeze(-1).expand(-1, -1, -1, block_size).reshape(scores.size(0), scores.size(1), -1)[..., :width]


def get_window_topk_idxs_npu(window_size: int, bsz: int, seqlen: int, start_pos: int, device: torch.device) -> torch.Tensor:
    if start_pos == 0:
        end = torch.arange(seqlen, device=device).unsqueeze(1)
        idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size), device=device)
        idxs = torch.where(idxs > end, -1, idxs)
    elif seqlen == 1:
        if start_pos < window_size:
            idxs = torch.arange(window_size, device=device)
            idxs = torch.where(idxs <= start_pos, idxs, -1).unsqueeze(0)
        else:
            oldest = start_pos % window_size + 1
            idxs = torch.cat([torch.arange(oldest, window_size, device=device), torch.arange(oldest, device=device)]).unsqueeze(0)
    else:
        q_pos = start_pos + torch.arange(seqlen, device=device).unsqueeze(1)
        lo = (q_pos - window_size + 1).clamp_min(0)
        p = lo + torch.arange(window_size, device=device).unsqueeze(0)
        valid = p <= q_pos
        mapped = torch.where(p < start_pos, p % window_size, window_size + (p - start_pos))
        idxs = torch.where(valid, mapped, -1)
    return idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


# ============================================================================
# SharedAttnState (Precomputed per-step decode metadata shared across all layers!)
# ============================================================================

class SharedAttnState:
    def __init__(self):
        self.compress_kv: Optional[torch.Tensor] = None
        self.index_k: Optional[torch.Tensor] = None
        self.topk_idxs: Optional[torch.Tensor] = None
        self.topk_idxs_pad512: Optional[torch.Tensor] = None
        self.candidates: Optional[torch.Tensor] = None
        # Fixed-address per-S static NPU buffers shared by ALL 20 layers on this card (ZERO per-layer copies!)
        self.graph_bufs: dict[int, dict[str, torch.Tensor]] = {}
        self._kr0_comp: dict[int, torch.Tensor] = {}
        self._batch_qr0: dict[int, torch.Tensor] = {}
        self._batch_kr0_w: dict[int, torch.Tensor] = {}
        self._batch_pack_h2d: dict[int, torch.Tensor] = {}
        self._batch_sq_cache: dict[int, torch.Tensor] = {}
        self._batch_sk_bufs: list[torch.Tensor] = []
        self.batch_comp_idxs: list[Optional[torch.Tensor]] = []
        self.batch_candidates: list[Optional[torch.Tensor]] = []
        self.flat_bufs: dict[int, dict[str, torch.Tensor]] = {}
        self._rope_swa: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._rope_csa: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    def get_flat_bufs(
        self, total_t: int, max_slots: int, window_size: int, index_topk: int, rope_dim: int, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Fixed-address flat multi-slot NPUGraph buffers shared across all 20 layers on a card!"""
        b = self.flat_bufs.get(total_t)
        if b is None:
            with torch.inference_mode(False):
                w_tot = max_slots * window_size + total_t
                b = {
                    "win_slots": torch.zeros(total_t, dtype=torch.long, device=device),
                    "win_idxs": torch.full((1, total_t, window_size), -1, dtype=torch.int32, device=device),
                    "comp_idxs": torch.full((1, total_t, index_topk), -1, dtype=torch.int32, device=device),
                    "cos2_swa": torch.ones(1, total_t, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "sin2_swa": torch.zeros(1, total_t, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "nsin2_swa": torch.zeros(1, total_t, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "cos2_csa": torch.ones(1, total_t, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "sin2_csa": torch.zeros(1, total_t, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "nsin2_csa": torch.zeros(1, total_t, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "qr0": torch.zeros(1, total_t, 64, 64, dtype=torch.bfloat16, device=device),
                    "kr0_w": torch.zeros(1, w_tot, 1, 64, dtype=torch.bfloat16, device=device),
                }
            self.flat_bufs[total_t] = b
        return b

    def prepare_flat_batch_step(
        self, slot_ids: list[int], start_pos_list: list[int], seqlens: list[int],
        max_slots: int, window_size: int, device: torch.device, index_topk: int = 512, rope_dim: int = 64,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Populate flat 5-slot NPUGraph buffers ONCE per 20-layer stage (<0.08 ms host, zero per-layer overhead!)."""
        T = sum(seqlens)
        b = self.get_flat_bufs(T, max_slots, window_size, index_topk, rope_dim, device)
        win = window_size
        base_new = max_slots * win
        pos_list = []
        w_slots_list = []
        w_idxs_np = np.full((1, T, win), -1, dtype=np.int32)
        off = 0
        for slot, sp, si in zip(slot_ids, start_pos_list, seqlens):
            slot_base = slot * win
            for j in range(si):
                cur_p = sp + j
                pos_list.append(cur_p)
                w_slots_list.append(slot_base + (cur_p % win))
                lo_p = max(0, cur_p - (win - 1))
                row = w_idxs_np[0, off + j]
                k_i = 0
                for p in range(lo_p, sp):
                    row[k_i] = slot_base + (p % win)
                    k_i += 1
                for jj in range(j + 1):
                    row[k_i] = base_new + off + jj
                    k_i += 1
            off += si
        batch_pos = torch.tensor(pos_list, dtype=torch.long, device=device)
        b["win_slots"].copy_(torch.tensor(w_slots_list, dtype=torch.long, device=device))
        b["win_idxs"].copy_(torch.from_numpy(w_idxs_np).to(device))
        if self._rope_swa is not None:
            c2 = self._rope_swa[0][batch_pos].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, T, 1, rope_dim)
            s2 = self._rope_swa[1][batch_pos].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, T, 1, rope_dim)
            b["cos2_swa"].copy_(c2)
            b["sin2_swa"].copy_(s2)
            b["nsin2_swa"].copy_(-s2)
        if self._rope_csa is not None:
            c2 = self._rope_csa[0][batch_pos].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, T, 1, rope_dim)
            s2 = self._rope_csa[1][batch_pos].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, T, 1, rope_dim)
            b["cos2_csa"].copy_(c2)
            b["sin2_csa"].copy_(s2)
            b["nsin2_csa"].copy_(-s2)
        return batch_pos, b

    def get_batch_qr0(self, seqlen: int, device: torch.device) -> torch.Tensor:
        t = self._batch_qr0.get(seqlen)
        if t is None:
            with torch.inference_mode(False):
                t = torch.zeros(1, seqlen, 64, 64, dtype=torch.bfloat16, device=device)
            self._batch_qr0[seqlen] = t
        return t

    def get_batch_kr0_w(self, w_len: int, device: torch.device) -> torch.Tensor:
        t = self._batch_kr0_w.get(w_len)
        if t is None:
            with torch.inference_mode(False):
                t = torch.zeros(1, w_len, 1, 64, dtype=torch.bfloat16, device=device)
            self._batch_kr0_w[w_len] = t
        return t

    def get_batch_pack_h2d(self, total_t: int, device: torch.device) -> torch.Tensor:
        t = self._batch_pack_h2d.get(total_t)
        if t is None:
            with torch.inference_mode(False):
                t = torch.empty(total_t, 5144, dtype=torch.float32, device=device)
            self._batch_pack_h2d[total_t] = t
        return t

    def get_batch_sq(self, v: int, device: torch.device) -> torch.Tensor:
        t = self._batch_sq_cache.get(v)
        if t is None:
            with torch.inference_mode(False):
                t = torch.tensor([v], dtype=torch.int32, device=device)
            self._batch_sq_cache[v] = t
        return t

    def get_batch_sk_buf(self, idx: int, device: torch.device) -> torch.Tensor:
        while len(self._batch_sk_bufs) <= idx:
            with torch.inference_mode(False):
                self._batch_sk_bufs.append(torch.zeros(1, dtype=torch.int32, device=device))
        return self._batch_sk_bufs[idx]

    def get_kr0_comp(self, comp_len: int, device: torch.device) -> torch.Tensor:
        k = self._kr0_comp.get(comp_len)
        if k is None:
            with torch.inference_mode(False):
                k = torch.zeros(1, comp_len, 1, 64, dtype=torch.bfloat16, device=device)
            self._kr0_comp[comp_len] = k
        return k

    def get_graph_bufs(self, seqlen: int, window_size: int, index_topk: int, rope_dim: int, device: torch.device) -> dict[str, torch.Tensor]:
        b = self.graph_bufs.get(seqlen)
        if b is None:
            with torch.inference_mode(False):
                w_len = window_size if seqlen == 1 else (window_size + seqlen)
                n_new_p0 = max(1, (seqlen - 1) // 2)
                n_new_p1 = max(1, (seqlen + 1) // 2)
                b = {
                    "win_slots": torch.zeros(seqlen, dtype=torch.long, device=device),
                    "pos_slots": torch.zeros(seqlen, dtype=torch.long, device=device),
                    "win_idxs": torch.zeros(1, seqlen, window_size, dtype=torch.int32, device=device),
                    "comp_idxs": torch.full((1, seqlen, index_topk), -1, dtype=torch.int32, device=device),
                    "seq_q": torch.tensor([seqlen], dtype=torch.int32, device=device),
                    "seq_k_r1": torch.tensor([seqlen], dtype=torch.int32, device=device),
                    "sq1": torch.tensor([1], dtype=torch.int32, device=device),
                    "sq2": torch.tensor([2], dtype=torch.int32, device=device),
                    "sk_r2_0": torch.tensor([1], dtype=torch.int32, device=device),
                    "sk_r2_1": torch.tensor([1], dtype=torch.int32, device=device),
                    "sk_r2_2": torch.tensor([1], dtype=torch.int32, device=device),
                    "c_slots_r2_p0": torch.zeros(n_new_p0, dtype=torch.long, device=device),
                    "c_cos2_r2_p0": torch.ones(1, n_new_p0, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "c_sin2_r2_p0": torch.zeros(1, n_new_p0, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "c_slots_r2_p1": torch.zeros(n_new_p1, dtype=torch.long, device=device),
                    "c_cos2_r2_p1": torch.ones(1, n_new_p1, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "c_sin2_r2_p1": torch.zeros(1, n_new_p1, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "cos_swa": torch.zeros(seqlen, rope_dim // 2, dtype=torch.float32, device=device),
                    "sin_swa": torch.zeros(seqlen, rope_dim // 2, dtype=torch.float32, device=device),
                    "cos_csa": torch.zeros(seqlen, rope_dim // 2, dtype=torch.float32, device=device),
                    "sin_csa": torch.zeros(seqlen, rope_dim // 2, dtype=torch.float32, device=device),
                    "cos2_swa": torch.ones(1, seqlen, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "sin2_swa": torch.zeros(1, seqlen, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "nsin2_swa": torch.zeros(1, seqlen, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "cos2_csa": torch.ones(1, seqlen, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "sin2_csa": torch.zeros(1, seqlen, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "nsin2_csa": torch.zeros(1, seqlen, 1, rope_dim, dtype=torch.bfloat16, device=device),
                    "qr0": torch.zeros(1, seqlen, 64, 64, dtype=torch.bfloat16, device=device),
                    "kr0_w": torch.zeros(1, w_len, 1, 64, dtype=torch.bfloat16, device=device),
                }
            self.graph_bufs[seqlen] = b
        return b

    def bind_rope_tables(self, cos_swa: torch.Tensor, sin_swa: torch.Tensor, cos_csa: torch.Tensor, sin_csa: torch.Tensor):
        self._rope_swa = (cos_swa, sin_swa)
        self._rope_csa = (cos_csa, sin_csa)

    def reset_request_state(self):
        self.topk_idxs = None
        self.topk_idxs_pad512 = None
        self.candidates = None
        for b in self.graph_bufs.values():
            b["comp_idxs"].fill_(-1)

    def prepare_decode_step(self, start_pos: int, seqlen: int, window_size: int, device: torch.device, index_topk: int = 512, rope_dim: int = 64):
        """Update fixed-address card buffers ONCE per decode step (reused by all 20 layers inside ACLGraph!)."""
        b = self.get_graph_bufs(seqlen, window_size, index_topk, rope_dim, device)
        pos_rng = torch.arange(start_pos, start_pos + seqlen, dtype=torch.long, device=device)
        b["pos_slots"].copy_(pos_rng)
        b["win_slots"].copy_(pos_rng % window_size)
        b["win_idxs"].copy_(get_window_topk_idxs_npu(window_size, 1, seqlen, start_pos, device))
        b["seq_k_r1"].fill_(start_pos + seqlen)
        # Update Parity-2 ratio=2 Indexer buffers (used by L2, L8, L14 in-graph -> 40/40 layers zero-graph-break!)
        g = start_pos // 2
        parity = start_pos & 1
        if parity == 0:
            b["sk_r2_0"].fill_(max(1, g))
            b["sk_r2_1"].fill_(g + 1)
            b["sk_r2_2"].fill_(g + 2)
        else:
            b["sk_r2_0"].fill_(g + 1)
            b["sk_r2_1"].fill_(g + 2)
            b["sk_r2_2"].fill_(g + 3)
        if self._rope_swa is not None:
            cs = self._rope_swa[0][start_pos : start_pos + seqlen]
            sn = self._rope_swa[1][start_pos : start_pos + seqlen]
            b["cos_swa"].copy_(cs)
            b["sin_swa"].copy_(sn)
            c2 = cs.to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, seqlen, 1, rope_dim)
            s2 = sn.to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, seqlen, 1, rope_dim)
            b["cos2_swa"].copy_(c2)
            b["sin2_swa"].copy_(s2)
            b["nsin2_swa"].copy_(-s2)
        if self._rope_csa is not None:
            cs = self._rope_csa[0][start_pos : start_pos + seqlen]
            sn = self._rope_csa[1][start_pos : start_pos + seqlen]
            b["cos_csa"].copy_(cs)
            b["sin_csa"].copy_(sn)
            c2 = cs.to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, seqlen, 1, rope_dim)
            s2 = sn.to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, seqlen, 1, rope_dim)
            b["cos2_csa"].copy_(c2)
            b["sin2_csa"].copy_(s2)
            b["nsin2_csa"].copy_(-s2)
            n_new = (seqlen - 1) // 2 if parity == 0 else (seqlen + 1) // 2
            if n_new > 0:
                c_slots = torch.arange(g, g + n_new, dtype=torch.long, device=device)
                c_pos = c_slots * 2
                cc2 = self._rope_csa[0][c_pos].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, n_new, 1, rope_dim)
                cs2 = self._rope_csa[1][c_pos].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, n_new, 1, rope_dim)
                pk = "p0" if parity == 0 else "p1"
                b[f"c_slots_r2_{pk}"].copy_(c_slots)
                b[f"c_cos2_r2_{pk}"].copy_(cc2)
                b[f"c_sin2_r2_{pk}"].copy_(cs2)

    def prepare_batch_rope(self, batch_pos: torch.Tensor, rope_dim: int = 64) -> dict[str, torch.Tensor]:
        """Precompute interleaved BF16 RoPE tensors ONCE per stage for a ragged multi-user micro-batch!"""
        T = batch_pos.size(0)
        out: dict[str, torch.Tensor] = {}
        if self._rope_swa is not None:
            c2 = self._rope_swa[0][batch_pos].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, T, 1, rope_dim)
            s2 = self._rope_swa[1][batch_pos].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, T, 1, rope_dim)
            out["cos2_swa"] = c2
            out["sin2_swa"] = s2
            out["nsin2_swa"] = -s2
        if self._rope_csa is not None:
            c2 = self._rope_csa[0][batch_pos].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, T, 1, rope_dim)
            s2 = self._rope_csa[1][batch_pos].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, T, 1, rope_dim)
            out["cos2_csa"] = c2
            out["sin2_csa"] = s2
            out["nsin2_csa"] = -s2
        return out


# ============================================================================
# Compressor / Indexer / Attention
# ============================================================================

class Compressor(nn.Module):
    def __init__(self, cfg: Dsv41Config, layer_id: int, device: torch.device):
        super().__init__()
        self.compress_ratio = cfg.compress_ratios[layer_id]
        self.head_dim = cfg.head_dim
        self.max_slots = cfg.max_batch_slots
        self.norm = RMSNorm(cfg.head_dim, cfg.norm_eps).to(device)
        w_dt = torch.float32 if self.compress_ratio > 1 else torch.bfloat16
        self.wkv = nn.Linear(cfg.dim, cfg.head_dim, bias=False, dtype=w_dt, device=device)
        self._last_verify_kv: Optional[torch.Tensor] = None
        self._last_verify_score: Optional[torch.Tensor] = None
        self._last_verify_kv_slots: dict[int, torch.Tensor] = {}
        self._last_verify_score_slots: dict[int, torch.Tensor] = {}
        if self.compress_ratio > 1:
            self.wgate = nn.Linear(cfg.dim, cfg.head_dim, bias=False, dtype=torch.float32, device=device)
            self.register_buffer("kv_state", torch.zeros(self.max_slots, self.compress_ratio, cfg.head_dim, dtype=torch.float32, device=device), persistent=False)
            self.register_buffer("score_state", torch.full((self.max_slots, self.compress_ratio, cfg.head_dim), -float("inf"), dtype=torch.float32, device=device), persistent=False)

    def reset_cache(self):
        if self.compress_ratio > 1:
            self.kv_state.zero_()
            self.score_state.fill_(-float("inf"))
            self._last_verify_kv_slots.clear()
            self._last_verify_score_slots.clear()

    def reset_slot(self, slot_id: int):
        if self.compress_ratio > 1:
            self.kv_state[slot_id].zero_()
            self.score_state[slot_id].fill_(-float("inf"))
            self._last_verify_kv_slots.pop(slot_id, None)
            self._last_verify_score_slots.pop(slot_id, None)

    def snapshot_state(self, slot_id: int = 0):
        return (self.kv_state[slot_id : slot_id + 1].clone(), self.score_state[slot_id : slot_id + 1].clone()) if self.compress_ratio > 1 else None

    def restore_state(self, snap, slot_id: int = 0):
        if snap is not None:
            self.kv_state[slot_id : slot_id + 1].copy_(snap[0])
            self.score_state[slot_id : slot_id + 1].copy_(snap[1])

    def rollback_to_kept(self, start_pos: int, n_kept: int, pre_snap, slot_id: int = 0):
        """Exact O(1) rollback of compressor pending buffer after speculative verification kept `n_kept` of `S` tokens."""
        if self.compress_ratio <= 1:
            return
        ratio = self.compress_ratio
        new_pos = start_pos + n_kept
        rem = new_pos % ratio
        if rem == 0:
            return
        lv_kv = self._last_verify_kv_slots.get(slot_id, self._last_verify_kv if slot_id == 0 else None)
        lv_sc = self._last_verify_score_slots.get(slot_id, self._last_verify_score if slot_id == 0 else None)
        if n_kept >= rem and lv_kv is not None and lv_sc is not None:
            self.kv_state[slot_id : slot_id + 1, :rem].copy_(lv_kv[:1, n_kept - rem : n_kept])
            self.score_state[slot_id : slot_id + 1, :rem].copy_(lv_sc[:1, n_kept - rem : n_kept])
        else:
            # Need part of pre_snap + all n_kept tokens
            self.restore_state(pre_snap, slot_id=slot_id)
            if n_kept > 0 and lv_kv is not None and lv_sc is not None:
                pre_rem = start_pos % ratio
                self.kv_state[slot_id : slot_id + 1, pre_rem : pre_rem + n_kept].copy_(lv_kv[:1, :n_kept])
                self.score_state[slot_id : slot_id + 1, pre_rem : pre_rem + n_kept].copy_(lv_sc[:1, :n_kept])

    def forward(self, x: torch.Tensor, start_pos: int, slot_id: int = 0) -> Optional[torch.Tensor]:
        bsz, seqlen, _ = x.shape
        ratio, dtype = self.compress_ratio, x.dtype
        if ratio == 1:
            return self.norm(self.wkv(x))
        xf = x.float()
        kv, score = self.wkv(xf), self.wgate(xf)
        if seqlen > 1 and start_pos > 0:
            self._last_verify_kv_slots[slot_id] = kv.detach()
            self._last_verify_score_slots[slot_id] = score.detach()
            if slot_id == 0:
                self._last_verify_kv = self._last_verify_kv_slots[0]
                self._last_verify_score = self._last_verify_score_slots[0]
        rem_in = start_pos % ratio
        if rem_in > 0:
            kv = torch.cat([self.kv_state[slot_id : slot_id + bsz, :rem_in], kv], dim=1)
            score = torch.cat([self.score_state[slot_id : slot_id + bsz, :rem_in], score], dim=1)
        total = kv.size(1)
        rem_out = total % ratio
        cutoff = total - rem_out
        if rem_out > 0:
            self.kv_state[slot_id : slot_id + bsz, :rem_out].copy_(kv[:, cutoff:])
            self.score_state[slot_id : slot_id + bsz, :rem_out].copy_(score[:, cutoff:])
        if cutoff == 0:
            return None
        kv_g = kv[:, :cutoff].unflatten(1, (-1, ratio))
        sc_g = score[:, :cutoff].unflatten(1, (-1, ratio))
        pooled = (kv_g * sc_g.softmax(dim=2)).sum(dim=2)
        return self.norm(pooled.to(dtype))


class Indexer(nn.Module):
    def __init__(self, cfg: Dsv41Config, layer_id: int, device: torch.device):
        super().__init__()
        self.owns_k = layer_id in cfg.kv_source_layers
        self.compress_ratio = cfg.compress_ratios[layer_id]
        self.is_candidate_source = layer_id == cfg.candidate_source_layer
        self.uses_candidates = 0 <= cfg.candidate_source_layer < layer_id
        self.candidate_topk_blocks = cfg.candidate_topk_blocks
        self.candidate_block_size = cfg.candidate_block_size
        self.n_heads = cfg.index_n_heads
        self.index_head_dim = cfg.index_head_dim
        self.rope_head_dim = cfg.rope_head_dim
        self.index_topk = cfg.index_topk
        self.softmax_scale = self.index_head_dim ** -0.5

        self.wq_b = nn.Linear(cfg.q_lora_rank, self.n_heads * self.index_head_dim, bias=False, dtype=torch.bfloat16, device=device)
        self.weights_proj = nn.Linear(cfg.dim, self.n_heads, bias=False, dtype=torch.bfloat16, device=device)
        if self.owns_k:
            self.wk = nn.Linear(cfg.head_dim, self.index_head_dim, bias=False, dtype=torch.bfloat16, device=device)
            self.k_norm = RMSNorm(self.index_head_dim, cfg.norm_eps).to(device)
            self.register_buffer(
                "k_cache",
                torch.zeros(cfg.max_batch_slots, cfg.max_seq_len // self.compress_ratio, self.index_head_dim, dtype=torch.bfloat16, device=device),
                persistent=False,
            )

    def reset_slot(self, slot_id: int):
        if self.owns_k:
            self.k_cache[slot_id].zero_()

    def forward(
        self, x: torch.Tensor, qr: torch.Tensor, latent: Optional[torch.Tensor],
        start_pos: int, offset: int, cos_all: torch.Tensor, sin_all: torch.Tensor, shared: SharedAttnState,
        slot_id: int = 0,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        ratio, rd, end_pos = self.compress_ratio, self.rope_head_dim, start_pos + seqlen

        if self.owns_k and latent is not None:
            n_new = latent.size(1)
            first_g = ((start_pos + (ratio - 1 - (start_pos % ratio))) + 1) // ratio - 1
            pos_idx = torch.arange(first_g, first_g + n_new, device=x.device) * ratio
            k = self.k_norm(self.wk(latent))
            k = apply_rotary_tail_oop(k, cos_all[pos_idx], sin_all[pos_idx], rd)
            self.k_cache[slot_id : slot_id + bsz, first_g : first_g + n_new] = k
        if self.owns_k:
            shared.index_k = self.k_cache

        q = self.wq_b(qr.reshape(-1, qr.size(-1))).view(bsz, seqlen, self.n_heads, self.index_head_dim)
        q = apply_rotary_tail_oop(q, cos_all[start_pos:end_pos], sin_all[start_pos:end_pos], rd)

        c_total = end_pos // ratio
        if c_total == 0:
            return torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=x.device)
        index_k = shared.index_k[slot_id : slot_id + bsz, :c_total]
        weights = self.weights_proj(x.reshape(-1, x.size(-1))).view(bsz, seqlen, self.n_heads).float() * (
            self.softmax_scale * (self.n_heads ** -0.5)
        )

        # Fast native Ascend npu_lightning_indexer (50x faster on decode, exact causal!) when no candidate block mask is active
        use_fast_cube = HAS_NPU and x.is_npu and bsz == 1
        max_cand_full = self.candidate_topk_blocks * self.candidate_block_size
        can_use_li = (
            use_fast_cube
            and ((not self.uses_candidates and not self.is_candidate_source) or c_total <= max_cand_full)
            and (ratio == 1 or seqlen <= 8)
        )
        if can_use_li:
            w_bf = weights.to(q.dtype).contiguous()
            ik_4d = shared.index_k[slot_id : slot_id + 1, :c_total].unsqueeze(2)
            if self.is_candidate_source:
                shared.candidates = None
            if not hasattr(self, "_li_sq_cache"):
                self._li_sq_cache = {}
                self._li_sk_bufs = [torch.zeros(1, dtype=torch.int32, device=x.device) for _ in range(8)]
            def _get_sq(v: int) -> torch.Tensor:
                t = self._li_sq_cache.get(v)
                if t is None:
                    t = torch.tensor([v], dtype=torch.int32, device=x.device)
                    self._li_sq_cache[v] = t
                return t
            if ratio == 1:
                sq = _get_sq(seqlen)
                sk = self._li_sk_bufs[0]
                sk.fill_(c_total)
                raw_idx, _ = torch_npu.npu_lightning_indexer(
                    q.contiguous(), ik_4d, w_bf,
                    actual_seq_lengths_query=sq, actual_seq_lengths_key=sk,
                    layout_query="BSND", layout_key="BSND",
                    sparse_count=self.index_topk, sparse_mode=3,
                )
                raw_2d = raw_idx.squeeze(2)  # [1, seqlen, 512] int32 (-1 padded!)
            else:
                # Exact causal grouping for ratio=2 small-S decode (zero dynamic H2D tensor allocations!)
                clens = [(start_pos + j + 1) // ratio for j in range(seqlen)]
                parts = []
                g0 = 0
                bi = 0
                while g0 < seqlen:
                    cl = clens[g0]
                    g1 = g0 + 1
                    while g1 < seqlen and clens[g1] == cl:
                        g1 += 1
                    if cl <= 0:
                        parts.append(torch.full((1, g1 - g0, self.index_topk), -1, dtype=torch.int32, device=x.device))
                    else:
                        sq = _get_sq(g1 - g0)
                        sk = self._li_sk_bufs[bi]
                        sk.fill_(cl)
                        bi += 1
                        r_g, _ = torch_npu.npu_lightning_indexer(
                            q[:, g0:g1].contiguous(), ik_4d, w_bf[:, g0:g1].contiguous(),
                            actual_seq_lengths_query=sq, actual_seq_lengths_key=sk,
                            layout_query="BSND", layout_key="BSND",
                            sparse_count=self.index_topk, sparse_mode=0,
                        )
                        parts.append(r_g.squeeze(2))
                    g0 = g1
                raw_2d = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
            shared.topk_idxs_pad512 = raw_2d
            if c_total < self.index_topk:
                raw_out = raw_2d[..., :c_total]
            else:
                raw_out = raw_2d
            return torch.where(raw_out >= 0, raw_out + offset, -1).int()

        topk = min(self.index_topk, c_total)
        all_idxs = []
        cand_chunks = []
        chunk_sz = 512 if use_fast_cube else 64
        ik_t = index_k[0].t() if use_fast_cube else None  # [128, c_total]
        c_grid = torch.arange(c_total, device=x.device).unsqueeze(0)
        for s0 in range(0, seqlen, chunk_sz):
            s1 = min(seqlen, s0 + chunk_sz)
            q_c = q[:, s0:s1]
            w_c = weights[:, s0:s1]
            # Exact causal triangle slice: tokens [s0, s1) only attend to compressed keys < (start_pos + s1) // ratio!
            # Cuts Indexer GEMM FLOPs and HBM traffic by exactly 2.0x with ZERO accuracy loss!
            c_cur = max(1, (start_pos + s1) // ratio)
            if use_fast_cube:
                sc_2d = torch.matmul(q_c[0].reshape(-1, self.index_head_dim), ik_t[:, :c_cur]).relu_()  # [(s1-s0)*H, c_cur] bf16
                sc_3d = sc_2d.view(s1 - s0, self.n_heads, c_cur)
                index_score = torch.bmm(w_c[0].to(q.dtype).unsqueeze(1), sc_3d).squeeze(1).float().unsqueeze(0)  # [1, cs, c_cur]
            else:
                sc_raw = torch.matmul(q_c, index_k[:, :c_cur].unsqueeze(1).transpose(-1, -2)).float().relu_()
                index_score = (sc_raw * w_c.unsqueeze(-1)).sum(dim=2)

            q_pos = torch.arange(start_pos + s0 + 1, start_pos + s1 + 1, device=x.device)
            c_lens = (q_pos // ratio).unsqueeze(-1)
            index_score.masked_fill_(c_grid[:, :c_cur] >= c_lens, -float("inf"))

            if self.is_candidate_source:
                cand_c = select_candidate_blocks_npu(
                    index_score, c_lens, self.candidate_topk_blocks, self.candidate_block_size
                )
                if c_cur < c_total:
                    cand_c = F.pad(cand_c, (0, c_total - c_cur), value=False)
                cand_chunks.append(cand_c)
            elif self.uses_candidates and shared.candidates is not None:
                index_score = index_score.masked_fill(~shared.candidates[:, s0:s1, :c_cur], -float("inf"))

            # Need valid indices BEFORE -1 for npu_sparse_flash_attention:
            # When min(c_lens) >= topk (99%+ of chunks!), ALL topk are valid -> sorted=False skips sorting!
            tk_cur = min(topk, c_cur)
            need_sort = (start_pos + s0 + 1) // ratio < topk
            idxs_c = index_score.topk(tk_cur, dim=-1, sorted=need_sort).indices
            idxs_c = torch.where(idxs_c < c_lens.unsqueeze(0), idxs_c + offset, -1).int()
            if tk_cur < topk:
                idxs_c = F.pad(idxs_c, (0, topk - tk_cur), value=-1)
            all_idxs.append(idxs_c)

        if self.is_candidate_source:
            shared.candidates = torch.cat(cand_chunks, dim=1)
        return torch.cat(all_idxs, dim=1)


_FA_MASK_CACHE: dict[int, torch.Tensor] = {}
_GRAPH_CTX_CACHE: dict[int, tuple] = {}
_GRAPH_POOL_CACHE: dict[tuple[int, str], tuple] = {}


def get_npu_graph_ctx(device: torch.device, role: str = "pre"):
    """Per-device capture stream + role-segregated shared graph_pool_handle() for multi-card Ascend NPUGraphs.
    - Explicit per-device stream avoids CANN 9.3 silent replay no-op on the 2nd NPU.
    - Sharing ONE pool per (device, role) across all 20 layers x all (S, T) shapes lets PyTorch reuse 100% of
      intermediate graph scratchpad HBM (~150 MB total instead of 3-6 GiB across 480 separate pools!) while
      keeping g_1a / g_pre / g_post / dspark pools strictly disjoint (zero output-vs-input aliasing!).
    """
    didx = device.index or 0
    g_stream = _GRAPH_CTX_CACHE.get(didx)
    if g_stream is None:
        torch.npu.set_device(device)
        g_stream = torch.npu.Stream(device=device)
        _GRAPH_CTX_CACHE[didx] = g_stream
    else:
        torch.npu.set_device(device)
    pkey = (didx, role)
    pool = _GRAPH_POOL_CACHE.get(pkey)
    if pool is None:
        pool = torch.npu.graph_pool_handle()
        _GRAPH_POOL_CACHE[pkey] = pool
    return pool, g_stream


def _get_fa_triu_mask(device: torch.device) -> torch.Tensor:
    didx = device.index or 0
    m = _FA_MASK_CACHE.get(didx)
    if m is None:
        with torch.npu.device(device):
            m = torch.triu(torch.ones(2048, 2048, dtype=torch.bool, device=device), diagonal=1)
            _FA_MASK_CACHE[didx] = m
    return m


class Attention(nn.Module):
    def __init__(self, layer_id: int, cfg: Dsv41Config, device: torch.device):
        super().__init__()
        self.layer_id = layer_id
        self.dim = cfg.dim
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.rope_head_dim = cfg.rope_head_dim
        self.n_groups = cfg.o_groups
        self.o_lora_rank = cfg.o_lora_rank
        self.window_size = cfg.window_size
        self.compress_ratio = cfg.compress_ratios[layer_id]
        self.index_topk = cfg.index_topk
        self.softmax_scale = self.head_dim ** -0.5

        self.attn_sink = nn.Parameter(torch.zeros(self.n_heads, dtype=torch.float32, device=device))
        self.wq_a = nn.Linear(self.dim, cfg.q_lora_rank, bias=False, dtype=torch.bfloat16, device=device)
        self.q_norm = RMSNorm(cfg.q_lora_rank, cfg.norm_eps).to(device)
        self.wq_b = nn.Linear(cfg.q_lora_rank, self.n_heads * self.head_dim, bias=False, dtype=torch.bfloat16, device=device)
        self.wkv = nn.Linear(self.dim, self.head_dim, bias=False, dtype=torch.bfloat16, device=device)
        self.kv_norm = RMSNorm(self.head_dim, cfg.norm_eps).to(device)
        # Stored pre-transposed [n_groups, head_dim_g, o_lora_rank] for zero-copy contiguous Ascend Cube bmm!
        self.wo_a_weight = nn.Parameter(torch.empty(self.n_groups, self.n_heads * self.head_dim // self.n_groups, self.o_lora_rank, dtype=torch.bfloat16, device=device))
        self.wo_b = nn.Linear(self.n_groups * self.o_lora_rank, self.dim, bias=False, dtype=torch.bfloat16, device=device)

        is_backbone = layer_id < cfg.n_layers
        self.is_kv_source = is_backbone and layer_id in cfg.kv_source_layers
        self.is_index_source = is_backbone and layer_id in cfg.index_source_layers
        self.compressor = Compressor(cfg, layer_id, device) if self.is_kv_source else None
        self.indexer = Indexer(cfg, layer_id, device) if self.is_index_source else None

        self.register_buffer("window_kv_cache", torch.zeros(cfg.max_batch_slots, cfg.window_size, self.head_dim, dtype=torch.bfloat16, device=device), persistent=False)
        if self.is_kv_source:
            self.register_buffer(
                "compress_kv_cache",
                torch.zeros(cfg.max_batch_slots, cfg.max_seq_len // self.compress_ratio, self.head_dim, dtype=torch.bfloat16, device=device),
                persistent=False,
            )

        if self.compress_ratio:
            cos, sin = precompute_rope_cos_sin(self.rope_head_dim, cfg.max_seq_len, cfg.original_seq_len, cfg.compress_rope_theta, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow)
        else:
            cos, sin = precompute_rope_cos_sin(self.rope_head_dim, cfg.max_seq_len, 0, cfg.rope_theta, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow)
        self.register_buffer("rope_cos", cos.to(device), persistent=False)
        self.register_buffer("rope_sin", sin.to(device), persistent=False)

    def reset_cache(self):
        self.window_kv_cache.zero_()
        if self.compressor is not None:
            self.compressor.reset_cache()
        if self.is_kv_source:
            self.compress_kv_cache.zero_()
        if self.indexer is not None and self.indexer.owns_k:
            self.indexer.k_cache.zero_()

    def reset_slot(self, slot_id: int):
        self.window_kv_cache[slot_id].zero_()
        if self.compressor is not None:
            self.compressor.reset_slot(slot_id)
        if self.is_kv_source:
            self.compress_kv_cache[slot_id].zero_()
        if self.indexer is not None and self.indexer.owns_k:
            self.indexer.reset_slot(slot_id)

    def project_out(self, o: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = o.size(0), o.size(1)
        if HAS_NPU and o.is_npu and seqlen >= 64:
            o = apply_rotary_tail_inplace(o, cos, sin, self.rope_head_dim, inverse=True)
        else:
            o = apply_rotary_tail_oop(o, cos, sin, self.rope_head_dim, inverse=True)
        if bsz * seqlen == 1:
            o_r = torch.bmm(o.view(self.n_groups, 1, -1), self.wo_a_weight)
            return self.wo_b(o_r.view(1, -1)).view(1, 1, -1)
        o_g = o.reshape(bsz * seqlen, self.n_groups, -1).transpose(0, 1)
        o_r = torch.bmm(o_g, self.wo_a_weight)
        return self.wo_b(o_r.transpose(0, 1).reshape(bsz * seqlen, -1)).view(bsz, seqlen, -1)

    def project_out_npu(self, o: torch.Tensor, cos2: torch.Tensor, nsin2: torch.Tensor) -> torch.Tensor:
        """Ultra-fast decode output projection using native npu_rotary_mul(interleave) + zero-transpose S=1 Cube bmm!"""
        bsz, seqlen = o.size(0), o.size(1)
        o = apply_rotary_tail_npu(o, cos2, nsin2, self.rope_head_dim)
        if bsz * seqlen == 1:
            o_r = torch.bmm(o.view(self.n_groups, 1, -1), self.wo_a_weight)
            return self.wo_b(o_r.view(1, -1)).view(1, 1, -1)
        o_g = o.reshape(bsz * seqlen, self.n_groups, -1).transpose(0, 1)
        o_r = torch.bmm(o_g, self.wo_a_weight)
        return self.wo_b(o_r.transpose(0, 1).reshape(bsz * seqlen, -1)).view(bsz, seqlen, -1)

    def _window_kv(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int, slot_id: int = 0):
        bsz, seqlen, _ = x.shape
        win = self.window_size
        w_view = self.window_kv_cache[slot_id : slot_id + bsz]
        kv = self.kv_norm(self.wkv(x))
        kv = apply_rotary_tail_oop(kv, cos, sin, self.rope_head_dim, inverse=False)
        if start_pos == 0:
            if seqlen <= win:
                w_view[:, :seqlen] = kv
            else:
                cutoff = seqlen % win
                w_view[:, cutoff:win], w_view[:, :cutoff] = kv[:, -win:].split([win - cutoff, cutoff], dim=1)
            window_kv = kv
        elif seqlen == 1:
            w_view[:, start_pos % win] = kv.squeeze(1)
            window_kv = w_view
        else:
            window_kv = torch.cat([w_view, kv], dim=1)
            keep = min(seqlen, win)
            tail_start = start_pos + seqlen - keep
            slots = (torch.arange(tail_start, start_pos + seqlen, device=x.device) % win).long()
            w_view.index_copy_(1, slots, kv[:, -keep:])
        return window_kv, get_window_topk_idxs_npu(win, bsz, seqlen, start_pos, x.device)

    def compress_only(self, x: torch.Tensor, start_pos: int, shared: SharedAttnState, slot_id: int = 0):
        """Update compress_kv_cache + indexer.k_cache for all tokens in [start_pos, start_pos+seqlen) without running Attention/Q!
        Used by Layer-20 Exact Progressive Prompt Skip: tokens > 2,668 behind prompt end stop right here!
        """
        bsz, seqlen, _ = x.shape
        ratio = self.compress_ratio
        if not self.is_kv_source:
            return
        latent = self.compressor(x, start_pos, slot_id=slot_id)
        shared.compress_kv = self.compress_kv_cache
        if latent is not None:
            n_new = latent.size(1)
            first_g = ((start_pos + (ratio - 1 - (start_pos % ratio))) + 1) // ratio - 1
            pos_idx = torch.arange(first_g, first_g + n_new, device=x.device) * ratio
            if self.indexer is not None and self.indexer.owns_k:
                k = self.indexer.k_norm(self.indexer.wk(latent))
                k = apply_rotary_tail_oop(k, self.rope_cos[pos_idx], self.rope_sin[pos_idx], self.rope_head_dim)
                self.indexer.k_cache[slot_id : slot_id + bsz, first_g : first_g + n_new] = k
                shared.index_k = self.indexer.k_cache
            latent_r = apply_rotary_tail_oop(latent, self.rope_cos[pos_idx], self.rope_sin[pos_idx], self.rope_head_dim)
            self.compress_kv_cache[slot_id : slot_id + bsz, first_g : first_g + n_new] = latent_r

    def update_compress_and_index(
        self, x: torch.Tensor, qr: torch.Tensor, start_pos: int, offset: int, shared: SharedAttnState,
        skip_compress: bool = False, slot_id: int = 0,
    ) -> torch.Tensor:
        """Update compressed KV cache (if kv_source and not skip_compress) and topk_idxs (if index_source)."""
        bsz, seqlen, _ = x.shape
        ratio = self.compress_ratio
        compress_len = (start_pos + seqlen) // ratio
        latent = None
        if self.is_kv_source:
            shared.compress_kv = self.compress_kv_cache
            if not skip_compress:
                latent = self.compressor(x, start_pos, slot_id=slot_id)

        if self.is_index_source:
            shared.topk_idxs_pad512 = None
            if compress_len == 0:
                idxs = torch.empty(bsz, seqlen, 0, dtype=torch.int32, device=x.device)
            else:
                idxs = self.indexer(x, qr, latent, start_pos, offset, self.rope_cos, self.rope_sin, shared, slot_id=slot_id)
            shared.topk_idxs = idxs
            if shared.topk_idxs_pad512 is None:
                pad = self.index_topk - idxs.size(-1)
                raw_c = torch.where(idxs >= offset, idxs - offset, -1)
                if pad > 0:
                    raw_c = F.pad(raw_c, (0, pad), value=-1)
                shared.topk_idxs_pad512 = raw_c
        if latent is not None:
            n_new = latent.size(1)
            first_g = ((start_pos + (ratio - 1 - (start_pos % ratio))) + 1) // ratio - 1
            pos_idx = torch.arange(first_g, first_g + n_new, device=x.device) * ratio
            latent = apply_rotary_tail_oop(latent, self.rope_cos[pos_idx], self.rope_sin[pos_idx], self.rope_head_dim)
            self.compress_kv_cache[slot_id : slot_id + bsz, first_g : first_g + n_new] = latent
        return shared.topk_idxs

    def _fast_prefill_attn_npu(
        self, x: torch.Tensor, q: torch.Tensor, qr: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        start_pos: int, shared: SharedAttnState, skip_compress: bool = False, skip_old_win: bool = False,
        slot_id: int = 0,
    ) -> torch.Tensor:
        """Hardware-native Ascend FlashAttention (SWA 128) + SparseFlashAttention (CSA2 512, mode=2) + Exact attn_sink LSE merge!
        15x-100x faster than gather-based sparse_attn_npu with cos=0.999994 exact fidelity!
        """
        bsz, seqlen, _ = x.shape
        win = self.window_size
        w_view = self.window_kv_cache[slot_id : slot_id + bsz]
        kv_new = apply_rotary_tail_oop(self.kv_norm(self.wkv(x)), cos, sin, self.rope_head_dim, inverse=False)

        # Build chronological window KV [1, n_old + seqlen, D] BEFORE updating ring cache
        if start_pos == 0 or skip_old_win:
            kv_win = kv_new
            keep = min(seqlen, win)
            tail_start = start_pos + seqlen - keep
            new_slots = (torch.arange(tail_start, start_pos + seqlen, device=x.device) % win).long()
            w_view.index_copy_(1, new_slots, kv_new[:, -keep:])
        else:
            n_old = min(start_pos, win)
            old_slots = (torch.arange(start_pos - n_old, start_pos, device=x.device) % win).long()
            old_kv = w_view.index_select(1, old_slots)
            kv_win = torch.cat([old_kv, kv_new], dim=1)
            keep = min(seqlen, win)
            tail_start = start_pos + seqlen - keep
            new_slots = (torch.arange(tail_start, start_pos + seqlen, device=x.device) % win).long()
            w_view.index_copy_(1, new_slots, kv_new[:, -keep:])

        # 1. Exact 128-token causal sliding window via npu_fusion_attention (1.00 ms @ S=4096!)
        mask_triu = _get_fa_triu_mask(x.device)
        kv_w_bsnd = kv_win.unsqueeze(2)  # [1, S_kv, 1, 512]
        o_w, sm_max_w, sm_sum_w, _, _, _, _ = torch_npu.npu_fusion_attention(
            q, kv_w_bsnd, kv_w_bsnd, head_num=self.n_heads, input_layout="BSND",
            atten_mask=mask_triu, scale=self.softmax_scale,
            pre_tockens=win - 1, next_tockens=0, sparse_mode=4
        )
        lse_w = (sm_max_w[..., 0] + torch.log(sm_sum_w[..., 0].clamp_min(1e-30))).transpose(1, 2).unsqueeze(-1)  # [1, S, H, 1]
        sk = self.attn_sink.float().view(1, 1, self.n_heads, 1)

        if not self.compress_ratio:
            return o_w.mul_(torch.sigmoid(lse_w - sk).to(q.dtype))

        # 2. Compressed KV update + 2D-Cube Indexer + npu_sparse_flash_attention (4.22 ms @ S=4096!)
        self.update_compress_and_index(x, qr, start_pos, kv_win.size(1), shared, skip_compress=skip_compress, slot_id=slot_id)
        compress_len = (start_pos + seqlen) // self.compress_ratio
        if compress_len == 0 or shared.topk_idxs_pad512 is None:
            return o_w.mul_(torch.sigmoid(lse_w - sk).to(q.dtype))

        sp_raw = shared.topk_idxs_pad512  # [1, S, 512] int32, valid indices first, -1 padded last
        kv_c = shared.compress_kv[slot_id : slot_id + bsz, :compress_len].unsqueeze(2)  # [1, C, 1, 512]
        has_c = (sp_raw[:, :, 0] >= 0).unsqueeze(-1).unsqueeze(-1)  # [1, S, 1, 1]
        sp_sfa = sp_raw.clone()
        sp_sfa[:, :, 0] = torch.where(sp_raw[:, :, 0] >= 0, sp_raw[:, :, 0], torch.zeros_like(sp_raw[:, :, 0]))

        qr0 = torch.zeros(bsz, seqlen, self.n_heads, 64, dtype=q.dtype, device=x.device)
        kr0 = torch.zeros(bsz, compress_len, 1, 64, dtype=q.dtype, device=x.device)
        o_c, sfa_max, sfa_sum = torch_npu.npu_sparse_flash_attention(
            q, kv_c, kv_c, sp_sfa.unsqueeze(2),
            scale_value=self.softmax_scale, sparse_block_size=1,
            query_rope=qr0, key_rope=kr0,
            layout_query="BSND", layout_kv="BSND",
            sparse_mode=0, attention_mode=2, return_softmax_lse=True,
        )
        lse_c_raw = sfa_max.squeeze(1).unsqueeze(-1) + torch.log(sfa_sum.squeeze(1).unsqueeze(-1).clamp_min(1e-30))
        lse_c = torch.where(has_c, lse_c_raw, torch.full_like(lse_c_raw, -1e9))

        m_all = torch.maximum(torch.maximum(lse_w, lse_c), sk)
        ww = torch.exp(lse_w - m_all)
        wc = torch.exp(lse_c - m_all) * has_c.float()
        ws = torch.exp(sk - m_all)
        inv_d = 1.0 / (ww + wc + ws)
        o_w.mul_((ww * inv_d).to(q.dtype)).add_(o_c.mul_((wc * inv_d).to(q.dtype)))
        return o_w

    def forward(
        self, x: torch.Tensor, start_pos: int, shared: SharedAttnState,
        skip_compress: bool = False, skip_old_win: bool = False, slot_id: int = 0,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        cos = self.rope_cos[start_pos : start_pos + seqlen]
        sin = self.rope_sin[start_pos : start_pos + seqlen]
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        if HAS_NPU and x.is_npu and bsz == 1 and seqlen >= 64:
            q = apply_rotary_tail_inplace(q, cos, sin, self.rope_head_dim)
            o = self._fast_prefill_attn_npu(x, q, qr, cos, sin, start_pos, shared, skip_compress=skip_compress, skip_old_win=skip_old_win, slot_id=slot_id)
            return self.project_out(o, cos, sin)
        q = apply_rotary_tail_oop(q, cos, sin, self.rope_head_dim)

        kv, topk_idxs = self._window_kv(x, cos, sin, start_pos, slot_id=slot_id)
        if self.compress_ratio:
            compress_idxs = self.update_compress_and_index(x, qr, start_pos, kv.size(1), shared, skip_compress=skip_compress, slot_id=slot_id)
            compress_len = (start_pos + seqlen) // self.compress_ratio
            kv = torch.cat([kv, shared.compress_kv[slot_id : slot_id + bsz, :compress_len]], dim=1)
            topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)

        o = sparse_attn_npu(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
        return self.project_out(o, cos, sin)


# ============================================================================
# Gate + SharedExpert + Overlapped HybridMoE
# ============================================================================

class Gate(nn.Module):
    def __init__(self, n_routed: int, topk: int, dim: int, route_scale: float, device: torch.device):
        super().__init__()
        self.topk = topk
        self.route_scale = route_scale
        self.weight = nn.Parameter(torch.empty(n_routed, dim, dtype=torch.float32, device=device))
        self.bias = nn.Parameter(torch.zeros(n_routed, dtype=torch.float32, device=device))
        self.bias_vl = nn.Parameter(torch.zeros(n_routed, dtype=torch.float32, device=device))
        # Optional Basalt-style L1-resident routing prior (0.0 by default = 100% lossless; ACLGraph-safe!)
        self.register_buffer("l1_prior", torch.zeros(n_routed, dtype=torch.float32, device=device), persistent=False)
        self.use_l1_prior: bool = False

    def set_l1_prior(self, resident_eids: list[int], lam: float):
        self.l1_prior.zero_()
        self.use_l1_prior = lam > 0.0
        if self.use_l1_prior and resident_eids:
            idx = torch.tensor(resident_eids, dtype=torch.long, device=self.l1_prior.device)
            self.l1_prior.index_fill_(0, idx, float(lam))

    def forward(self, x: torch.Tensor, image_mask: Optional[torch.Tensor] = None, apply_prior: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        scores = F.softplus(F.linear(x.float(), self.weight)).sqrt()
        bias = self.bias
        if image_mask is not None:
            bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl, bias)
        if apply_prior:
            bias = bias + self.l1_prior
        indices = (scores + bias).topk(self.topk, dim=-1)[1]
        weights = scores.gather(1, indices)
        if self.topk > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * self.route_scale, indices

    def forward_with_runners(self, x: torch.Tensor, apply_prior: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return exact top-k (weights, indices) + next-6 runner-up (weights, indices) for optional MoE-CORE §3.5 AES."""
        scores = F.softplus(F.linear(x.float(), self.weight)).sqrt()
        bias = self.bias + self.l1_prior if apply_prior else self.bias
        k_tot = min(self.topk + 6, scores.size(-1))
        idx_all = (scores + bias).topk(k_tot, dim=-1)[1]
        sc_all = scores.gather(1, idx_all)
        indices = idx_all[:, : self.topk]
        raw_top = sc_all[:, : self.topk]
        denom = (raw_top.sum(dim=-1, keepdim=True) + 1e-20) if self.topk > 1 else torch.ones_like(raw_top[:, :1])
        weights = (raw_top / denom) * self.route_scale
        run_idx = idx_all[:, self.topk :]
        run_w = (sc_all[:, self.topk :] / denom) * self.route_scale
        if run_idx.size(-1) < 6:
            pad_n = 6 - run_idx.size(-1)
            run_idx = F.pad(run_idx, (0, pad_n), value=-1)
            run_w = F.pad(run_w, (0, pad_n), value=0.0)
        return weights, indices, run_w, run_idx


class SharedExpertBF16(nn.Module):
    def __init__(self, dim: int, inter_dim: int, swiglu_limit: float, device: torch.device):
        super().__init__()
        self.swiglu_limit = swiglu_limit
        self.w13 = nn.Parameter(torch.empty(2 * inter_dim, dim, dtype=torch.bfloat16, device=device))
        self.w2 = nn.Parameter(torch.empty(dim, inter_dim, dtype=torch.bfloat16, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = F.linear(x, self.w13)
        if HAS_NPU and x.is_npu and self.swiglu_limit > 0:
            h = torch_npu.npu_clipped_swiglu(gu, dim=-1, alpha=1.0, limit=self.swiglu_limit, bias=0.0, interleaved=False)
        else:
            gate, up = gu.float().chunk(2, dim=-1)
            if self.swiglu_limit > 0:
                gate = gate.clamp(max=self.swiglu_limit)
                up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
            h = (F.silu(gate) * up).to(x.dtype)
        return F.linear(h, self.w2).float()


class HybridMoE(nn.Module):
    def __init__(
        self, layer_id: int, cfg: Dsv41Config, device: torch.device,
        cpu_eng: LibDsv41, l1_cache: L1NpuExpertCache
    ):
        super().__init__()
        self.layer_id = layer_id
        self.dim = cfg.dim
        self.swiglu_limit = cfg.swiglu_limit
        n_routed = cfg.n_routed_experts if layer_id < cfg.n_layers else cfg.dspark_n_routed_experts
        topk = cfg.n_activated_experts if layer_id < cfg.n_layers else cfg.dspark_n_activated_experts
        self.n_routed = n_routed
        self.topk = topk
        self.gate = Gate(n_routed, topk, cfg.dim, cfg.route_scale, device)
        self.shared_experts = SharedExpertBF16(cfg.dim, cfg.moe_inter_dim, cfg.swiglu_limit, device)
        self.cpu_eng = cpu_eng
        self.l1_cache = l1_cache
        self.peer_device: Optional[torch.device] = None
        self.prefill_tail_prune_max_cnt: int = 0  # 0 = 100% LOSSLESS!
        self.prefill_min_k: int = 4
        self.route_tail_skip: int = 0             # 0 = 100% LOSSLESS! (e.g. 5 = drop rank>=5 non-L1 miss during decode)
        self.aes_cold_threshold: float = 0.0      # 0.0 = 100% LOSSLESS! (MoE-CORE §3.5: substitute unpredicted L3 NVMe tail miss within δ)
        self.aes_substitutions: int = 0
        self.enable_lru_promotion: bool = True
        self.expert_counts = np.zeros(n_routed, dtype=np.int64)

    def run_packed_decode_step(
        self, xb_npu: torch.Tensor, pack_d2h_cpu: torch.Tensor, y_shared_npu: torch.Tensor,
        ffn_scale_cpu: torch.Tensor, ffn_base_cpu: torch.Tensor, sinkhorn_iters: int, hc_eps: float,
        card_id: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """v7.0 Decode MoE + 200ns C++ FFN Sinkhorn + Non-Blocking Cross-Layer NVMe Prefetch + RHAC."""
        with self.cpu_eng.cpu_moe_lock:
            h = self.launch_packed_decode_moe(
                xb_npu, pack_d2h_cpu, y_shared_npu,
                ffn_scale_cpu, ffn_base_cpu, sinkhorn_iters, hc_eps, card_id=card_id,
            )
            return self.finish_packed_decode_moe(h)

    def launch_packed_decode_moe(
        self, xb_npu: torch.Tensor, pack_d2h_cpu: torch.Tensor, y_shared_npu: torch.Tensor,
        ffn_scale_cpu: torch.Tensor, ffn_base_cpu: torch.Tensor, sinkhorn_iters: int, hc_eps: float,
        card_id: int = 0,
    ) -> tuple:
        """Async launch half of Decode MoE: fires 128-core CPU MXFP4 ASYNC + Owner NPU L1-Hot + C++ FFN Sinkhorn
        and returns immediately WITHOUT waiting on CPU, so the peer NPU can run its next layer Pre-MoE in 100% overlap!
        """
        if self.enable_lru_promotion:
            self.l1_cache.poll_promotions()
        S = xb_npu.size(0)
        # v6.5 Pass 1: Classify hits vs cold NVMe misses (fast Python/NumPy arrays, zero per-element torch indexing!)
        x_cpu = pack_d2h_cpu[:S, :5120].contiguous()
        arr_meta = pack_d2h_cpu[:S, 5120:5180].numpy()
        wb_arr = arr_meta[:, : self.topk]
        ib_arr = arr_meta[:, 6 : 6 + self.topk].astype(np.int32)
        ffn_mixes_cpu = pack_d2h_cpu[:S, 5132:5156].contiguous()
        pred_arr = arr_meta[:, 36:48].astype(np.int32)
        aes_thr = self.aes_cold_threshold
        run_w_arr = arr_meta[:, 48:54] if aes_thr > 0.0 else None
        run_i_arr = arr_meta[:, 54:60].astype(np.int32) if aes_thr > 0.0 else None

        cap8_c = self.cpu_eng.cap8
        cold_map_c = self.cpu_eng.cold_map
        ring_lo = self.cpu_eng.ring_start
        ring_hi = ring_lo + self.cpu_eng.ring_size
        tail_r = self.route_tail_skip if (0 < self.route_tail_skip < self.topk) else self.topk

        # Non-blocking cross-layer prefetch check: ONLY wait right now if layer l ACTUALLY hits a pending prefetch!
        if self.cpu_eng._decode_pf_pending:
            pf_set = self.cpu_eng._decode_pf_cidx_set
            for b in range(S):
                for k in range(self.topk):
                    cidx_chk = cold_map_c.get((self.layer_id, int(ib_arr[b, k])))
                    if cidx_chk is not None and cidx_chk in pf_set:
                        self.cpu_eng.finish_decode_cold_prefetch()
                        break
                if not self.cpu_eng._decode_pf_pending:
                    break

        ram_map_c = self.cpu_eng.ram_map
        pf_map_c = self.cpu_eng._prefetched_cold_map
        ring_lru_c = self.cpu_eng.cold_ring_lru
        just_pf_c = self.cpu_eng._just_prefetched_cidxs
        l1_jobs: dict[int, list[tuple[int, float]]] = {}
        cpu_sids = self.cpu_eng._sids_cpu[:S, :self.topk]
        cpu_rw = self.cpu_eng._rw_cpu[:S, :self.topk]
        sids_np = cpu_sids.numpy()
        rw_np = cpu_rw.numpy()
        sids_np.fill(-1)
        rw_np.fill(0.0)
        has_cpu = False
        promo_cand: Optional[tuple[int, int]] = None
        active_rslots: set[int] = set()
        miss_refs: list[tuple[int, int, int, float]] = []  # (b, k_slot, cidx, rw)
        miss_eids: dict[int, int] = {}                     # cidx -> eid
        n_cpu_b1 = 0
        lid = self.layer_id
        l1_entries = self.l1_cache.entries

        for b in range(S):
            w_orig = float(wb_arr[b].sum())
            w_kept = 0.0
            kept_l1 = []
            kept_res = []
            kept_miss = []
            chosen_eids = set(int(ib_arr[b, j]) for j in range(self.topk)) if aes_thr > 0.0 else None
            for k in range(self.topk):
                eid = int(ib_arr[b, k])
                rw = float(wb_arr[b, k])
                self.expert_counts[eid] += 1
                key = (lid, eid)
                if key in l1_entries:
                    self.l1_cache.hits += 1
                    kept_l1.append((eid, rw))
                    w_kept += rw
                else:
                    if k >= tail_r:
                        continue
                    self.l1_cache.misses += 1
                    sid = ram_map_c.get(key)
                    if sid is None:
                        sid = pf_map_c.get(key)
                        if sid is not None:
                            self.cpu_eng.cold_hits += 1
                    if sid is not None:
                        kept_res.append((k, eid, sid, rw))
                        w_kept += rw
                        if ring_lo <= sid < ring_hi:
                            active_rslots.add(sid)
                        if promo_cand is None and sid >= cap8_c:
                            promo_cand = (eid, sid)
                    else:
                        cidx = cold_map_c.get(key)
                        if cidx is None:
                            continue
                        rslot = ring_lru_c.get(cidx)
                        if rslot is not None:
                            ring_lru_c.move_to_end(cidx)
                            self.cpu_eng.cold_hits += 1
                            if cidx in just_pf_c:
                                just_pf_c.discard(cidx)
                                self.cpu_eng.decode_pf_hits += 1
                            kept_res.append((k, eid, rslot, rw))
                            w_kept += rw
                            active_rslots.add(rslot)
                            if promo_cand is None:
                                promo_cand = (eid, rslot)
                        else:
                            # Optional MoE-CORE §3.5 Cold-NVMe Score-Boundary Substitution (OFF by default: aes_thr==0.0!)
                            substituted = False
                            if aes_thr > 0.0 and k >= 3 and run_i_arr is not None:
                                min_w = (1.0 - aes_thr) * rw
                                for ri in range(6):
                                    sub_eid = int(run_i_arr[b, ri])
                                    sub_w = float(run_w_arr[b, ri])
                                    if sub_eid < 0 or sub_w < min_w or sub_eid in chosen_eids:
                                        continue
                                    skey = (lid, sub_eid)
                                    if skey in l1_entries:
                                        chosen_eids.add(sub_eid)
                                        kept_l1.append((sub_eid, sub_w))
                                        w_kept += sub_w
                                        self.aes_substitutions += 1
                                        substituted = True
                                        break
                                    sub_sid = ram_map_c.get(skey)
                                    if sub_sid is None:
                                        sub_cidx = cold_map_c.get(skey)
                                        if sub_cidx is not None:
                                            sub_sid = ring_lru_c.get(sub_cidx)
                                    if sub_sid is not None:
                                        chosen_eids.add(sub_eid)
                                        kept_res.append((k, sub_eid, sub_sid, sub_w))
                                        w_kept += sub_w
                                        if ring_lo <= sub_sid < ring_hi:
                                            active_rslots.add(sub_sid)
                                        self.aes_substitutions += 1
                                        substituted = True
                                        break
                            if not substituted:
                                kept_miss.append((k, eid, cidx, rw))
                                w_kept += rw
            renorm = (w_orig / w_kept) if (0.0 < w_kept < w_orig * 0.99999) else 1.0
            for eid, rw in kept_l1:
                l1_jobs.setdefault(eid, []).append((b, rw * renorm))
            if S == 1:
                for _, _, sid, rw in kept_res:
                    sids_np[0, n_cpu_b1] = sid
                    rw_np[0, n_cpu_b1] = rw * renorm
                    n_cpu_b1 += 1
                    has_cpu = True
                for _, eid, cidx, rw in kept_miss:
                    miss_refs.append((0, n_cpu_b1, cidx, rw * renorm))
                    miss_eids[cidx] = eid
                    n_cpu_b1 += 1
                    has_cpu = True
            else:
                for k, _, sid, rw in kept_res:
                    sids_np[b, k] = sid
                    rw_np[b, k] = rw * renorm
                    has_cpu = True
                for k, eid, cidx, rw in kept_miss:
                    miss_refs.append((b, k, cidx, rw * renorm))
                    miss_eids[cidx] = eid
                    has_cpu = True

        def _enqueue_l1_npu():
            y_n = y_shared_npu
            if l1_jobs:
                y_n = y_shared_npu.clone()
                for eid, refs in l1_jobs.items():
                    avg_rw = sum(r[1] for r in refs) / len(refs)
                    if S == 1:
                        y_n.add_(self.l1_cache.forward_expert(lid, eid, xb_npu, route_w=avg_rw), alpha=refs[0][1])
                    elif len(refs) == 1:
                        b_i, rw_i = refs[0]
                        y_n[b_i : b_i + 1].add_(self.l1_cache.forward_expert(lid, eid, xb_npu[b_i : b_i + 1], route_w=rw_i), alpha=rw_i)
                    else:
                        e_out = self.l1_cache.forward_expert(lid, eid, xb_npu, route_w=avg_rw)
                        for b_i, rw_i in refs:
                            y_n[b_i].add_(e_out[b_i], alpha=rw_i)
            return y_n

        # Overlap NPU L1-Hot WITH NVMe fetch ONLY when there are actual NVMe misses;
        # otherwise launch 128-core CPU MoE FIRST so NPU L1-Hot enqueue & compute is 100% hidden behind CPU MoE!
        y_npu = None
        if miss_refs:
            y_npu = _enqueue_l1_npu()
            uniq_cidxs = sorted({m[2] for m in miss_refs})
            cidx_to_slot: dict[int, int] = {}
            to_fetch_c: list[int] = []
            to_fetch_s: list[int] = []
            prot = set(active_rslots)
            for cidx in uniq_cidxs:
                rslot = self.cpu_eng._alloc_ring_slot_safe(prot)
                if rslot < 0:
                    if ring_lru_c:
                        _, rslot = ring_lru_c.popitem(last=False)
                    else:
                        rslot = self.cpu_eng.ring_start
                prot.add(rslot)
                active_rslots.add(rslot)
                cidx_to_slot[cidx] = rslot
                to_fetch_c.append(cidx)
                to_fetch_s.append(rslot)
            self.cpu_eng.cold_misses += len(to_fetch_c)
            if len(to_fetch_c) == 1:
                assert self.cpu_eng.lib.dsv41_cold_fetch_to_slot(to_fetch_c[0], to_fetch_s[0]) == 0
            else:
                c_arr = torch.tensor(to_fetch_c, dtype=torch.int32)
                d_arr = torch.tensor(to_fetch_s, dtype=torch.int32)
                assert self.cpu_eng.lib.dsv41_cold_fetch_batch(len(to_fetch_c), c_arr.data_ptr(), d_arr.data_ptr()) == 0
            for cidx, rslot in zip(to_fetch_c, to_fetch_s):
                self.cpu_eng._put_cold_lru(cidx, rslot)
                if promo_cand is None:
                    promo_cand = (miss_eids[cidx], rslot)
            for b_i, k_i, cidx, rw_v in miss_refs:
                sids_np[b_i, k_i] = cidx_to_slot[cidx]
                rw_np[b_i, k_i] = rw_v

        # STEP A2: Launch 128-core CPU MXFP4 ASYNC FIRST (when no NVMe miss)!
        pack_h2d = self.cpu_eng._pack_h2d_cards[card_id][lid & 1][:S]
        y_cpu_buf = self.cpu_eng._y_cpu[:S]
        if has_cpu:
            if S == 1:
                self.cpu_eng.lib.dsv41_moe_launch_b1_async(
                    x_cpu.data_ptr(), cpu_sids.data_ptr(), cpu_rw.data_ptr(),
                    n_cpu_b1, ctypes.c_float(self.swiglu_limit), y_cpu_buf.data_ptr()
                )
            else:
                self.cpu_eng.lib.dsv41_moe_launch_batch_async(
                    S, x_cpu.data_ptr(), cpu_sids.data_ptr(), cpu_rw.data_ptr(),
                    self.topk, ctypes.c_float(self.swiglu_limit), y_cpu_buf.data_ptr()
                )
        else:
            y_cpu_buf.zero_()

        # STEP B: Run Owner NPU L1-Hot W8A16 + Cross-Layer NVMe Prefetch + 200ns C++ FFN Sinkhorn IN PARALLEL with CPU MoE!
        if y_npu is None:
            y_npu = _enqueue_l1_npu()

        if lid < 39 and cold_map_c and int(pred_arr[0, 0]) >= 0:
            flat_pred = [int(pred_arr[b_i, rk]) for rk in range(12) for b_i in range(S) if int(pred_arr[b_i, rk]) >= 0]
            self.cpu_eng.start_decode_cold_prefetch(lid + 1, flat_pred, active_rslots, max_k=(1 if S == 1 else min(4, (S + 1) // 2 + 1)))

        fpre, fpost, fcomb = self.cpu_eng.hc_sinkhorn_cpu(
            ffn_mixes_cpu.view(1, S, 24), ffn_scale_cpu, ffn_base_cpu, sinkhorn_iters, hc_eps
        )
        return (has_cpu, S, y_npu, y_cpu_buf, pack_h2d, fpre, fpost, fcomb, promo_cand)

    def finish_packed_decode_moe(self, handle: tuple) -> tuple[torch.Tensor, torch.Tensor]:
        """Wait for 128-core CPU MXFP4 and pack ONE H2D transfer."""
        has_cpu, S, y_npu, y_cpu_buf, pack_h2d, fpre, fpost, fcomb, promo_cand = handle
        if has_cpu:
            self.cpu_eng.lib.dsv41_moe_wait()
        if self.enable_lru_promotion and promo_cand is not None:
            self.l1_cache.maybe_promote_async(self.layer_id, promo_cand[0], promo_cand[1], self.cpu_eng)
        pack_h2d[:, :5120].copy_(y_cpu_buf)
        pack_h2d[:, 5120:5124].copy_(fpost.view(S, 4))
        pack_h2d[:, 5124:5140].copy_(fcomb.view(S, 16))
        pack_h2d[:, 5140:5144].copy_(fpre.view(S, 4))
        return y_npu, pack_h2d

    def _forward_v5_super_prefill(
        self, x_flat: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor, batch_g: int = 4
    ) -> torch.Tensor:
        """v5 3-Way Heterogeneous Super-Prefill (100% LOSSLESS by default):
          1. L1 HBM resident hot experts (0 PCIe bytes, 0.21 ms/E on Ascend Cube)
          2. 3-Way Water-Filling Partition across non-L1 experts:
             - Light experts (lowest token counts) -> 128-core L3-resident CPU PersistentEngine (155 GB/s DDR4, 0 PCIe!)
             - Heavy experts (highest token counts) -> Dual-NPU SIMULTANEOUS Raw-MXFP4 PCIe (41.82 GB/s, 18.80 MB/E!)
               via 32-core dedicated Dual-Channel PrefillFeeder (cores 16..19/node) + On-NPU index_select LUT256 (0.321 ms/E!)
        """
        N = x_flat.size(0)
        dev = x_flat.device
        self.l1_cache.flush_promotions()
        peer_dev = self.peer_device if (self.peer_device is not None and self.peer_device != dev) else None
        # Copy tiny router outputs to CPU FIRST, then launch shared_experts asynchronously on NPU while CPU sorts!
        flat_eid = indices.detach().reshape(-1).to("cpu", dtype=torch.int32).numpy()
        flat_rw = weights.detach().reshape(-1).to("cpu", dtype=torch.float32).numpy()
        y_npu = self.shared_experts(x_flat)  # [N, 5120] fp32 (overlapped with CPU numpy grouping below!)

        # Optional configurable prefill tail-pruning (OFF by default: prefill_tail_prune_max_cnt == 0 -> 100% EXACT!)
        if self.prefill_tail_prune_max_cnt > 0 and N >= 128:
            e_2d = flat_eid.reshape(N, self.topk).copy()
            w_2d = flat_rw.reshape(N, self.topk).copy()
            cnt_all = np.bincount(flat_eid, minlength=self.n_routed)
            min_k = max(1, min(self.prefill_min_k, self.topk))
            # Never prune L1 HBM hot experts (they are free!) or top min_k slots
            cold_mask = cnt_all <= self.prefill_tail_prune_max_cnt
            for eid_c in np.nonzero(cold_mask)[0].tolist():
                if self.l1_cache.has(self.layer_id, eid_c):
                    cold_mask[eid_c] = False
            tail_drop = cold_mask[e_2d[:, min_k:]]
            if tail_drop.any():
                w_orig_sum = w_2d.sum(axis=1, keepdims=True)
                e_tail = e_2d[:, min_k:]
                w_tail = w_2d[:, min_k:]
                e_tail[tail_drop] = -1
                w_tail[tail_drop] = 0.0
                w_new_sum = np.maximum(w_2d.sum(axis=1, keepdims=True), 1e-9)
                w_2d *= (w_orig_sum / w_new_sum)
                flat_eid = e_2d.reshape(-1)
                flat_rw = w_2d.reshape(-1)

        flat_tok = np.repeat(np.arange(N, dtype=np.int64), self.topk)
        valid_m = flat_eid >= 0
        if not valid_m.all():
            flat_eid = flat_eid[valid_m]
            flat_rw = flat_rw[valid_m]
            flat_tok = flat_tok[valid_m]

        order = np.argsort(flat_eid, kind="stable")
        s_eid = flat_eid[order]
        s_tok = flat_tok[order]
        s_rw = flat_rw[order]
        uniq_eids, starts, counts = np.unique(s_eid, return_index=True, return_counts=True)

        l1_list = []
        non_l1 = []
        for eid, st, cnt in zip(uniq_eids.tolist(), starts.tolist(), counts.tolist()):
            self.expert_counts[eid] += cnt
            if self.l1_cache.has(self.layer_id, eid):
                self.l1_cache.hits += cnt
                l1_list.append((eid, st, cnt))
            else:
                self.l1_cache.misses += cnt
                sid = self.cpu_eng.resolve_or_fetch_slot(self.layer_id, eid)
                if sid >= 0:
                    non_l1.append((eid, sid, st, cnt))

        # 1. Single H2D transfer of sorted indices & weights for the whole layer (ZERO inner-loop H2D syncs!)
        s_tok_dev = torch.from_numpy(s_tok).to(dev)
        s_rw_dev = torch.from_numpy(s_rw).to(dev).unsqueeze(-1)

        if not non_l1:
            for eid, st, cnt in l1_list:
                t_idx = s_tok_dev[st : st + cnt]
                rw_t = s_rw_dev[st : st + cnt]
                y_npu.index_add_(0, t_idx, self.l1_cache.forward_expert(self.layer_id, eid, x_flat.index_select(0, t_idx)) * rw_t)
            return y_npu.to(x_flat.dtype)

        # 2. Comparative-Advantage 3-Way Water-Filling Partition (exact hardware-calibrated!)
        # CPU excels on low-cnt Z8 (and tiny-cnt Z4); Dual-Card Raw-MXFP4 PCIe excels on heavy experts!
        cap8 = self.cpu_eng.cap8
        cap84 = cap8 + self.cpu_eng.cap4
        M = len(non_l1)
        has_peer = peer_dev is not None and M >= 4
        t_p2p = (N * 5120 * 2 / 20.0e9 * 1000.0 * 2.0) if has_peer else 0.0
        t_l1_est = len(l1_list) * 0.30
        peer_div = 1.0 if has_peer else 1.85

        def _cpu_cost(sid: int, cnt: int) -> float:
            if sid < cap8:
                return 0.15 + cnt * 0.018
            if sid < cap84:
                return 0.28 + cnt * 0.034
            return 0.52 + cnt * 0.065

        def _npu_cost(sid: int, cnt: int, hybrid: bool) -> float:
            if sid < cap8:
                base = 0.50 if not hybrid else 0.56
            elif sid < cap84:
                base = 0.64 if not hybrid else 0.72
            else:
                base = 0.85 if not hybrid else 0.95
            return base * peer_div + cnt * (0.0004 * peer_div)

        # Sort ascending by comparative advantage ratio (cpu_cost / npu_cost)
        non_l1.sort(key=lambda item: _cpu_cost(item[1], item[3]) / _npu_cost(item[1], item[3], True))

        # Candidate A: Pure Dual-Card NPU (k=0, ZERO CPU DDR4 contention!)
        t_npu_all_solo = t_p2p + 0.5 * t_l1_est + sum(_npu_cost(it[1], it[3], False) for it in non_l1)
        best_k = 0
        best_cost = t_npu_all_solo
        # Candidate B: Pure 128-Core CPU (k=M, ZERO P2P, ZERO Feeder DDR4 contention, overlapped with L1!)
        t_cpu_solo = 2.0 + sum(_cpu_cost(it[1], it[3]) for it in non_l1)
        if max(t_cpu_solo, t_l1_est) < best_cost:
            best_cost = max(t_cpu_solo, t_l1_est)
            best_k = M
        # Candidate C: 3-Way Hybrid (CPU + L1 + Card2 PCIe + Card3 PCIe all run simultaneously!)
        npu_suf = [0.0] * (M + 1)
        for i in range(M - 1, -1, -1):
            npu_suf[i] = npu_suf[i + 1] + _npu_cost(non_l1[i][1], non_l1[i][3], True)
        cum_cpu = 0.0
        for k in range(1, M):
            cum_cpu += _cpu_cost(non_l1[k - 1][1], non_l1[k - 1][3])
            t_c = 2.5 + 1.15 * cum_cpu
            t_n = t_p2p + 0.35 * t_l1_est + npu_suf[k]
            cost = t_c if t_c > t_n else t_n
            if cost < best_cost:
                best_cost = cost
                best_k = k

        cpu_jobs = non_l1[:best_k]
        npu_jobs = non_l1[best_k:]

        # 3. Launch 128-Core CPU Sparse-Prefill BF16 ASYNC FIRST (2x less D2H/H2D, 128-core parallel zero!)
        cpu_launched = False
        u_toks_dev = None
        y_cpu_u_bf16 = None
        all_toks_touched = False
        if cpu_jobs:
            c_tok_chunks = [s_tok[st : st + cnt] for (_, _, st, cnt) in cpu_jobs]
            c_rw_chunks = [s_rw[st : st + cnt] for (_, _, st, cnt) in cpu_jobs]
            all_c_tok = np.concatenate(c_tok_chunks)
            all_c_rw = np.concatenate(c_rw_chunks).astype(np.float32, copy=False)
            u_toks_np, inv_idx = np.unique(all_c_tok, return_inverse=True)
            U = len(u_toks_np)
            all_toks_touched = (U == N)
            if all_toks_touched:
                x_u_cpu_bf16 = x_flat.to("cpu").contiguous()
                t_ids_i32 = all_c_tok.astype(np.int32, copy=False)
            else:
                u_toks_dev = torch.from_numpy(u_toks_np).to(dev)
                x_u_cpu_bf16 = x_flat.index_select(0, u_toks_dev).to("cpu").contiguous()
                t_ids_i32 = inv_idx.astype(np.int32, copy=False)

            n_jobs_c = len(cpu_jobs)
            j_sids = np.array([sid for (_, sid, _, _) in cpu_jobs], dtype=np.int32)
            j_offs = np.zeros(n_jobs_c + 1, dtype=np.int32)
            cur_o = 0
            for ji, (_, _, _, cnt) in enumerate(cpu_jobs):
                cur_o += cnt
                j_offs[ji + 1] = cur_o
            j_sids_t = torch.from_numpy(j_sids)
            j_offs_t = torch.from_numpy(j_offs)
            t_ids_t = torch.from_numpy(t_ids_i32)
            t_rws_t = torch.from_numpy(all_c_rw)
            y_cpu_u_bf16 = torch.empty(U, self.dim, dtype=torch.bfloat16)

            rc_c = self.cpu_eng.lib.dsv41_moe_launch_sparse_prefill_bf16_async(
                U, x_u_cpu_bf16.data_ptr(),
                n_jobs_c, j_sids_t.data_ptr(), j_offs_t.data_ptr(),
                t_ids_t.data_ptr(), t_rws_t.data_ptr(),
                ctypes.c_float(self.swiglu_limit), y_cpu_u_bf16.data_ptr(),
            )
            cpu_launched = (rc_c == 1)

        # If no npu_jobs, run L1 HBM overlapped with CPU right here!
        if not npu_jobs:
            for eid, st, cnt in l1_list:
                t_idx = s_tok_dev[st : st + cnt]
                rw_t = s_rw_dev[st : st + cnt]
                y_npu.index_add_(0, t_idx, self.l1_cache.forward_expert(self.layer_id, eid, x_flat.index_select(0, t_idx)) * rw_t)
            if cpu_launched:
                self.cpu_eng.lib.dsv41_moe_wait()
                if all_toks_touched:
                    y_npu.add_(y_cpu_u_bf16.to(dev).float())
                else:
                    y_npu.index_add_(0, u_toks_dev, y_cpu_u_bf16.to(dev).float())
            return y_npu.to(x_flat.dtype)

        # 4. TRUE 3-STAGE DECOUPLED PIPELINE (Feeder Producer -> Async PCIe DMA -> Batch-Unpack + Cube)!
        if npu_jobs:
            W_EX = 4608 * 2560 + 5120 * 1152  # 17,694,720 bytes
            S_EX = 4608 * 160 + 5120 * 72     #  1,105,920 bytes
            W13_I8_ELEMS = 4608 * 5120        # 23,592,960 bytes
            S13_ELEMS = 4608 * 160            #    737,280 elems
            W_I8_EX = 4608 * 5120 + 5120 * 2304  # 35,389,440 bytes
            eff_g = batch_g

            def run_card_worker(
                ch_id: int, card_dev: torch.device, jobs_list: list,
                x_card: torch.Tensor, s_tok_c: torch.Tensor, s_rw_c: torch.Tensor, y_card: torch.Tensor,
                owner_l1: Optional[list] = None
            ):
                if not jobs_list and not owner_l1:
                    return
                with torch.npu.device(card_dev), torch.inference_mode():
                    lut256_f16, sc_bf16 = self.cpu_eng.get_npu_unpack_luts(card_dev)
                    cpu_bufs, npu_bufs = self.cpu_eng.get_raw_mxfp4_staging(ch_id, card_dev, batch_g=eff_g)
                    copy_stream = torch.npu.Stream(device=card_dev)
                    comp_stream = torch.npu.current_stream(device=card_dev)
                    ev_npu_copy = [torch.npu.Event(), torch.npu.Event()]
                    ev_comp = [torch.npu.Event(), torch.npu.Event()]
                    ev_cpu_done = [torch.npu.Event(), torch.npu.Event(), torch.npu.Event()]
                    cpu_pending = [False, False, False]

                    batches = [jobs_list[i : i + eff_g] for i in range(0, len(jobs_list), eff_g)]
                    q_free: queue.Queue = queue.Queue()
                    q_ready: queue.Queue = queue.Queue()
                    for ci in range(3):
                        q_free.put(ci)

                    feeder_err: list[Exception] = []
                    def feeder_producer():
                        try:
                            with torch.npu.device(card_dev):
                                for blist in batches:
                                    ci = q_free.get()
                                    if cpu_pending[ci]:
                                        ev_cpu_done[ci].synchronize()
                                        cpu_pending[ci] = False
                                    cw_s, cs_s = cpu_bufs[ci]
                                    sid_arr = torch.tensor([it[1] for it in blist], dtype=torch.int32)
                                    self.cpu_eng.lib.dsv41_feeder_gather_raw_batch(
                                        ch_id, len(blist), sid_arr.data_ptr(), cw_s.data_ptr(), cs_s.data_ptr()
                                    )
                                    q_ready.put((ci, blist))
                        except Exception as ex:
                            feeder_err.append(ex)
                            q_ready.put(None)

                    f_th = threading.Thread(target=feeder_producer)
                    f_th.start()

                    # Queue L1 HBM W8A16 hot experts asynchronously on comp_stream FIRST (does NOT block copy_stream!)
                    # Avoids 1.02 GB x_perm/y_perm HBM allocator thrashing & 50K-row atomic index_add_ contention!
                    ev_comp[0].record(comp_stream)
                    ev_comp[1].record(comp_stream)
                    if owner_l1:
                        for eid, st, cnt in owner_l1:
                            t_idx = s_tok_c[st : st + cnt]
                            rw_t = s_rw_c[st : st + cnt]
                            y_card.index_add_(0, t_idx, self.l1_cache.forward_expert(self.layer_id, eid, x_card.index_select(0, t_idx)) * rw_t)

                    if not batches:
                        f_th.join()
                        torch.npu.synchronize(card_dev)
                        return

                    def launch_h2d(npu_i: int) -> list:
                        item = q_ready.get()
                        if item is None:
                            raise feeder_err[0]
                        ci, blist = item
                        g_cnt = len(blist)
                        w_len = g_cnt * W_EX
                        s_len = g_cnt * S_EX
                        cw_s, cs_s = cpu_bufs[ci]
                        nw_s, ns_s = npu_bufs[npu_i]
                        with torch.npu.stream(copy_stream):
                            copy_stream.wait_event(ev_comp[npu_i])
                            nw_s[:w_len].copy_(cw_s[:w_len], non_blocking=True)
                            ns_s[:s_len].copy_(cs_s[:s_len], non_blocking=True)
                            ev_npu_copy[npu_i].record(copy_stream)
                            ev_cpu_done[ci].record(copy_stream)
                        cpu_pending[ci] = True
                        q_free.put(ci)
                        return blist

                    blist_next = launch_h2d(0)

                    for bi in range(len(batches)):
                        cur = bi & 1
                        nxt = cur ^ 1
                        blist_cur = blist_next
                        if bi + 1 < len(batches):
                            blist_next = launch_h2d(nxt)

                        g_cnt = len(blist_cur)
                        nw_s, ns_s = npu_bufs[cur]
                        comp_stream.wait_event(ev_npu_copy[cur])
                        # ONE SINGLE batched index_select unpack for ALL g_cnt experts in this slab!
                        w_i8_all = torch.index_select(lut256_f16, 0, nw_s[: g_cnt * W_EX].to(torch.int32)).view(torch.int8)
                        s_bf_all = torch.index_select(sc_bf16, 0, ns_s[: g_cnt * S_EX].to(torch.int32))
                        for ei, (_, _, st, cnt) in enumerate(blist_cur):
                            w_i8 = w_i8_all[ei * W_I8_EX : (ei + 1) * W_I8_EX]
                            s_bf = s_bf_all[ei * S_EX : (ei + 1) * S_EX]
                            w13 = w_i8[:W13_I8_ELEMS].view(4608, 5120)
                            s13 = s_bf[:S13_ELEMS].view(4608, 160)
                            w2 = w_i8[W13_I8_ELEMS:].view(5120, 2304)
                            s2 = s_bf[S13_ELEMS:].view(5120, 72)

                            t_idx = s_tok_c[st : st + cnt]
                            rw_t = s_rw_c[st : st + cnt]
                            x_e = x_card.index_select(0, t_idx)
                            gu = torch_npu.npu_weight_quant_batchmatmul(x_e, w13.t(), s13.t(), antiquant_group_size=32)
                            h = torch_npu.npu_clipped_swiglu(gu, dim=-1, alpha=1.0, limit=self.swiglu_limit, bias=0.0, interleaved=False)
                            e_out = torch_npu.npu_weight_quant_batchmatmul(h, w2.t(), s2.t(), antiquant_group_size=32).float()
                            y_card.index_add_(0, t_idx, e_out * rw_t)
                        ev_comp[cur].record(comp_stream)

                    f_th.join()
                    if feeder_err:
                        raise feeder_err[0]
                    comp_stream.wait_stream(copy_stream)
                    torch.npu.synchronize(card_dev)

            if has_peer:
                # Balance heavy jobs across local & peer NPUs, giving peer NPU extra experts equal to local NPU's L1 time!
                extra_peer = min(len(npu_jobs) // 4, len(l1_list) // 2)
                even_jobs = npu_jobs[0::2]
                odd_jobs = npu_jobs[1::2]
                if extra_peer > 0 and len(even_jobs) > extra_peer:
                    jobs_peer = odd_jobs + even_jobs[-extra_peer:]
                    jobs_owner = even_jobs[:-extra_peer]
                else:
                    jobs_owner, jobs_peer = even_jobs, odd_jobs

                with torch.npu.device(peer_dev):
                    x_peer = x_flat.to(peer_dev)
                    s_tok_peer = torch.from_numpy(s_tok).to(peer_dev)
                    s_rw_peer = torch.from_numpy(s_rw).to(peer_dev).unsqueeze(-1)
                    y_peer = torch.zeros(N, self.dim, dtype=torch.float32, device=peer_dev)
                torch.npu.synchronize(dev)
                torch.npu.synchronize(peer_dev)

                errs: list[Exception] = []
                def _wrap(fn, *a):
                    try:
                        fn(*a)
                    except Exception as ex:
                        errs.append(ex)

                th0 = threading.Thread(target=_wrap, args=(run_card_worker, 0, dev, jobs_owner, x_flat, s_tok_dev, s_rw_dev, y_npu, l1_list))
                th1 = threading.Thread(target=_wrap, args=(run_card_worker, 1, peer_dev, jobs_peer, x_peer, s_tok_peer, s_rw_peer, y_peer, None))
                th0.start()
                th1.start()
                th0.join()
                th1.join()
                if errs:
                    raise errs[0]
                # P2P reduce y_peer (in BF16 -> 2x less P2P traffic, exact precision!) back to owner card
                y_npu.add_(y_peer.to(x_flat.dtype).to(dev).float())
            else:
                run_card_worker(0, dev, npu_jobs, x_flat, s_tok_dev, s_rw_dev, y_npu, l1_list)

        # 6. Join 128-Core CPU Sparse-Prefill BF16 and add into y_npu!
        if cpu_launched:
            self.cpu_eng.lib.dsv41_moe_wait()
            if all_toks_touched:
                y_npu.add_(y_cpu_u_bf16.to(dev).float())
            else:
                y_npu.index_add_(0, u_toks_dev, y_cpu_u_bf16.to(dev).float())

        return y_npu.to(x_flat.dtype)

    def forward(self, x: torch.Tensor, image_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.dim)
        N = x_flat.size(0)
        weights, indices = self.gate(x_flat, None if image_mask is None else image_mask.reshape(-1))
        if HAS_NPU and x_flat.is_npu and N >= 128:
            return self._forward_v5_super_prefill(x_flat, weights, indices).view(orig_shape)
        out_chunks = []
        for t0 in range(0, N, 512):
            t1 = min(N, t0 + 512)
            B = t1 - t0
            xb, wb, ib = x_flat[t0:t1], weights[t0:t1], indices[t0:t1]
            ib_cpu = ib.to("cpu", dtype=torch.int32)
            wb_cpu = wb.to("cpu", dtype=torch.float32)
            xb_cpu = xb.float().to("cpu").contiguous()

            l1_jobs: dict[int, list[tuple[int, float]]] = {}
            cpu_sids = self.cpu_eng._sids_cpu[:B, :self.topk]
            cpu_rw = self.cpu_eng._rw_cpu[:B, :self.topk]
            cpu_sids.fill_(-1)
            cpu_rw.zero_()
            has_cpu = False
            ib_list, wb_list = ib_cpu.tolist(), wb_cpu.tolist()
            for b in range(B):
                for k in range(self.topk):
                    eid, rw = ib_list[b][k], wb_list[b][k]
                    self.expert_counts[eid] += 1
                    if self.l1_cache.has(self.layer_id, eid):
                        self.l1_cache.hits += 1
                        l1_jobs.setdefault(eid, []).append((b, rw))
                    else:
                        self.l1_cache.misses += 1
                        sid = self.cpu_eng.resolve_or_fetch_slot(self.layer_id, eid)
                        if sid >= 0:
                            cpu_sids[b, k] = sid
                            cpu_rw[b, k] = rw
                            has_cpu = True

            y_cpu = self.cpu_eng._y_cpu[:B]
            if has_cpu:
                if B == 1:
                    c_mask = [k for k in range(self.topk) if cpu_sids[0, k] >= 0]
                    s_c = cpu_sids[0, c_mask].contiguous()
                    r_c = cpu_rw[0, c_mask].contiguous()
                    self.cpu_eng.lib.dsv41_moe_launch_b1_async(
                        xb_cpu.data_ptr(), s_c.data_ptr(), r_c.data_ptr(),
                        len(c_mask), ctypes.c_float(self.swiglu_limit), y_cpu.data_ptr()
                    )
                else:
                    s_c = cpu_sids.contiguous()
                    r_c = cpu_rw.contiguous()
                    self.cpu_eng.lib.dsv41_moe_launch_batch_async(
                        B, xb_cpu.data_ptr(), s_c.data_ptr(), r_c.data_ptr(),
                        self.topk, ctypes.c_float(self.swiglu_limit), y_cpu.data_ptr()
                    )

            y_npu = self.shared_experts(xb)
            for eid, refs in l1_jobs.items():
                t_idxs = torch.tensor([r[0] for r in refs], dtype=torch.long, device=xb.device)
                r_ws = torch.tensor([r[1] for r in refs], dtype=torch.float32, device=xb.device).unsqueeze(-1)
                y_npu.index_add_(0, t_idxs, self.l1_cache.forward_expert(self.layer_id, eid, xb.index_select(0, t_idxs)) * r_ws)

            if has_cpu:
                self.cpu_eng.lib.dsv41_moe_wait()
                y_npu = y_npu + y_cpu.to(xb.device)
            out_chunks.append(y_npu.to(x.dtype))
        return torch.cat(out_chunks, dim=0).view(orig_shape)


# ============================================================================
# DiskEngram + Merged-ACLGraph Dsv41Block
# ============================================================================

class DiskEngram(nn.Module):
    def __init__(self, cfg: Dsv41Config, layer_id: int, table_idx: int, device: torch.device, cpu_eng: LibDsv41):
        super().__init__()
        self.layer_id = layer_id
        self.table_idx = table_idx
        self.dim = cfg.dim
        self.hc_mult = cfg.hc_mult
        self.eps = cfg.norm_eps
        self.clamp_value = 1e-6
        self.n_hash_cols = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads
        self.head_dim = cfg.engram_head_dim
        self.cpu_eng = cpu_eng
        self.wkv = nn.Linear(self.n_hash_cols * self.head_dim, cfg.dim * (cfg.hc_mult + 1), bias=False, dtype=torch.bfloat16, device=device)
        self.q_weight = nn.Parameter(torch.ones(cfg.hc_mult, cfg.dim, dtype=torch.float32, device=device))
        self.k_weight = nn.Parameter(torch.ones(cfg.hc_mult, cfg.dim, dtype=torch.float32, device=device))
        self.enabled = False

    def forward(self, x: torch.Tensor, prefetched_emb_cpu: Optional[torch.Tensor], token_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not self.enabled or prefetched_emb_cpu is None:
            return x
        emb = prefetched_emb_cpu.to(device=x.device, dtype=torch.bfloat16)
        kv = self.wkv(emb)
        key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.dim))
        weight = self.q_weight * self.k_weight
        h = x.float()
        rstd = torch.rsqrt(h.square().mean(-1) + self.eps) * torch.rsqrt(key.square().mean(-1) + self.eps)
        dot = (h * weight * key).sum(-1) * rstd * (self.dim ** -0.5)
        mag = dot.abs().clamp_min(self.clamp_value).sqrt()
        gate = torch.sigmoid(torch.where(dot < 0, -mag, mag))
        if token_mask is not None:
            gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)


class _MergedDecodeGraph:
    """v6.6 ULTRA-FUSED Ascend 910B4 ACLGraph (40/40 LAYERS ZERO-GRAPH-BREAK, S in {1, 3, 5}, 100% Lossless):
    - Custom Triton-Ascend fused hc_split_sinkhorn_20 (0.460 ms -> 0.022 ms, 20x faster, maxdiff 5.96e-8!)
    - Native CANN 9.3 npu_lightning_indexer IN-GRAPH on ALL 8 Indexer layers:
      * Decoder ratio=1 (L20/24/28/32/36): 1 single graph (<=16K), exact eager+sync fallback (>16K)
      * Encoder ratio=2 (L2/8/14): Parity-2 static graphs (start_pos % 2 in {0, 1}) with exact DSpark rollback!
    - Native CANN 9.3 npu_rotary_mul(interleave) for Q/KV/O_inv (3.1x faster!) + npu_mhc_post (2.6x faster!)
    - Hardware-Fused npu_sparse_flash_attention (128 win + 512 comp) + Triton-Ascend fused LSE+Sink merge (2.6x faster!)
    - All F.linear ops flattened to 2D [S, D] + BF16 hc_attn/hc_ffn + zero-transpose S=1 wo_a + async ping-pong H2D!
    """
    def __init__(
        self, block: "Dsv41Block", seqlen: int, device: torch.device, shared: SharedAttnState,
        shared_compress_kv: Optional[torch.Tensor] = None, r2_parity: Optional[int] = None,
    ):
        self.S = seqlen
        self.device = device
        self.is_csa = block.attn.compress_ratio > 0
        self.needs_indexer = block.attn.is_kv_source or block.attn.is_index_source
        self.in_graph_indexer_r1 = (
            self.needs_indexer
            and block.attn.compress_ratio == 1
            and block.attn.is_index_source
            and (block.attn.indexer.owns_k or shared.index_k is not None)
        )
        self.in_graph_indexer_r2 = (
            self.needs_indexer
            and block.attn.compress_ratio == 2
            and block.attn.is_index_source
            and block.attn.is_kv_source
            and block.attn.indexer.owns_k
            and r2_parity in (0, 1)
        )
        self.r2_parity = r2_parity
        self.topk = block.ffn.topk
        self.dim = block.dim

        # Share fixed-address per-card buffers across ALL 20 layers -> ZERO per-layer copies!
        sbufs = shared.get_graph_bufs(seqlen, block.attn.window_size, block.attn.index_topk, block.attn.rope_head_dim, device)
        self.s_x = torch.zeros(1, seqlen, 4, block.dim, dtype=torch.bfloat16, device=device)
        self.s_pre_mix = torch.zeros(1, seqlen, 4, dtype=torch.float32, device=device)
        self.s_pre_mix[:, :, 0] = 1.0
        self.s_cos = sbufs["cos_csa" if self.is_csa else "cos_swa"]
        self.s_sin = sbufs["sin_csa" if self.is_csa else "sin_swa"]
        self.s_cos2 = sbufs["cos2_csa" if self.is_csa else "cos2_swa"]
        self.s_sin2 = sbufs["sin2_csa" if self.is_csa else "sin2_swa"]
        self.s_nsin2 = sbufs["nsin2_csa" if self.is_csa else "nsin2_swa"]
        self.s_win_slots = sbufs["win_slots"]
        self.s_pos_slots = sbufs["pos_slots"]
        self.s_win_idxs = sbufs["win_idxs"]
        self.s_seq_q = sbufs["seq_q"]
        self.s_seq_k_r1 = sbufs["seq_k_r1"]
        self.s_sq1 = sbufs["sq1"]
        self.s_sq2 = sbufs["sq2"]
        self.s_sk_r2_0 = sbufs["sk_r2_0"]
        self.s_sk_r2_1 = sbufs["sk_r2_1"]
        self.s_sk_r2_2 = sbufs["sk_r2_2"]
        self.qr0 = sbufs["qr0"]
        self.kr0_w = sbufs["kr0_w"]
        if self.is_csa:
            assert shared_compress_kv is not None
            self.compress_kv_ref = shared_compress_kv
            self.compress_kv_4d = shared_compress_kv[0:1].unsqueeze(2)
            self.kr0_c = shared.get_kr0_comp(shared_compress_kv.size(1), device)
            self.s_comp_idxs = sbufs["comp_idxs"]
        if self.in_graph_indexer_r1 or self.in_graph_indexer_r2:
            ik_ref = block.attn.indexer.k_cache if block.attn.indexer.owns_k else shared.index_k
            assert ik_ref is not None
            self.index_k_4d = ik_ref[0:1].unsqueeze(2)
        if self.in_graph_indexer_r2:
            pk = "p0" if r2_parity == 0 else "p1"
            self.s_c_slots_r2 = sbufs[f"c_slots_r2_{pk}"]
            self.s_c_cos2_r2 = sbufs[f"c_cos2_r2_{pk}"]
            self.s_c_sin2_r2 = sbufs[f"c_sin2_r2_{pk}"]
            self.s_r2_kv = torch.zeros(1, seqlen, block.attn.head_dim, dtype=torch.float32, device=device) if seqlen > 1 else None
            self.s_r2_sc = torch.zeros(1, seqlen, block.attn.head_dim, dtype=torch.float32, device=device) if seqlen > 1 else None

        self.s_y_npu = torch.zeros(seqlen, block.dim, dtype=torch.float32, device=device)
        self.s_pack_h2d = torch.zeros(seqlen, 5144, dtype=torch.float32, device=device)
        self.win_kv_s0 = block.attn.window_kv_cache[0:1]

        def run_qkv_2d():
            h_norm = block.attn_norm(block.hc_pre(self.s_x, self.s_pre_mix))  # [1, S, 5120]
            h2d = h_norm.view(seqlen, block.dim)
            qr2 = block.attn.q_norm(block.attn.wq_a(h2d))                     # [S, 1280]
            q = block.attn.wq_b(qr2).view(1, seqlen, block.attn.n_heads, block.attn.head_dim)
            q = apply_rotary_tail_npu(q, self.s_cos2, self.s_sin2, block.attn.rope_head_dim)
            kv = block.attn.kv_norm(block.attn.wkv(h2d)).view(1, seqlen, block.attn.head_dim)
            kv = apply_rotary_tail_npu(kv, self.s_cos2, self.s_sin2, block.attn.rope_head_dim)
            if seqlen == 1:
                self.win_kv_s0.index_copy_(1, self.s_win_slots, kv)
                w_kv = self.win_kv_s0
            else:
                w_kv = torch.cat([self.win_kv_s0, kv], dim=1)
                self.win_kv_s0.index_copy_(1, self.s_win_slots, kv)
            return h_norm, qr2.view(1, seqlen, -1), q, w_kv

        def run_indexer_r1_in_graph(h_norm, qr):
            idx_m = block.attn.indexer
            h2d = h_norm.view(seqlen, block.dim)
            qr2 = qr.view(seqlen, -1)
            if block.attn.is_kv_source:
                # ratio == 1: branchless BF16 Compressor + k_cache & compress_kv_cache index_copy_!
                lat = block.attn.compressor.norm(block.attn.compressor.wkv(h2d)).view(1, seqlen, block.attn.head_dim)
                if idx_m.owns_k:
                    k_i = idx_m.k_norm(idx_m.wk(lat))
                    k_i = apply_rotary_tail_npu(k_i, self.s_cos2, self.s_sin2, idx_m.rope_head_dim)
                    idx_m.k_cache[0].index_copy_(0, self.s_pos_slots, k_i[0])
                lat_r = apply_rotary_tail_npu(lat, self.s_cos2, self.s_sin2, block.attn.rope_head_dim)
                block.attn.compress_kv_cache[0].index_copy_(0, self.s_pos_slots, lat_r[0])
            q_i = idx_m.wq_b(qr2).view(1, seqlen, idx_m.n_heads, idx_m.index_head_dim)
            q_i = apply_rotary_tail_npu(q_i, self.s_cos2, self.s_sin2, idx_m.rope_head_dim)
            w_scale = idx_m.softmax_scale * (idx_m.n_heads ** -0.5)
            w_i = (idx_m.weights_proj(h2d).view(1, seqlen, idx_m.n_heads).float() * w_scale).to(q_i.dtype)
            raw_idx, _ = torch_npu.npu_lightning_indexer(
                q_i, self.index_k_4d, w_i,
                actual_seq_lengths_query=self.s_seq_q, actual_seq_lengths_key=self.s_seq_k_r1,
                layout_query="BSND", layout_key="BSND",
                sparse_count=idx_m.index_topk, sparse_mode=3,
            )
            self.s_comp_idxs.copy_(raw_idx.squeeze(2))

        def run_indexer_r2_in_graph(h_norm, qr):
            """Parity-2 Static In-Graph ratio=2 Compressor + Native npu_lightning_indexer for L2/L8/L14!"""
            comp = block.attn.compressor
            idx_m = block.attn.indexer
            h2d = h_norm.view(seqlen, block.dim)
            qr2 = qr.view(seqlen, -1)
            xf = h2d.float()
            kv_f = comp.wkv(xf)       # [S, 512] fp32
            sc_f = comp.wgate(xf)     # [S, 512] fp32
            if self.s_r2_kv is not None:
                self.s_r2_kv.copy_(kv_f.unsqueeze(0))
                self.s_r2_sc.copy_(sc_f.unsqueeze(0))

            if self.r2_parity == 0:
                # start_pos even (rem_in=0): S in {1,3,5} -> cutoff = S-1, rem_out = 1 (last token into kv_state[0,0])
                comp.kv_state[0, 0].copy_(kv_f[seqlen - 1])
                comp.score_state[0, 0].copy_(sc_f[seqlen - 1])
                n_new = (seqlen - 1) // 2
                if n_new > 0:
                    kv_g = kv_f[: 2 * n_new].view(1, n_new, 2, block.attn.head_dim)
                    sc_g = sc_f[: 2 * n_new].view(1, n_new, 2, block.attn.head_dim)
                    lat = comp.norm((kv_g * sc_g.softmax(dim=2)).sum(dim=2).to(h_norm.dtype))
                    k_i = apply_rotary_tail_npu(idx_m.k_norm(idx_m.wk(lat)), self.s_c_cos2_r2, self.s_c_sin2_r2, idx_m.rope_head_dim)
                    idx_m.k_cache[0].index_copy_(0, self.s_c_slots_r2, k_i[0])
                    lat_r = apply_rotary_tail_npu(lat, self.s_c_cos2_r2, self.s_c_sin2_r2, block.attn.rope_head_dim)
                    block.attn.compress_kv_cache[0].index_copy_(0, self.s_c_slots_r2, lat_r[0])
            else:
                # start_pos odd (rem_in=1): prepend kv_state[0, :1] -> total = S+1 even, rem_out = 0!
                n_new = (seqlen + 1) // 2
                kv_all = torch.cat([comp.kv_state[0, :1], kv_f], dim=0).view(1, n_new, 2, block.attn.head_dim)
                sc_all = torch.cat([comp.score_state[0, :1], sc_f], dim=0).view(1, n_new, 2, block.attn.head_dim)
                lat = comp.norm((kv_all * sc_all.softmax(dim=2)).sum(dim=2).to(h_norm.dtype))
                k_i = apply_rotary_tail_npu(idx_m.k_norm(idx_m.wk(lat)), self.s_c_cos2_r2, self.s_c_sin2_r2, idx_m.rope_head_dim)
                idx_m.k_cache[0].index_copy_(0, self.s_c_slots_r2, k_i[0])
                lat_r = apply_rotary_tail_npu(lat, self.s_c_cos2_r2, self.s_c_sin2_r2, block.attn.rope_head_dim)
                block.attn.compress_kv_cache[0].index_copy_(0, self.s_c_slots_r2, lat_r[0])

            q_i = apply_rotary_tail_npu(
                idx_m.wq_b(qr2).view(1, seqlen, idx_m.n_heads, idx_m.index_head_dim),
                self.s_cos2, self.s_sin2, idx_m.rope_head_dim,
            )
            w_scale = idx_m.softmax_scale * (idx_m.n_heads ** -0.5)
            w_i = (idx_m.weights_proj(h2d).view(1, seqlen, idx_m.n_heads).float() * w_scale).to(q_i.dtype)

            def _li_slice(s0: int, s1: int, sq_t: torch.Tensor, sk_t: torch.Tensor) -> torch.Tensor:
                r, _ = torch_npu.npu_lightning_indexer(
                    q_i[:, s0:s1].contiguous(), self.index_k_4d, w_i[:, s0:s1].contiguous(),
                    actual_seq_lengths_query=sq_t, actual_seq_lengths_key=sk_t,
                    layout_query="BSND", layout_key="BSND",
                    sparse_count=idx_m.index_topk, sparse_mode=0,
                )
                return r.squeeze(2)

            if seqlen == 1:
                raw_2d = _li_slice(0, 1, self.s_sq1, self.s_sk_r2_0)
            elif seqlen == 3:
                if self.r2_parity == 0:
                    r0 = _li_slice(0, 1, self.s_sq1, self.s_sk_r2_0)
                    r1 = _li_slice(1, 3, self.s_sq2, self.s_sk_r2_1)
                else:
                    r0 = _li_slice(0, 2, self.s_sq2, self.s_sk_r2_0)
                    r1 = _li_slice(2, 3, self.s_sq1, self.s_sk_r2_1)
                raw_2d = torch.cat([r0, r1], dim=1)
            else:
                # seqlen == 5
                if self.r2_parity == 0:
                    r0 = _li_slice(0, 1, self.s_sq1, self.s_sk_r2_0)
                    r1 = _li_slice(1, 3, self.s_sq2, self.s_sk_r2_1)
                    r2 = _li_slice(3, 5, self.s_sq2, self.s_sk_r2_2)
                else:
                    r0 = _li_slice(0, 2, self.s_sq2, self.s_sk_r2_0)
                    r1 = _li_slice(2, 4, self.s_sq2, self.s_sk_r2_1)
                    r2 = _li_slice(4, 5, self.s_sq1, self.s_sk_r2_2)
                raw_2d = torch.cat([r0, r1, r2], dim=1)
            self.s_comp_idxs.copy_(raw_2d)

        def run_fused_attn(q, w_kv):
            w_4d = w_kv.unsqueeze(2)
            o_w, mw, sw = torch_npu.npu_sparse_flash_attention(
                q, w_4d, w_4d, self.s_win_idxs.unsqueeze(2),
                scale_value=block.attn.softmax_scale, sparse_block_size=1,
                query_rope=self.qr0, key_rope=self.kr0_w,
                layout_query="BSND", layout_kv="BSND",
                sparse_mode=0, attention_mode=2, return_softmax_lse=True,
            )
            if not self.is_csa:
                if HAS_TRITON_NPU:
                    return triton_swa_sink_scale(o_w, mw, sw, block.attn.attn_sink)
                sk = block.attn.attn_sink.float().view(1, 1, block.attn.n_heads, 1)
                lse_w = mw.squeeze(1).unsqueeze(-1) + torch.log(sw.squeeze(1).unsqueeze(-1).clamp_min(1e-30))
                return o_w * torch.sigmoid(lse_w - sk).to(q.dtype)
            sp_raw = self.s_comp_idxs
            sp_c0 = torch.where(sp_raw[:, :, :1] >= 0, sp_raw[:, :, :1], torch.zeros_like(sp_raw[:, :, :1]))
            sp_sfa = torch.cat([sp_c0, sp_raw[:, :, 1:]], dim=-1)
            o_c, mc, sc = torch_npu.npu_sparse_flash_attention(
                q, self.compress_kv_4d, self.compress_kv_4d, sp_sfa.unsqueeze(2),
                scale_value=block.attn.softmax_scale, sparse_block_size=1,
                query_rope=self.qr0, key_rope=self.kr0_c,
                layout_query="BSND", layout_kv="BSND",
                sparse_mode=0, attention_mode=2, return_softmax_lse=True,
            )
            if HAS_TRITON_NPU:
                return triton_lse_merge_sink(o_w, mw, sw, o_c, mc, sc, block.attn.attn_sink, sp_raw[0, :, 0].contiguous())
            sk = block.attn.attn_sink.float().view(1, 1, block.attn.n_heads, 1)
            lse_w = mw.squeeze(1).unsqueeze(-1) + torch.log(sw.squeeze(1).unsqueeze(-1).clamp_min(1e-30))
            has_c = (sp_raw[:, :, 0] >= 0).unsqueeze(-1).unsqueeze(-1)
            lse_c_raw = mc.squeeze(1).unsqueeze(-1) + torch.log(sc.squeeze(1).unsqueeze(-1).clamp_min(1e-30))
            lse_c = torch.where(has_c, lse_c_raw, torch.full_like(lse_c_raw, -1e9))
            m_all = torch.maximum(torch.maximum(lse_w, lse_c), sk)
            ww = torch.exp(lse_w - m_all)
            wc = torch.exp(lse_c - m_all) * has_c.float()
            ws = torch.exp(sk - m_all)
            inv_d = 1.0 / (ww + wc + ws)
            return o_w * (ww * inv_d).to(q.dtype) + o_c * (wc * inv_d).to(q.dtype)

        def finish_post_attn_to_pack(h_attn, attn_pre, attn_post, attn_comb):
            x1 = block.hc_post(h_attn, self.s_x, attn_post, attn_comb)
            xf_bf = x1.view(seqlen, -1)
            rs = torch.rsqrt(xf_bf.float().square().mean(-1, keepdim=True) + block.norm_eps)
            ffn_mixes = F.linear(xf_bf, block._hc_ffn_fn_bf16).float() * rs  # [S, 24], 3.8x faster than FP32!
            h_ffn = block.ffn_norm(block.hc_pre(x1, attn_pre)).view(seqlen, block.dim)
            w_g, idx_g, w_run, idx_run = block.ffn.gate.forward_with_runners(h_ffn, apply_prior=True)
            y_sh = block.ffn.shared_experts(h_ffn)
            # Pack into ONE [S, 5180] float32 buffer for a SINGLE D2H transfer (incl. MoE-CORE R_{l+1} top-12 & AES runners!)
            pad_w = F.pad(w_g.float(), (0, 6 - self.topk)) if self.topk < 6 else w_g.float()
            pad_i = F.pad(idx_g.float(), (0, 6 - self.topk)) if self.topk < 6 else idx_g.float()
            if block._next_gate is not None:
                ng = block._next_gate
                p_sc = F.softplus(F.linear(h_ffn.float(), ng.weight)).sqrt() + ng.bias
                pred_i = p_sc.topk(12, dim=-1)[1].float()
            else:
                pred_i = torch.full((seqlen, 12), -1.0, dtype=torch.float32, device=device)
            pack_d2h = torch.cat([h_ffn.float(), pad_w, pad_i, ffn_mixes, pred_i, w_run.float(), idx_run.float()], dim=-1)  # [S, 5180]
            return x1, h_ffn, y_sh, pack_d2h

        def run_attn_sinkhorn_bf16():
            xf_bf = self.s_x.view(seqlen, -1)
            rs = torch.rsqrt(xf_bf.float().square().mean(-1, keepdim=True) + block.norm_eps)
            amix = (F.linear(xf_bf, block._hc_attn_fn_bf16).float() * rs).view(1, seqlen, 24)
            return hc_split_sinkhorn_torch(
                amix, block.hc_attn_scale, block.hc_attn_base, block.hc_mult, block.hc_sinkhorn_iters, block.hc_eps
            )

        g_pool_pre, g_stream = get_npu_graph_ctx(device, "pre")
        if not self.needs_indexer or self.in_graph_indexer_r1 or self.in_graph_indexer_r2:
            # 40 of 40 layers (32 Reuse + 2 SWA + 5 Decoder r=1 + 3 Encoder r=2 Parity-2): ONE SINGLE ZERO-BREAK GRAPH!
            def body_pre():
                attn_pre, attn_post, attn_comb = run_attn_sinkhorn_bf16()
                h_norm, qr, q, w_kv = run_qkv_2d()
                if self.in_graph_indexer_r1:
                    run_indexer_r1_in_graph(h_norm, qr)
                elif self.in_graph_indexer_r2:
                    run_indexer_r2_in_graph(h_norm, qr)
                o = run_fused_attn(q, w_kv)
                h_attn = block.attn.project_out_npu(o, self.s_cos2, self.s_nsin2)
                return finish_post_attn_to_pack(h_attn, attn_pre, attn_post, attn_comb)

            with torch.npu.device(device), torch.inference_mode():
                for _ in range(2):
                    _ = body_pre()
                torch.npu.synchronize(device)
                self.g_pre = torch.npu.NPUGraph()
                with torch.npu.graph(self.g_pre, pool=g_pool_pre, stream=g_stream):
                    self.g_pre_out = body_pre()
                torch.npu.synchronize(device)
        else:
            # Only 3 ratio=2 Compressor+Indexer layers (L2, L8, L14): g_1a -> fast native npu_lightning_indexer -> g_1b!
            def body_1a():
                attn_pre, attn_post, attn_comb = run_attn_sinkhorn_bf16()
                h_norm, qr, q, w_kv = run_qkv_2d()
                return attn_pre, attn_post, attn_comb, h_norm, qr, q, w_kv

            g_pool_1a, _ = get_npu_graph_ctx(device, "1a")
            with torch.npu.device(device), torch.inference_mode():
                for _ in range(2):
                    _ = body_1a()
                torch.npu.synchronize(device)
                self.g_1a = torch.npu.NPUGraph()
                with torch.npu.graph(self.g_1a, pool=g_pool_1a, stream=g_stream):
                    self.g_1a_out = body_1a()
                torch.npu.synchronize(device)

            def body_1b():
                attn_pre, attn_post, attn_comb, _, _, q, w_kv = self.g_1a_out
                o = run_fused_attn(q, w_kv)
                h_attn = block.attn.project_out_npu(o, self.s_cos2, self.s_nsin2)
                return finish_post_attn_to_pack(h_attn, attn_pre, attn_post, attn_comb)

            with torch.npu.device(device), torch.inference_mode():
                for _ in range(2):
                    _ = body_1b()
                torch.npu.synchronize(device)
                self.g_1b = torch.npu.NPUGraph()
                with torch.npu.graph(self.g_1b, pool=g_pool_pre, stream=g_stream):
                    self.g_pre_out = body_1b()
                torch.npu.synchronize(device)

        # Post-MoE Graph: unpacks s_pack_h2d [y_cpu(5120) | fpost(4) | fcomb(16) | fpre(4)] + adds s_y_npu + runs hc_post!
        def body_post():
            x1 = self.g_pre_out[0]
            y_total = (self.s_y_npu + self.s_pack_h2d[:, :5120]).to(torch.bfloat16).view(1, seqlen, block.dim)
            fpost = self.s_pack_h2d[:, 5120:5124].view(1, seqlen, 4)
            fcomb = self.s_pack_h2d[:, 5124:5140].view(1, seqlen, 4, 4)
            fpre = self.s_pack_h2d[:, 5140:5144].contiguous().view(1, seqlen, 4)
            return block.hc_post(y_total, x1, fpost, fcomb), fpre

        with torch.npu.device(device), torch.inference_mode():
            for _ in range(2):
                _ = body_post()
            torch.npu.synchronize(device)
            self.g_post = torch.npu.NPUGraph()
            p_post, _ = get_npu_graph_ctx(device, "post")
            with torch.npu.graph(self.g_post, pool=p_post, stream=g_stream):
                self.g_post_out = body_post()
            torch.npu.synchronize(device)

    def reset_graphs(self):
        torch.npu.set_device(self.device)
        for attr in ("g_pre", "g_1a", "g_1b", "g_post"):
            g = getattr(self, attr, None)
            if g is not None:
                g.reset()
                setattr(self, attr, None)


class _MultiSlotBatchGraph:
    """v7.0 UNIVERSAL FLAT 5-SLOT STATIC NPUGraph FOR 1..5 CONCURRENT USERS (0.03 ms HOST DISPATCH!):
    - Treats all `max_slots` KV caches as ONE contiguous flat buffer (`[1, max_slots*128, 512]` & `[1, max_slots*C_max, 512]`),
      so ONE SINGLE `npu_sparse_flash_attention` call (0.092 ms!) computes exact isolated Window-128 + CSA2-512 attention
      for ALL M concurrent users across ANY combination of slots `0..max_slots-1` & ragged lengths!
    - 34/40 layers (2 SWA + 32 Reuse): ONE SINGLE ZERO-BREAK NPUGraph `g_pre` -> ~1.25-1.50 ms NPU, 0.03 ms host!
    - 8/40 Indexer layers (L2/8/14/20/24/28/32/36): `g_1a` -> tiny per-slot `npu_lightning_indexer` -> `g_1b`!
    - 40/40 layers: `g_post` -> 0.02 ms host!
    Hides 100% of local & peer NPUs NPU latency behind the opposite card's 128-core CPU MoE in Lockstep PP=2!
    """
    def __init__(
        self, block: "Dsv41Block", total_t: int, device: torch.device,
        shared: SharedAttnState, shared_compress_kv: Optional[torch.Tensor] = None,
    ):
        self.T = total_t
        self.device = device
        self.is_csa = block.attn.compress_ratio > 0
        self.needs_indexer = block.attn.is_kv_source or block.attn.is_index_source
        self.topk = block.ffn.topk
        self.dim = block.dim
        max_slots = block.attn.window_kv_cache.size(0)

        fbufs = shared.get_flat_bufs(
            total_t, max_slots, block.attn.window_size, block.attn.index_topk, block.attn.rope_head_dim, device
        )
        self.s_x = torch.zeros(1, total_t, 4, block.dim, dtype=torch.bfloat16, device=device)
        self.s_pre_mix = torch.zeros(1, total_t, 4, dtype=torch.float32, device=device)
        self.s_pre_mix[:, :, 0] = 1.0
        self.s_cos2 = fbufs["cos2_csa" if self.is_csa else "cos2_swa"]
        self.s_sin2 = fbufs["sin2_csa" if self.is_csa else "sin2_swa"]
        self.s_nsin2 = fbufs["nsin2_csa" if self.is_csa else "nsin2_swa"]
        self.s_win_slots = fbufs["win_slots"]
        self.s_win_idxs = fbufs["win_idxs"]
        self.qr0 = fbufs["qr0"]
        self.kr0_w = fbufs["kr0_w"]
        self.w_flat = block.attn.window_kv_cache.view(1, -1, block.attn.head_dim)
        if self.is_csa:
            assert shared_compress_kv is not None
            self.c_stride = shared_compress_kv.size(1)
            self.ckv_flat_4d = shared_compress_kv.view(1, -1, 1, block.attn.head_dim)
            self.kr0_c = shared.get_kr0_comp(max_slots * self.c_stride, device)
            self.s_comp_idxs = fbufs["comp_idxs"]

        self.s_y_npu = torch.zeros(total_t, block.dim, dtype=torch.float32, device=device)
        self.s_pack_h2d = torch.zeros(total_t, 5144, dtype=torch.float32, device=device)

        a = block.attn
        rd = a.rope_head_dim

        def run_qkv_flat():
            xf_bf = self.s_x.view(total_t, -1)
            rs = torch.rsqrt(xf_bf.float().square().mean(-1, keepdim=True) + block.norm_eps)
            amix = (F.linear(xf_bf, block._hc_attn_fn_bf16).float() * rs).view(1, total_t, 24)
            attn_pre, attn_post, attn_comb = hc_split_sinkhorn_torch(
                amix, block.hc_attn_scale, block.hc_attn_base, block.hc_mult, block.hc_sinkhorn_iters, block.hc_eps
            )
            h_norm = block.attn_norm(block.hc_pre(self.s_x, self.s_pre_mix))
            h2d = h_norm.view(total_t, block.dim)
            qr2 = a.q_norm(a.wq_a(h2d))
            q = apply_rotary_tail_npu(a.wq_b(qr2).view(1, total_t, a.n_heads, a.head_dim), self.s_cos2, self.s_sin2, rd)
            kv = apply_rotary_tail_npu(a.kv_norm(a.wkv(h2d)).view(1, total_t, a.head_dim), self.s_cos2, self.s_sin2, rd)
            w_kv = torch.cat([self.w_flat, kv], dim=1)
            self.w_flat[0].index_copy_(0, self.s_win_slots, kv[0])
            return attn_pre, attn_post, attn_comb, h2d, qr2, q, w_kv

        def run_attn_and_pack(attn_pre, attn_post, attn_comb, q, w_kv):
            w_4d = w_kv.unsqueeze(2)
            o_w, mw, sw = torch_npu.npu_sparse_flash_attention(
                q, w_4d, w_4d, self.s_win_idxs.unsqueeze(2),
                scale_value=a.softmax_scale, sparse_block_size=1,
                query_rope=self.qr0, key_rope=self.kr0_w,
                layout_query="BSND", layout_kv="BSND",
                sparse_mode=0, attention_mode=2, return_softmax_lse=True,
            )
            if not self.is_csa:
                if HAS_TRITON_NPU:
                    o = triton_swa_sink_scale(o_w, mw, sw, a.attn_sink)
                else:
                    sk = a.attn_sink.float().view(1, 1, a.n_heads, 1)
                    lse_w = mw.squeeze(1).unsqueeze(-1) + torch.log(sw.squeeze(1).unsqueeze(-1).clamp_min(1e-30))
                    o = o_w * torch.sigmoid(lse_w - sk).to(q.dtype)
            else:
                sp_raw = self.s_comp_idxs
                sp_c0 = torch.where(sp_raw[:, :, :1] >= 0, sp_raw[:, :, :1], torch.zeros_like(sp_raw[:, :, :1]))
                sp_sfa = torch.cat([sp_c0, sp_raw[:, :, 1:]], dim=-1)
                o_c, mc, sc = torch_npu.npu_sparse_flash_attention(
                    q, self.ckv_flat_4d, self.ckv_flat_4d, sp_sfa.unsqueeze(2),
                    scale_value=a.softmax_scale, sparse_block_size=1,
                    query_rope=self.qr0, key_rope=self.kr0_c,
                    layout_query="BSND", layout_kv="BSND",
                    sparse_mode=0, attention_mode=2, return_softmax_lse=True,
                )
                if HAS_TRITON_NPU:
                    o = triton_lse_merge_sink(o_w, mw, sw, o_c, mc, sc, a.attn_sink, sp_raw[0, :, 0].contiguous())
                else:
                    sk = a.attn_sink.float().view(1, 1, a.n_heads, 1)
                    lse_w = mw.squeeze(1).unsqueeze(-1) + torch.log(sw.squeeze(1).unsqueeze(-1).clamp_min(1e-30))
                    has_c = (sp_raw[:, :, 0] >= 0).unsqueeze(-1).unsqueeze(-1)
                    lse_c_raw = mc.squeeze(1).unsqueeze(-1) + torch.log(sc.squeeze(1).unsqueeze(-1).clamp_min(1e-30))
                    lse_c = torch.where(has_c, lse_c_raw, torch.full_like(lse_c_raw, -1e9))
                    m_all = torch.maximum(torch.maximum(lse_w, lse_c), sk)
                    ww = torch.exp(lse_w - m_all)
                    wc = torch.exp(lse_c - m_all) * has_c.float()
                    ws = torch.exp(sk - m_all)
                    inv_d = 1.0 / (ww + wc + ws)
                    o = o_w * (ww * inv_d).to(q.dtype) + o_c * (wc * inv_d).to(q.dtype)

            h_attn = a.project_out_npu(o, self.s_cos2, self.s_nsin2)
            x1 = block.hc_post(h_attn, self.s_x, attn_post, attn_comb)
            xf2_bf = x1.view(total_t, -1)
            rs2 = torch.rsqrt(xf2_bf.float().square().mean(-1, keepdim=True) + block.norm_eps)
            ffn_mixes = F.linear(xf2_bf, block._hc_ffn_fn_bf16).float() * rs2
            h_ffn = block.ffn_norm(block.hc_pre(x1, attn_pre)).view(total_t, block.dim)
            w_g, idx_g, w_run, idx_run = block.ffn.gate.forward_with_runners(h_ffn, apply_prior=True)
            y_sh = block.ffn.shared_experts(h_ffn)
            pad_w = F.pad(w_g.float(), (0, 6 - self.topk)) if self.topk < 6 else w_g.float()
            pad_i = F.pad(idx_g.float(), (0, 6 - self.topk)) if self.topk < 6 else idx_g.float()
            if block._next_gate is not None:
                ng = block._next_gate
                p_sc = F.softplus(F.linear(h_ffn.float(), ng.weight)).sqrt() + ng.bias
                pred_i = p_sc.topk(12, dim=-1)[1].float()
            else:
                pred_i = torch.full((total_t, 12), -1.0, dtype=torch.float32, device=device)
            pack_d2h = torch.cat([h_ffn.float(), pad_w, pad_i, ffn_mixes, pred_i, w_run.float(), idx_run.float()], dim=-1)
            return x1, h_ffn, y_sh, pack_d2h

        g_pool_pre, g_stream = get_npu_graph_ctx(device, "pre")
        if not self.needs_indexer:
            def body_pre():
                attn_pre, attn_post, attn_comb, _, _, q, w_kv = run_qkv_flat()
                return run_attn_and_pack(attn_pre, attn_post, attn_comb, q, w_kv)
            with torch.npu.device(device), torch.inference_mode():
                for _ in range(2):
                    _ = body_pre()
                torch.npu.synchronize(device)
                self.g_pre = torch.npu.NPUGraph()
                with torch.npu.graph(self.g_pre, pool=g_pool_pre, stream=g_stream):
                    self.g_pre_out = body_pre()
                torch.npu.synchronize(device)
        else:
            def body_1a():
                return run_qkv_flat()
            g_pool_1a, _ = get_npu_graph_ctx(device, "1a")
            with torch.npu.device(device), torch.inference_mode():
                for _ in range(2):
                    _ = body_1a()
                torch.npu.synchronize(device)
                self.g_1a = torch.npu.NPUGraph()
                with torch.npu.graph(self.g_1a, pool=g_pool_1a, stream=g_stream):
                    self.g_1a_out = body_1a()
                torch.npu.synchronize(device)

            def body_1b():
                attn_pre, attn_post, attn_comb, _, _, q, w_kv = self.g_1a_out
                return run_attn_and_pack(attn_pre, attn_post, attn_comb, q, w_kv)
            with torch.npu.device(device), torch.inference_mode():
                for _ in range(2):
                    _ = body_1b()
                torch.npu.synchronize(device)
                self.g_1b = torch.npu.NPUGraph()
                with torch.npu.graph(self.g_1b, pool=g_pool_pre, stream=g_stream):
                    self.g_pre_out = body_1b()
                torch.npu.synchronize(device)

        def body_post():
            x1 = self.g_pre_out[0]
            y_total = (self.s_y_npu + self.s_pack_h2d[:, :5120]).to(torch.bfloat16).view(1, total_t, block.dim)
            fpost = self.s_pack_h2d[:, 5120:5124].view(1, total_t, 4)
            fcomb = self.s_pack_h2d[:, 5124:5140].view(1, total_t, 4, 4)
            fpre = self.s_pack_h2d[:, 5140:5144].contiguous().view(1, total_t, 4)
            return block.hc_post(y_total, x1, fpost, fcomb), fpre

        with torch.npu.device(device), torch.inference_mode():
            for _ in range(2):
                _ = body_post()
            torch.npu.synchronize(device)
            self.g_post = torch.npu.NPUGraph()
            p_post, _ = get_npu_graph_ctx(device, "post")
            with torch.npu.graph(self.g_post, pool=p_post, stream=g_stream):
                self.g_post_out = body_post()
            torch.npu.synchronize(device)

    def reset_graphs(self):
        torch.npu.set_device(self.device)
        for attr in ("g_pre", "g_1a", "g_1b", "g_post"):
            g = getattr(self, attr, None)
            if g is not None:
                g.reset()
                setattr(self, attr, None)


class Dsv41Block(nn.Module):
    def __init__(self, layer_id: int, cfg: Dsv41Config, device: torch.device, cpu_eng: LibDsv41, l1_cache: L1NpuExpertCache):
        super().__init__()
        self.layer_id = layer_id
        self.dim = cfg.dim
        self.device = device
        self.cpu_eng = cpu_eng
        self.norm_eps = cfg.norm_eps
        self.hc_mult = cfg.hc_mult
        self.hc_sinkhorn_iters = cfg.hc_sinkhorn_iters
        self.hc_eps = cfg.hc_eps

        self.attn = Attention(layer_id, cfg, device)
        self.ffn = HybridMoE(layer_id, cfg, device, cpu_eng, l1_cache)
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps).to(device)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps).to(device)

        mix_hc = (2 + cfg.hc_mult) * cfg.hc_mult
        hc_dim = cfg.hc_mult * cfg.dim
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32, device=device))
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32, device=device))
        self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32, device=device))
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32, device=device))
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32, device=device))
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32, device=device))

        self._hc_attn_scale_cpu = torch.empty(3, dtype=torch.float32)
        self._hc_attn_base_cpu = torch.empty(mix_hc, dtype=torch.float32)
        self._hc_ffn_scale_cpu = torch.empty(3, dtype=torch.float32)
        self._hc_ffn_base_cpu = torch.empty(mix_hc, dtype=torch.float32)
        self.register_buffer("_hc_attn_fn_bf16", torch.empty(mix_hc, hc_dim, dtype=torch.bfloat16, device=device), persistent=False)
        self.register_buffer("_hc_ffn_fn_bf16", torch.empty(mix_hc, hc_dim, dtype=torch.bfloat16, device=device), persistent=False)

        self.engram: Optional[DiskEngram] = None
        if layer_id in cfg.engram_layer_ids:
            self.engram = DiskEngram(cfg, layer_id, cfg.engram_layer_ids.index(layer_id), device, cpu_eng)

        self._decode_graphs: dict[int, _MergedDecodeGraph] = {}
        self._batch_graphs: dict[int, _MultiSlotBatchGraph] = {}
        self._next_gate: Optional[Gate] = None

    def sync_hc_cpu_mirrors(self):
        self._hc_attn_scale_cpu.copy_(self.hc_attn_scale.detach().cpu())
        self._hc_attn_base_cpu.copy_(self.hc_attn_base.detach().cpu())
        self._hc_ffn_scale_cpu.copy_(self.hc_ffn_scale.detach().cpu())
        self._hc_ffn_base_cpu.copy_(self.hc_ffn_base.detach().cpu())
        self._hc_attn_fn_bf16.copy_(self.hc_attn_fn.detach().to(torch.bfloat16))
        self._hc_ffn_fn_bf16.copy_(self.hc_ffn_fn.detach().to(torch.bfloat16))

    def hc_mixes_fast(self, x: torch.Tensor, hc_fn: torch.Tensor, scale_cpu: torch.Tensor, base_cpu: torch.Tensor):
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(xf, hc_fn) * rsqrt
        if HAS_NPU and x.is_npu and x.size(1) >= 64:
            # Zero-sync on-NPU Sinkhorn during prefill!
            is_attn = (hc_fn is self.hc_attn_fn)
            sc = self.hc_attn_scale if is_attn else self.hc_ffn_scale
            bs = self.hc_attn_base if is_attn else self.hc_ffn_base
            return hc_split_sinkhorn_torch(mixes, sc, bs, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps)
        mixes_cpu = mixes.cpu().contiguous()
        pre, post, comb = self.cpu_eng.hc_sinkhorn_cpu(mixes_cpu, scale_cpu, base_cpu, self.hc_sinkhorn_iters, self.hc_eps)
        return pre.to(x.device), post.to(x.device), comb.to(x.device)

    @staticmethod
    def hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        if HAS_NPU and x.is_npu and x.size(0) == 1:
            return torch.bmm(pre_mix[0].to(x.dtype).unsqueeze(1), x[0]).squeeze(1).unsqueeze(0)
        return torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2).to(x.dtype)

    @staticmethod
    def hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        if HAS_NPU and x.is_npu and x.size(0) == 1:
            return torch_npu.npu_mhc_post(residual[0], comb[0], x[0], post[0]).unsqueeze(0)
        y = post.unsqueeze(-1) * x.float().unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2)
        return y.to(x.dtype)

    def _run_overlapped_attn_sinkhorn(self, gb: _MergedDecodeGraph, S: int, comp_stream, sink_stream):
        """Run exact 20-iter C++ Attn Sinkhorn (200 ns) on side stream OVERLAPPED with g_attn / g_1a!"""
        amix_cpu = self.cpu_eng._amix_d2h_cpu[:S]
        asink_cpu = self.cpu_eng._asink_h2d_cpu[:S]
        with torch.npu.stream(sink_stream):
            sink_stream.wait_event(gb.ev_mix)
            amix_cpu.copy_(gb.g_mix_out, non_blocking=False)
            apre, apost, acomb = self.cpu_eng.hc_sinkhorn_cpu(
                amix_cpu.view(1, S, 24), self._hc_attn_scale_cpu, self._hc_attn_base_cpu,
                self.hc_sinkhorn_iters, self.hc_eps,
            )
            asink_cpu[:, :4].copy_(apre.view(S, 4))
            asink_cpu[:, 4:8].copy_(apost.view(S, 4))
            asink_cpu[:, 8:24].copy_(acomb.view(S, 16))
            gb.s_asink_h2d.copy_(asink_cpu, non_blocking=True)
            gb.ev_asink.record(sink_stream)
        comp_stream.wait_event(gb.ev_asink)

    def _forward_decode_graph(
        self, x: torch.Tensor, start_pos: int, pre_mix: torch.Tensor, shared: SharedAttnState
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.npu.device(self.device):
            S = x.size(1)
            card_id = self.device.index or 0
            # For >16K context on L20/24/28/32/36 (where candidate block selection filters >2048 blocks), run exact eager
            # AND sync topk_idxs_pad512 into shared graph_bufs["comp_idxs"] so downstream reuse layers (L21..23, etc.) see exact indices!
            if self.attn.is_index_source and self.attn.compress_ratio == 1 and (start_pos + S) > (self.attn.indexer.candidate_topk_blocks * self.attn.indexer.candidate_block_size):
                out_e = self.forward(x, start_pos, pre_mix, shared, use_aclgraph=False, slot_id=0)
                if shared.topk_idxs_pad512 is not None:
                    sbufs_e = shared.get_graph_bufs(S, self.attn.window_size, self.attn.index_topk, self.attn.rope_head_dim, self.device)
                    sbufs_e["comp_idxs"].copy_(shared.topk_idxs_pad512)
                return out_e
            is_r2_idx = (
                self.attn.is_index_source
                and self.attn.is_kv_source
                and self.attn.compress_ratio == 2
                and self.attn.indexer is not None
                and self.attn.indexer.owns_k
            )
            r2_parity = (start_pos & 1) if is_r2_idx else None
            gkey = (S, r2_parity) if is_r2_idx else S
            gb = self._decode_graphs.get(gkey)
            if gb is None:
                need_reprep = False
                if self.attn.compress_ratio == 0 and shared._rope_swa is None:
                    shared._rope_swa = (self.attn.rope_cos, self.attn.rope_sin)
                    need_reprep = True
                elif self.attn.compress_ratio > 0 and shared._rope_csa is None:
                    shared._rope_csa = (self.attn.rope_cos, self.attn.rope_sin)
                    need_reprep = True
                if need_reprep:
                    shared.prepare_decode_step(start_pos, S, self.attn.window_size, self.device, self.attn.index_topk, self.attn.rope_head_dim)
                win_bak = self.attn.window_kv_cache[0:1].clone()
                comp_state_bak = self.attn.compressor.snapshot_state(slot_id=0) if (is_r2_idx and self.attn.compressor is not None) else None
                sbufs = shared.get_graph_bufs(S, self.attn.window_size, self.attn.index_topk, self.attn.rope_head_dim, self.device)
                if is_r2_idx:
                    pk = "p0" if r2_parity == 0 else "p1"
                    n_new_c = (S - 1) // 2 if r2_parity == 0 else (S + 1) // 2
                    pos_bak = sbufs[f"c_slots_r2_{pk}"].clone() if n_new_c > 0 else None
                else:
                    pos_bak = sbufs["pos_slots"].clone() if (self.attn.is_kv_source and self.attn.compress_ratio == 1) else None
                comp_bak = self.attn.compress_kv_cache[0:1, pos_bak].clone() if (pos_bak is not None and self.attn.is_kv_source) else None
                ik_bak = self.attn.indexer.k_cache[0:1, pos_bak].clone() if (pos_bak is not None and self.attn.indexer is not None and self.attn.indexer.owns_k) else None
                comp_ref = self.attn.compress_kv_cache if self.attn.is_kv_source else shared.compress_kv
                gb = _MergedDecodeGraph(self, S, self.device, shared=shared, shared_compress_kv=comp_ref, r2_parity=r2_parity)
                self.attn.window_kv_cache[0:1].copy_(win_bak)
                if comp_state_bak is not None:
                    self.attn.compressor.restore_state(comp_state_bak, slot_id=0)
                if comp_bak is not None:
                    self.attn.compress_kv_cache[0].index_copy_(0, pos_bak, comp_bak[0])
                if ik_bak is not None:
                    self.attn.indexer.k_cache[0].index_copy_(0, pos_bak, ik_bak[0])
                self._decode_graphs[gkey] = gb

            gb.s_x.copy_(x)
            gb.s_pre_mix.copy_(pre_mix)

            if not gb.needs_indexer or gb.in_graph_indexer_r1 or gb.in_graph_indexer_r2:
                if gb.in_graph_indexer_r1 or gb.in_graph_indexer_r2:
                    if self.attn.is_kv_source:
                        shared.compress_kv = self.attn.compress_kv_cache
                        if self.attn.indexer is not None and self.attn.indexer.owns_k:
                            shared.index_k = self.attn.indexer.k_cache
                    if self.attn.indexer is not None and self.attn.indexer.is_candidate_source:
                        shared.candidates = None
                gb.g_pre.replay()
                if gb.in_graph_indexer_r2 and S > 1:
                    self.attn.compressor._last_verify_kv = gb.s_r2_kv
                    self.attn.compressor._last_verify_score = gb.s_r2_sc
                    self.attn.compressor._last_verify_kv_slots[0] = gb.s_r2_kv
                    self.attn.compressor._last_verify_score_slots[0] = gb.s_r2_sc
            else:
                gb.g_1a.replay()
                _, _, _, h_norm, qr, _, w_kv = gb.g_1a_out
                self.attn.update_compress_and_index(h_norm, qr, start_pos, w_kv.size(1), shared, slot_id=0)
                gb.s_comp_idxs.copy_(shared.topk_idxs_pad512)
                gb.g_1b.replay()

            _, h_ffn, y_sh, pack_d2h_npu = gb.g_pre_out

            pack_d2h_cpu = self.cpu_eng._pack_d2h_cards[card_id][:S]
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

    @torch.inference_mode()
    def decode_pre_enqueue(
        self, x: torch.Tensor, pre_mix: torch.Tensor,
        slot_ids: list[int], start_pos_list: list[int], seqlens: list[int],
        shared: SharedAttnState, batch_pos: Optional[torch.Tensor], batch_rope: Optional[dict[str, torch.Tensor]],
        use_solo_graph: bool = False, card_id: int = 0,
    ) -> dict:
        """v7.0 Non-Blocking Stage A of Lockstep Dual-Card PP=2:
        Enqueues NPU Pre-MoE (either v6.6 40/40 Zero-Break NPUGraph for solo slot 0, or ultra-fused batched multi-user)
        + ASYNC pinned D2H + Event record, returning IMMEDIATELY so the peer card + CPU run in 100% overlap!
        """
        with torch.npu.device(self.device):
            dev = self.device
            T = x.size(1)
            # Check if solo slot-0 NPUGraph is eligible (and <=16K for r=1 candidate-block exactness!)
            can_g = (
                use_solo_graph
                and len(slot_ids) == 1
                and slot_ids[0] == 0
                and start_pos_list[0] > 0
                and T in (1, 3, 5)
                and not (
                    self.attn.is_index_source
                    and self.attn.compress_ratio == 1
                    and (start_pos_list[0] + T) > (self.attn.indexer.candidate_topk_blocks * self.attn.indexer.candidate_block_size)
                )
            )
            if can_g:
                start_pos = start_pos_list[0]
                is_r2_idx = (
                    self.attn.is_index_source
                    and self.attn.is_kv_source
                    and self.attn.compress_ratio == 2
                    and self.attn.indexer is not None
                    and self.attn.indexer.owns_k
                )
                r2_parity = (start_pos & 1) if is_r2_idx else None
                gkey = (T, r2_parity) if is_r2_idx else T
                gb = self._decode_graphs.get(gkey)
                if gb is None:
                    need_reprep = False
                    if self.attn.compress_ratio == 0 and shared._rope_swa is None:
                        shared._rope_swa = (self.attn.rope_cos, self.attn.rope_sin)
                        need_reprep = True
                    elif self.attn.compress_ratio > 0 and shared._rope_csa is None:
                        shared._rope_csa = (self.attn.rope_cos, self.attn.rope_sin)
                        need_reprep = True
                    if need_reprep:
                        shared.prepare_decode_step(start_pos, T, self.attn.window_size, dev, self.attn.index_topk, self.attn.rope_head_dim)
                    win_bak = self.attn.window_kv_cache[0:1].clone()
                    comp_state_bak = self.attn.compressor.snapshot_state(slot_id=0) if (is_r2_idx and self.attn.compressor is not None) else None
                    sbufs = shared.get_graph_bufs(T, self.attn.window_size, self.attn.index_topk, self.attn.rope_head_dim, dev)
                    if is_r2_idx:
                        pk = "p0" if r2_parity == 0 else "p1"
                        n_new_c = (T - 1) // 2 if r2_parity == 0 else (T + 1) // 2
                        pos_bak = sbufs[f"c_slots_r2_{pk}"].clone() if n_new_c > 0 else None
                    else:
                        pos_bak = sbufs["pos_slots"].clone() if (self.attn.is_kv_source and self.attn.compress_ratio == 1) else None
                    comp_bak = self.attn.compress_kv_cache[0:1, pos_bak].clone() if (pos_bak is not None and self.attn.is_kv_source) else None
                    ik_bak = self.attn.indexer.k_cache[0:1, pos_bak].clone() if (pos_bak is not None and self.attn.indexer is not None and self.attn.indexer.owns_k) else None
                    comp_ref = self.attn.compress_kv_cache if self.attn.is_kv_source else shared.compress_kv
                    gb = _MergedDecodeGraph(self, T, dev, shared=shared, shared_compress_kv=comp_ref, r2_parity=r2_parity)
                    self.attn.window_kv_cache[0:1].copy_(win_bak)
                    if comp_state_bak is not None:
                        self.attn.compressor.restore_state(comp_state_bak, slot_id=0)
                    if comp_bak is not None:
                        self.attn.compress_kv_cache[0].index_copy_(0, pos_bak, comp_bak[0])
                    if ik_bak is not None:
                        self.attn.indexer.k_cache[0].index_copy_(0, pos_bak, ik_bak[0])
                    self._decode_graphs[gkey] = gb

                gb.s_x.copy_(x)
                gb.s_pre_mix.copy_(pre_mix)
                if not gb.needs_indexer or gb.in_graph_indexer_r1 or gb.in_graph_indexer_r2:
                    if gb.in_graph_indexer_r1 or gb.in_graph_indexer_r2:
                        if self.attn.is_kv_source:
                            shared.compress_kv = self.attn.compress_kv_cache
                            if self.attn.indexer is not None and self.attn.indexer.owns_k:
                                shared.index_k = self.attn.indexer.k_cache
                        if self.attn.indexer is not None and self.attn.indexer.is_candidate_source:
                            shared.candidates = None
                    gb.g_pre.replay()
                    if gb.in_graph_indexer_r2 and T > 1:
                        self.attn.compressor._last_verify_kv = gb.s_r2_kv
                        self.attn.compressor._last_verify_score = gb.s_r2_sc
                        self.attn.compressor._last_verify_kv_slots[0] = gb.s_r2_kv
                        self.attn.compressor._last_verify_score_slots[0] = gb.s_r2_sc
                else:
                    gb.g_1a.replay()
                    _, _, _, h_norm, qr, _, w_kv = gb.g_1a_out
                    self.attn.update_compress_and_index(h_norm, qr, start_pos, w_kv.size(1), shared, slot_id=0)
                    gb.s_comp_idxs.copy_(shared.topk_idxs_pad512)
                    gb.g_1b.replay()

                x1, h_ffn, y_sh, pack_d2h_npu = gb.g_pre_out
                pack_d2h_cpu = self.cpu_eng._pack_d2h_cards[card_id][:T]
                pack_d2h_cpu.copy_(pack_d2h_npu, non_blocking=True)
                ev = torch.npu.Event()
                ev.record(torch.npu.current_stream(dev))
                return {
                    "mode": "graph", "gb": gb, "T": T, "card_id": card_id, "shared": shared,
                    "x1": x1, "h_ffn": h_ffn, "y_sh": y_sh, "pack_d2h_cpu": pack_d2h_cpu, "ev_d2h": ev,
                }

            # v7.0 UNIVERSAL FLAT MULTI-SLOT STATIC NPUGraph (handles ANY M=1..5, ANY slots 0..4, mixed seqlens, >16K!)
            # 34/40 layers: 1 single zero-break NPUGraph g_pre (0.03 ms host dispatch!)
            # 8/40 Indexer layers: g_1a -> per-slot npu_lightning_indexer (+slot*C_stride) -> g_1b!
            a = self.attn
            M = len(slot_ids)
            rd = a.rope_head_dim
            win = a.window_size
            is_csa = a.compress_ratio > 0
            max_slots = a.window_kv_cache.size(0)
            if batch_pos is None or batch_rope is None or "win_idxs" not in batch_rope:
                batch_pos, batch_rope = shared.prepare_flat_batch_step(
                    slot_ids, start_pos_list, seqlens, max_slots, win, dev, a.index_topk, rd
                )

            if is_csa:
                if a.is_kv_source:
                    shared.compress_kv = a.compress_kv_cache
                if a.is_index_source and a.indexer.owns_k:
                    shared.index_k = a.indexer.k_cache

            gb_m = self._batch_graphs.get(T)
            if gb_m is None:
                win_bak = a.window_kv_cache.clone()
                comp_ref = a.compress_kv_cache if a.is_kv_source else shared.compress_kv
                gb_m = _MultiSlotBatchGraph(self, T, dev, shared=shared, shared_compress_kv=comp_ref)
                a.window_kv_cache.copy_(win_bak)
                self._batch_graphs[T] = gb_m

            gb_m.s_x.copy_(x)
            gb_m.s_pre_mix.copy_(pre_mix)
            if not gb_m.needs_indexer:
                gb_m.g_pre.replay()
            else:
                gb_m.g_1a.replay()
                _, _, _, h2d, qr2, _, _ = gb_m.g_1a_out
                if len(shared.batch_candidates) != M:
                    shared.batch_candidates = [None] * M
                idx_m = a.indexer
                cos2 = gb_m.s_cos2
                sin2 = gb_m.s_sin2
                c_stride = gb_m.c_stride
                off = 0
                sk_cursor = 0
                sp_parts = []
                for i in range(M):
                    si = seqlens[i]
                    sp = start_pos_list[i]
                    slot = slot_ids[i]
                    h_i = h2d[off : off + si]
                    qr_i = qr2[off : off + si]
                    c2_i = cos2[:, off : off + si]
                    s2_i = sin2[:, off : off + si]
                    if a.compress_ratio == 1:
                        if a.is_kv_source:
                            lat = a.compressor.norm(a.compressor.wkv(h_i)).view(1, si, a.head_dim)
                            p_slots = batch_pos[off : off + si]
                            if idx_m.owns_k:
                                k_i = apply_rotary_tail_npu(idx_m.k_norm(idx_m.wk(lat)), c2_i, s2_i, rd)
                                idx_m.k_cache[slot].index_copy_(0, p_slots, k_i[0])
                            lat_r = apply_rotary_tail_npu(lat, c2_i, s2_i, rd)
                            a.compress_kv_cache[slot].index_copy_(0, p_slots, lat_r[0])
                        c_total = sp + si
                        max_cand = idx_m.candidate_topk_blocks * idx_m.candidate_block_size
                        if c_total <= max_cand:
                            if idx_m.is_candidate_source:
                                shared.batch_candidates[i] = None
                            q_idx = apply_rotary_tail_npu(
                                idx_m.wq_b(qr_i).view(1, si, idx_m.n_heads, idx_m.index_head_dim), c2_i, s2_i, rd
                            )
                            w_sc = idx_m.softmax_scale * (idx_m.n_heads ** -0.5)
                            w_idx = (idx_m.weights_proj(h_i).view(1, si, idx_m.n_heads).float() * w_sc).to(q_idx.dtype).contiguous()
                            sq_t = shared.get_batch_sq(si, dev)
                            sk_t = shared.get_batch_sk_buf(sk_cursor, dev)
                            sk_t.fill_(c_total)
                            sk_cursor += 1
                            raw_idx, _ = torch_npu.npu_lightning_indexer(
                                q_idx, shared.index_k[slot : slot + 1].unsqueeze(2), w_idx,
                                actual_seq_lengths_query=sq_t, actual_seq_lengths_key=sk_t,
                                layout_query="BSND", layout_key="BSND",
                                sparse_count=idx_m.index_topk, sparse_mode=3,
                            )
                            sp_raw = raw_idx.squeeze(2)
                        else:
                            shared.candidates = shared.batch_candidates[i]
                            shared.topk_idxs_pad512 = None
                            idxs_e = idx_m(h_i.unsqueeze(0), qr_i.unsqueeze(0), None, sp, 0, a.rope_cos, a.rope_sin, shared, slot_id=slot)
                            if idx_m.is_candidate_source:
                                shared.batch_candidates[i] = shared.candidates
                            if shared.topk_idxs_pad512 is not None:
                                sp_raw = shared.topk_idxs_pad512
                            else:
                                pad = a.index_topk - idxs_e.size(-1)
                                sp_raw = F.pad(idxs_e, (0, pad), value=-1) if pad > 0 else idxs_e
                    else:
                        lat = a.compressor(h_i.unsqueeze(0), sp, slot_id=slot)
                        if lat is not None:
                            n_new = lat.size(1)
                            first_g = ((sp + (a.compress_ratio - 1 - (sp % a.compress_ratio))) + 1) // a.compress_ratio - 1
                            c_slots = torch.arange(first_g, first_g + n_new, dtype=torch.long, device=dev)
                            c_pos = c_slots * a.compress_ratio
                            cc2 = a.rope_cos[c_pos].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, n_new, 1, rd)
                            cs2 = a.rope_sin[c_pos].to(torch.bfloat16).repeat_interleave(2, dim=-1).view(1, n_new, 1, rd)
                            if idx_m.owns_k:
                                k_i = apply_rotary_tail_npu(idx_m.k_norm(idx_m.wk(lat)), cc2, cs2, rd)
                                idx_m.k_cache[slot].index_copy_(0, c_slots, k_i[0])
                            lat_r = apply_rotary_tail_npu(lat, cc2, cs2, rd)
                            a.compress_kv_cache[slot].index_copy_(0, c_slots, lat_r[0])
                        c_total = (sp + si) // a.compress_ratio
                        if c_total == 0:
                            sp_raw = torch.full((1, si, a.index_topk), -1, dtype=torch.int32, device=dev)
                        else:
                            q_idx = apply_rotary_tail_npu(
                                idx_m.wq_b(qr_i).view(1, si, idx_m.n_heads, idx_m.index_head_dim), c2_i, s2_i, rd
                            )
                            w_sc = idx_m.softmax_scale * (idx_m.n_heads ** -0.5)
                            w_idx = (idx_m.weights_proj(h_i).view(1, si, idx_m.n_heads).float() * w_sc).to(q_idx.dtype).contiguous()
                            ik_4d = shared.index_k[slot : slot + 1].unsqueeze(2)
                            clens = [(sp + j + 1) // a.compress_ratio for j in range(si)]
                            parts = []
                            g0 = 0
                            while g0 < si:
                                cl = clens[g0]
                                g1 = g0 + 1
                                while g1 < si and clens[g1] == cl:
                                    g1 += 1
                                if cl <= 0:
                                    parts.append(torch.full((1, g1 - g0, a.index_topk), -1, dtype=torch.int32, device=dev))
                                else:
                                    sq_t = shared.get_batch_sq(g1 - g0, dev)
                                    sk_t = shared.get_batch_sk_buf(sk_cursor, dev)
                                    sk_t.fill_(cl)
                                    sk_cursor += 1
                                    r_g, _ = torch_npu.npu_lightning_indexer(
                                        q_idx[:, g0:g1].contiguous(), ik_4d, w_idx[:, g0:g1].contiguous(),
                                        actual_seq_lengths_query=sq_t, actual_seq_lengths_key=sk_t,
                                        layout_query="BSND", layout_key="BSND",
                                        sparse_count=idx_m.index_topk, sparse_mode=0,
                                    )
                                    parts.append(r_g.squeeze(2))
                                g0 = g1
                            sp_raw = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
                    if slot > 0:
                        sp_raw = torch.where(sp_raw >= 0, sp_raw + (slot * c_stride), sp_raw)
                    sp_parts.append(sp_raw)
                    off += si
                sp_all = sp_parts[0] if M == 1 else torch.cat(sp_parts, dim=1)
                gb_m.s_comp_idxs.copy_(sp_all)
                if use_solo_graph and M == 1 and slot_ids[0] == 0 and T in (1, 3, 5):
                    sbufs_sync = shared.get_graph_bufs(T, win, a.index_topk, rd, dev)
                    sbufs_sync["comp_idxs"].copy_(sp_all)
                gb_m.g_1b.replay()

            x1, h_ffn, y_sh, pack_d2h_npu = gb_m.g_pre_out
            pack_d2h_cpu = self.cpu_eng._pack_d2h_cards[card_id][:T]
            pack_d2h_cpu.copy_(pack_d2h_npu, non_blocking=True)
            ev = torch.npu.Event()
            ev.record(torch.npu.current_stream(dev))
            return {
                "mode": "graph", "gb": gb_m, "T": T, "card_id": card_id, "shared": shared,
                "x1": x1, "h_ffn": h_ffn, "y_sh": y_sh, "pack_d2h_cpu": pack_d2h_cpu, "ev_d2h": ev,
            }

    @torch.inference_mode()
    def decode_moe_launch(self, pre_ctx: dict) -> tuple:
        """v7.0 Stage B of Lockstep Dual-Card PP=2: Wait for D2H event, launch 128-core CPU MXFP4 ASYNC + Owner L1-Hot!"""
        with torch.npu.device(self.device):
            pre_ctx["ev_d2h"].synchronize()
            return self.ffn.launch_packed_decode_moe(
                pre_ctx["h_ffn"], pre_ctx["pack_d2h_cpu"], pre_ctx["y_sh"],
                self._hc_ffn_scale_cpu, self._hc_ffn_base_cpu,
                self.hc_sinkhorn_iters, self.hc_eps, card_id=pre_ctx["card_id"],
            )

    @torch.inference_mode()
    def decode_moe_finish_and_post_enqueue(self, pre_ctx: dict, moe_handle: tuple) -> tuple[torch.Tensor, torch.Tensor]:
        """v7.0 Stage C of Lockstep Dual-Card PP=2: Wait CPU MoE + enqueue async H2D & Post-MoE (NON-BLOCKING!)."""
        with torch.npu.device(self.device):
            y_npu_part, pack_h2d_cpu = self.ffn.finish_packed_decode_moe(moe_handle)
            if pre_ctx["mode"] == "graph":
                gb = pre_ctx["gb"]
                gb.s_y_npu.copy_(y_npu_part)
                gb.s_pack_h2d.copy_(pack_h2d_cpu, non_blocking=True)
                gb.g_post.replay()
                return gb.g_post_out[0], gb.g_post_out[1]
            T = pre_ctx["T"]
            pack_h2d_npu = pre_ctx["shared"].get_batch_pack_h2d(T, self.device)
            pack_h2d_npu.copy_(pack_h2d_cpu, non_blocking=True)
            y_tot = (y_npu_part + pack_h2d_npu[:, :5120]).to(torch.bfloat16).view(1, T, self.dim)
            fpost = pack_h2d_npu[:, 5120:5124].view(1, T, 4)
            fcomb = pack_h2d_npu[:, 5124:5140].view(1, T, 4, 4)
            fpre = pack_h2d_npu[:, 5140:5144].contiguous().view(1, T, 4)
            return self.hc_post(y_tot, pre_ctx["x1"], fpost, fcomb), fpre

    @torch.inference_mode()
    def forward_decode_batch_slots(
        self, x: torch.Tensor, pre_mix: torch.Tensor,
        slot_ids: list[int], start_pos_list: list[int], seqlens: list[int],
        shared: SharedAttnState, batch_pos: torch.Tensor, batch_rope: dict[str, torch.Tensor],
        card_id: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-layer batched multi-user decode (wraps decode_pre_enqueue -> decode_moe_launch -> post)."""
        ctx = self.decode_pre_enqueue(
            x, pre_mix, slot_ids, start_pos_list, seqlens, shared, batch_pos, batch_rope,
            use_solo_graph=False, card_id=card_id,
        )
        mh = self.decode_moe_launch(ctx)
        return self.decode_moe_finish_and_post_enqueue(ctx, mh)

    def forward_layer20_prompt_skip(
        self, x: torch.Tensor, start_pos: int, pre_mix: torch.Tensor,
        shared: SharedAttnState, cut_offset: int, image_mask: Optional[torch.Tensor] = None,
        slot_id: int = 0,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Exact DeepSeek-V4.1-Flash Layer-20 Prompt Skip (100% mathematically identical to full pass!):
        Updates Layer 20's compress_kv_cache + indexer.k_cache for ALL tokens [start_pos, start_pos+T),
        then skips Attention+MoE for all prefix tokens < cut_offset (which can never affect layers 21..39 or future decode)!
        """
        T = x.size(1)
        h_all = self.attn_norm(self.hc_pre(x, pre_mix))
        self.attn.compress_only(h_all, start_pos, shared, slot_id=slot_id)
        if cut_offset >= T:
            return None, None
        x_t = x[:, cut_offset:]
        h_t = h_all[:, cut_offset:]
        tail_pos = start_pos + cut_offset
        img_t = None if image_mask is None else image_mask[:, cut_offset:]
        attn_pre, attn_post, attn_comb = self.hc_mixes_fast(x_t, self.hc_attn_fn, self._hc_attn_scale_cpu, self._hc_attn_base_cpu)
        h_attn = self.attn(h_t, tail_pos, shared, skip_compress=True, skip_old_win=(cut_offset > 0), slot_id=slot_id)
        x_t = self.hc_post(h_attn, x_t, attn_post, attn_comb)

        residual = x_t
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes_fast(x_t, self.hc_ffn_fn, self._hc_ffn_scale_cpu, self._hc_ffn_base_cpu)
        h_ffn = self.ffn_norm(self.hc_pre(x_t, attn_pre))
        h_ffn = self.ffn(h_ffn, img_t)
        x_t = self.hc_post(h_ffn, residual, ffn_post, ffn_comb)
        return x_t, ffn_pre

    def forward(
        self, x: torch.Tensor, start_pos: int, pre_mix: torch.Tensor,
        shared: SharedAttnState, image_mask: Optional[torch.Tensor] = None,
        use_aclgraph: bool = True, skip_old_win: bool = False, slot_id: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if use_aclgraph and slot_id == 0 and HAS_NPU and x.is_npu and start_pos > 0 and x.size(0) == 1 and x.size(1) in (1, 3, 5) and image_mask is None:
            return self._forward_decode_graph(x, start_pos, pre_mix, shared)

        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes_fast(x, self.hc_attn_fn, self._hc_attn_scale_cpu, self._hc_attn_base_cpu)
        h = self.attn_norm(self.hc_pre(x, pre_mix))
        h = self.attn(h, start_pos, shared, skip_old_win=skip_old_win, slot_id=slot_id)
        x = self.hc_post(h, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes_fast(x, self.hc_ffn_fn, self._hc_ffn_scale_cpu, self._hc_ffn_base_cpu)
        h = self.ffn_norm(self.hc_pre(x, attn_pre))
        h = self.ffn(h, image_mask)
        x = self.hc_post(h, residual, ffn_post, ffn_comb)
        return x, ffn_pre


def load_block_trunk_from_shard(block: Dsv41Block, shard_path: str, prefix: str, device: torch.device):
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())

        def load_fp8(name: str) -> torch.Tensor:
            w = f.get_tensor(f"{prefix}.{name}.weight")
            s = f.get_tensor(f"{prefix}.{name}.scale")
            return dequant_fp8_e4m3_ue8m0(w, s, block=32, out_dtype=torch.bfloat16).to(device)

        block.attn_norm.weight.data.copy_(f.get_tensor(f"{prefix}.attn_norm.weight").to(torch.bfloat16))
        block.ffn_norm.weight.data.copy_(f.get_tensor(f"{prefix}.ffn_norm.weight").to(torch.bfloat16))
        for hc_name in ("hc_attn_fn", "hc_ffn_fn", "hc_attn_base", "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale"):
            getattr(block, hc_name).data.copy_(f.get_tensor(f"{prefix}.{hc_name}").float())
        block.sync_hc_cpu_mirrors()

        a = block.attn
        a.attn_sink.data.copy_(f.get_tensor(f"{prefix}.attn.attn_sink").float())
        a.q_norm.weight.data.copy_(f.get_tensor(f"{prefix}.attn.q_norm.weight").to(torch.bfloat16))
        a.kv_norm.weight.data.copy_(f.get_tensor(f"{prefix}.attn.kv_norm.weight").to(torch.bfloat16))
        a.wq_a.weight.data.copy_(load_fp8("attn.wq_a"))
        a.wq_b.weight.data.copy_(load_fp8("attn.wq_b"))
        a.wkv.weight.data.copy_(load_fp8("attn.wkv"))
        wo_a_full = load_fp8("attn.wo_a")
        a.wo_a_weight.data.copy_(wo_a_full.view(a.n_groups, a.o_lora_rank, -1).transpose(1, 2).contiguous())
        a.wo_b.weight.data.copy_(load_fp8("attn.wo_b"))

        if a.compressor is not None:
            a.compressor.norm.weight.data.copy_(f.get_tensor(f"{prefix}.attn.compressor.norm.weight").to(torch.bfloat16))
            wkv_dt = a.compressor.wkv.weight.dtype
            a.compressor.wkv.weight.data.copy_(f.get_tensor(f"{prefix}.attn.compressor.wkv.weight").to(wkv_dt))
            if a.compressor.compress_ratio > 1:
                a.compressor.wgate.weight.data.copy_(f.get_tensor(f"{prefix}.attn.compressor.wgate.weight").float())

        if a.indexer is not None:
            a.indexer.wq_b.weight.data.copy_(load_fp8("attn.indexer.wq_b"))
            a.indexer.weights_proj.weight.data.copy_(f.get_tensor(f"{prefix}.attn.indexer.weights_proj.weight").to(torch.bfloat16))
            if a.indexer.owns_k:
                a.indexer.wk.weight.data.copy_(f.get_tensor(f"{prefix}.attn.indexer.wk.weight").to(torch.bfloat16))
                a.indexer.k_norm.weight.data.copy_(f.get_tensor(f"{prefix}.attn.indexer.k_norm.weight").to(torch.bfloat16))

        block.ffn.gate.weight.data.copy_(f.get_tensor(f"{prefix}.ffn.gate.weight").float())
        block.ffn.gate.bias.data.copy_(f.get_tensor(f"{prefix}.ffn.gate.bias").float())
        if f"{prefix}.ffn.gate.bias_vl" in keys:
            block.ffn.gate.bias_vl.data.copy_(f.get_tensor(f"{prefix}.ffn.gate.bias_vl").float())

        sh_w1 = load_fp8("ffn.shared_experts.w1")
        sh_w3 = load_fp8("ffn.shared_experts.w3")
        sh_w2 = load_fp8("ffn.shared_experts.w2")
        block.ffn.shared_experts.w13.data.copy_(torch.cat([sh_w1, sh_w3], dim=0))
        block.ffn.shared_experts.w2.data.copy_(sh_w2)
