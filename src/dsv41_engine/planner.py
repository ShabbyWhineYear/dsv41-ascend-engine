"""Automatic Multi-NPU Pipeline Parallel (PP=1/2/4/8), L1 HBM Budget & Dynamic NUMA RAM Planners.

Pure-Python (zero NPU hardware required at import/planning time) so topologies and budgets
can be verified deterministically in CI on any x86_64 or ARM64 host.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


def parse_linux_id_list(text: str) -> list[int]:
    """Parse Linux sysfs integer list format such as '0-3,6,8-11'."""
    out: list[int] = []
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            out.extend(range(int(a_s), int(b_s) + 1))
        else:
            out.append(int(part))
    return out


@dataclass
class PPPlan:
    num_npus: int
    n_layers: int
    split_layer: int                         # Boundary between Half-0 and Half-1 (20 for even N>=2, n_layers for N==1)
    layer_to_card: list[int]                 # length n_layers -> card index in [0, num_npus)
    card_layers: list[list[int]]             # length num_npus -> sorted list of layer IDs owned by each card
    kv_owner_of_layer: dict[int, int]        # lid -> kv_source lid (2, 8, 14, or 20)
    index_owner_of_layer: dict[int, int]     # lid -> index_source lid
    kv_mirrors: dict[int, list[int]]         # src_lid -> sorted list of consumer card IDs != owner_card(src_lid)
    stage_transitions: dict[int, dict]       # lid (where card changes) -> transition sync metadata
    prefill_peer_card: list[Optional[int]]   # length num_npus -> peer card for dual-PCIe prefill (None if N==1)
    supports_lockstep_dual_wave: bool        # True when Half-0 (0..split-1) & Half-1 (split..n_layers-1) are disjoint cards


@dataclass
class L1HbmPlan:
    l1_pinned: int
    l1_lru_per_card: list[int]
    dspark_l1_hot: int
    est_hbm_gib: list[float]
    usable_hbm_gib: list[float]
    all_hbm_resident: bool


def plan_pp_stages(
    n_layers: int = 40,
    num_npus: int = 2,
    kv_source_layers: tuple[int, ...] = (2, 8, 14, 20),
    index_source_layers: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36),
    candidate_source_layer: int = 20,
) -> PPPlan:
    """Plan CSA2-aware pipeline-parallel placement across 1 / 2 / 4 / 8 (or arbitrary N) Ascend NPUs."""
    if num_npus < 1:
        raise ValueError(f"num_npus must be >= 1, got {num_npus}")
    if num_npus > n_layers:
        num_npus = n_layers

    # Exact CSA2-aligned stage layouts for standard 40-layer DeepSeek-V4.1-Flash
    if n_layers == 40 and num_npus == 1:
        layer_to_card = [0] * 40
        split_layer = 40
    elif n_layers == 40 and num_npus == 2:
        layer_to_card = [0] * 20 + [1] * 20
        split_layer = 20
    elif n_layers == 40 and num_npus == 4:
        # CSA2-clean boundaries:
        #   card 0: L0..7   (SWA L0..1 + full L2..7 CSA2 group)
        #   card 1: L8..19  (full L8..13 + L14..19 CSA2 groups)
        #   card 2: L20..27 (full L20..23 + L24..27 index groups)
        #   card 3: L28..39 (full L28..31 + L32..35 + L36..39 + Norm/Head/DSpark)
        layer_to_card = [0] * 8 + [1] * 12 + [2] * 8 + [3] * 12
        split_layer = 20
    elif n_layers == 40 and num_npus == 8:
        # Balanced 5 layers/card across all 8 cards (Half-0 = cards 0..3 = L0..19; Half-1 = cards 4..7 = L20..39)
        layer_to_card = [lid // 5 for lid in range(40)]
        split_layer = 20
    else:
        layer_to_card = [(lid * num_npus) // n_layers for lid in range(n_layers)]
        split_layer = n_layers if num_npus == 1 else (n_layers // 2)

    card_layers: list[list[int]] = [[] for _ in range(num_npus)]
    for lid, cid in enumerate(layer_to_card):
        card_layers[cid].append(lid)

    kv_sources_sorted = sorted(kv_source_layers)
    idx_sources_sorted = sorted(index_source_layers)
    kv_owner_of_layer: dict[int, int] = {}
    index_owner_of_layer: dict[int, int] = {}
    for lid in range(n_layers):
        kv_src = max((s for s in kv_sources_sorted if s <= lid), default=-1)
        if kv_src >= 0:
            kv_owner_of_layer[lid] = kv_src
        idx_src = max((s for s in idx_sources_sorted if s <= lid), default=-1)
        if idx_src >= 0:
            index_owner_of_layer[lid] = idx_src

    # Determine which consumer cards need local mirrors of upstream KV sources
    kv_mirrors_sets: dict[int, set[int]] = {}
    for lid, src_lid in kv_owner_of_layer.items():
        owner_c = layer_to_card[src_lid]
        cur_c = layer_to_card[lid]
        if cur_c != owner_c:
            kv_mirrors_sets.setdefault(src_lid, set()).add(cur_c)
    kv_mirrors = {src: sorted(cset) for src, cset in sorted(kv_mirrors_sets.items())}

    # Precompute cross-card stage transitions
    stage_transitions: dict[int, dict] = {}
    for lid in range(1, n_layers):
        prev_c = layer_to_card[lid - 1]
        next_c = layer_to_card[lid]
        if prev_c == next_c:
            continue
        kv_src = kv_owner_of_layer.get(lid, -1)
        need_kv_sync_src = kv_src if (kv_src >= 0 and layer_to_card[kv_src] != next_c) else None
        idx_src = index_owner_of_layer.get(lid, -1)
        need_topk_sync = (idx_src >= 0 and idx_src != lid and layer_to_card[idx_src] != next_c)
        need_candidates_sync = (lid > candidate_source_layer and layer_to_card[candidate_source_layer] != next_c)
        stage_transitions[lid] = {
            "prev_card": prev_c,
            "next_card": next_c,
            "need_kv_sync_src": need_kv_sync_src,
            "need_topk_sync": need_topk_sync,
            "need_candidates_sync": need_candidates_sync,
        }

    # Peer card assignment for dual-PCIe prefill (pairs cards across halves when N>=2)
    if num_npus == 1:
        prefill_peer_card: list[Optional[int]] = [None]
    else:
        half_c = max(1, num_npus // 2)
        prefill_peer_card = [(c + half_c) % num_npus for c in range(num_npus)]

    # Check if Half-0 (0..split_layer-1) and Half-1 (split_layer..n_layers-1) are strictly disjoint & symmetric
    half0_cards = set(layer_to_card[:split_layer])
    half1_cards = set(layer_to_card[split_layer:])
    supports_lockstep = (
        num_npus >= 2
        and split_layer * 2 == n_layers
        and half0_cards.isdisjoint(half1_cards)
    )

    return PPPlan(
        num_npus=num_npus,
        n_layers=n_layers,
        split_layer=split_layer,
        layer_to_card=layer_to_card,
        card_layers=card_layers,
        kv_owner_of_layer=kv_owner_of_layer,
        index_owner_of_layer=index_owner_of_layer,
        kv_mirrors=kv_mirrors,
        stage_transitions=stage_transitions,
        prefill_peer_card=prefill_peer_card,
        supports_lockstep_dual_wave=supports_lockstep,
    )


def auto_plan_l1_hbm(
    pp_plan: PPPlan,
    card_total_gib: list[float],
    max_seq_len: int = 131072,
    max_batch_slots: int = 5,
    enable_dspark: bool = True,
    n_routed: int = 384,
    n_mtp_layers: int = 3,
    dspark_n_routed: int = 128,
    compress_ratios: Optional[tuple[int, ...]] = None,
    cann_reserve_gib: float = 2.6,
    prefill_headroom_gib: float = 5.0,
) -> L1HbmPlan:
    """Auto-plan safe per-card L1 HBM W8A16 expert budgets (pinned + per-card dynamic RHAC LRU + DSpark).

    Calibrated directly against Ascend 910B4 32GB live measurements:
      - CANN runtime overhead: ~2.6 GiB/card (29.49 GiB PyTorch-usable out of 32 GiB)
      - Backbone BF16 trunk:   ~0.215 GiB/layer (attention + shared_experts + norms + gate)
      - Embed / LM Head:       ~1.23 GiB each
      - DSpark trunk + Markov: ~1.35 GiB on last card
      - W8A16 bit-exact E:     36.5 MiB = 0.035645 GiB/expert
      - Prefill + Graph margin: >= 5.0 GiB/card
    """
    n = pp_plan.num_npus
    assert len(card_total_gib) == n, f"Expected {n} card capacities, got {len(card_total_gib)}"
    if compress_ratios is None:
        compress_ratios = (0, 0) + (2,) * 18 + (1,) * 20 + (0, 0, 0)

    expert_gib = 36.5 / 1024.0  # 0.0356445 GiB per W8A16 expert
    trunk_per_layer_gib = 0.215
    swa_kv_per_layer_gib = (max_batch_slots * 128 * 512 * 2) / (1024 ** 3)
    graph_pool_gib = 0.35

    usable = [max(0.0, g - cann_reserve_gib) for g in card_total_gib]
    fixed = [graph_pool_gib for _ in range(n)]

    # Embed on card 0, Norm + LM Head + DSpark trunk on last card
    fixed[0] += 1.23
    fixed[n - 1] += 1.23
    if enable_dspark:
        fixed[n - 1] += 1.35

    # Engram WKV projection weights on L1 & L14 cards
    for eng_lid in (1, 14):
        if eng_lid < pp_plan.n_layers:
            fixed[pp_plan.layer_to_card[eng_lid]] += 0.15

    # Backbone trunks + SWA KV
    for cid in range(n):
        nc = len(pp_plan.card_layers[cid])
        fixed[cid] += nc * (trunk_per_layer_gib + swa_kv_per_layer_gib)

    # Global KV caches (owned + mirrored)
    kv_sources = sorted(set(pp_plan.kv_owner_of_layer.values()))
    for src_lid in kv_sources:
        ratio = max(1, compress_ratios[src_lid])
        kv_len = max_seq_len // ratio
        # compress_kv_cache [slots, kv_len, 512] bf16 + indexer.k_cache [slots, kv_len, 128] bf16
        kv_gib = (max_batch_slots * kv_len * (512 + 128) * 2) / (1024 ** 3)
        owner_c = pp_plan.layer_to_card[src_lid]
        fixed[owner_c] += kv_gib
        for mir_c in pp_plan.kv_mirrors.get(src_lid, []):
            fixed[mir_c] += kv_gib

    # Available HBM on each card after fixed weights + prefill headroom
    spare_for_l1 = [max(0.0, usable[c] - fixed[c] - prefill_headroom_gib) for c in range(n)]

    # Allocate DSpark L1 W8A16 budget on last card (scales cleanly from 0 on tight 1x32GB up to 128 on 8x64GB)
    dspark_l1_hot = 0
    if enable_dspark:
        last_spare = spare_for_l1[n - 1]
        if n == 1 and card_total_gib[0] <= 36.0:
            dspark_l1_hot = 0  # Save HBM on single 32GB card for backbone layers
        else:
            # Spend at most 7% of last card's L1 budget (minimum 10 if >=12 GiB spare), capped at dspark_n_routed
            target_ds = int((last_spare * 0.08) / (n_mtp_layers * expert_gib))
            if last_spare >= 14.0:
                target_ds = max(10, target_ds)
            dspark_l1_hot = max(0, min(dspark_n_routed, target_ds))
            spare_for_l1[n - 1] = max(0.0, spare_for_l1[n - 1] - dspark_l1_hot * n_mtp_layers * expert_gib)

    # Max total W8A16 experts per layer that fit on each card
    cap_per_layer = [
        min(n_routed, int(spare_for_l1[c] / max(len(pp_plan.card_layers[c]) * expert_gib, 1e-6)))
        for c in range(n)
    ]
    min_cap = min(cap_per_layer)

    if min_cap >= n_routed:
        # 100% backbone HBM-resident across all 40 layers!
        l1_pinned = n_routed
        l1_lru = [0] * n
        all_hbm = True
        # Also use any remaining spare HBM on last card to make DSpark 100% HBM-resident when possible
        if enable_dspark and dspark_l1_hot < dspark_n_routed:
            nc_last = len(pp_plan.card_layers[n - 1])
            leftover = usable[n - 1] - fixed[n - 1] - prefill_headroom_gib - nc_last * n_routed * expert_gib
            dspark_l1_hot = max(dspark_l1_hot, min(dspark_n_routed, int(max(0.0, leftover) / (n_mtp_layers * expert_gib))))
    else:
        # ~72% exclusive pinned (uniform across all layers so cold_experts.bin is consistent),
        # remaining per-card capacity becomes evictable dynamic RHAC LRU copies!
        l1_pinned = max(0, min(n_routed, int(min_cap * 0.72)))
        l1_lru = [max(0, min(n_routed - l1_pinned, cap_per_layer[c] - l1_pinned)) for c in range(n)]
        all_hbm = False

    est_hbm = []
    for c in range(n):
        nc = len(pp_plan.card_layers[c])
        ds_g = (dspark_l1_hot * n_mtp_layers * expert_gib) if (enable_dspark and c == n - 1) else 0.0
        est_hbm.append(round(fixed[c] + nc * (l1_pinned + l1_lru[c]) * expert_gib + ds_g, 2))

    return L1HbmPlan(
        l1_pinned=l1_pinned,
        l1_lru_per_card=l1_lru,
        dspark_l1_hot=dspark_l1_hot,
        est_hbm_gib=est_hbm,
        usable_hbm_gib=[round(u, 2) for u in usable],
        all_hbm_resident=all_hbm,
    )


def discover_numa_avail_gib() -> tuple[list[int], list[float]]:
    """Read per-NUMA-node available RAM (MemFree + FilePages) in GiB from Linux sysfs (fallback /proc/meminfo)."""
    node_ids: list[int] = []
    avail_gib: list[float] = []
    try:
        with open("/sys/devices/system/node/online") as f:
            node_ids = parse_linux_id_list(f.read())
    except Exception:
        node_ids = []

    if node_ids:
        valid_ids: list[int] = []
        for nid in node_ids:
            p = f"/sys/devices/system/node/node{nid}/meminfo"
            mem_free_kb = file_kb = 0
            try:
                with open(p) as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) >= 4:
                            if parts[2] == "MemFree:":
                                mem_free_kb = int(parts[3])
                            elif parts[2] == "FilePages:":
                                file_kb = int(parts[3])
                valid_ids.append(nid)
                avail_gib.append((mem_free_kb + file_kb) / 1048576.0)
            except Exception:
                continue
        if valid_ids:
            return valid_ids, avail_gib

    # Fallback: single node from /proc/meminfo
    mem_avail_kb = 0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    mem_avail_kb = int(line.split()[1])
                    break
    except Exception:
        mem_avail_kb = 32 * 1048576
    return [0], [mem_avail_kb / 1048576.0]


def auto_plan_numa_zones(
    n_layers: int,
    n_routed: int,
    l1_pinned: int,
    n_dspark_exp: int,
    headroom_gib: float = 5.5,
    expert_mb: float = 18.84,
    max_batch_slots: int = 1,
    avail_gib_override: Optional[list[float]] = None,
) -> tuple[int, int, int, int, list[int], list[int]]:
    """Dynamically plan safe host RAM expert zones (Z8 / Z4 / Z2 / NVMe ring) for ANY NUMA topology (1/2/4/8+ nodes).

    Returns (z8_per_layer, z4_per_layer, z2_per_layer, ring_slots, z4_logical_strips, z2_logical_strips).
    """
    max_ram_exp = max(0, n_routed - l1_pinned)
    if max_ram_exp == 0 and n_dspark_exp == 0:
        return 0, 0, 0, 0, [4, 5, 6, 7], [5, 6]

    if avail_gib_override is not None:
        avail = list(avail_gib_override)
    else:
        _, avail = discover_numa_avail_gib()
    n_phys = max(1, len(avail))
    slot_gib = expert_mb / 1024.0

    # Reserve host runtime memory (Python heap + embed_cpu + CANN host runtime) without starving smaller hosts
    total_avail = sum(avail)
    scale_rsv = 1.0 if total_avail >= 96.0 else max(0.25, total_avail / 96.0)
    eff_avail: list[float] = []
    for i, g in enumerate(avail):
        rsv = (5.5 if i == 0 else (4.0 if i == 1 else 1.5)) * scale_rsv
        eff_avail.append(max(0.0, g - rsv))

    eff_headroom = headroom_gib if total_avail >= 96.0 else max(1.5, headroom_gib * scale_rsv)
    multi_ring_floor = min(1280, max(256, max_batch_slots * 6 * n_layers)) if max_batch_slots >= 2 else 256

    # Case A: >= 8 physical NUMA nodes (e.g., 8-NUMA Kunpeng-920) -> full 3-zone (Z8 + top-4 Z4 + top-2 Z2)
    if n_phys >= 8:
        eff8 = eff_avail[:8]
        ranked = sorted(range(8), key=lambda n: eff8[n], reverse=True)
        z4_nodes = sorted(ranked[:4])
        z2_nodes = sorted(ranked[:2])

        min8_usable = max(0.0, min(eff8) - eff_headroom)
        z8_per = z4_per = z2_per = 0
        ring_slots = max(384, multi_ring_floor)
        for _ in range(3):
            total8_cap = int((min8_usable * 8.0) / slot_gib)
            z8_slots = max(0, total8_cap - n_dspark_exp - ring_slots)
            z8_per = min(max_ram_exp, z8_slots // n_layers)
            z8_per_node_gib = (z8_per * n_layers + n_dspark_exp + ring_slots) * slot_gib / 8.0

            min4_rem = max(0.0, min(eff8[n] for n in z4_nodes) - z8_per_node_gib - eff_headroom)
            z4_slots = int((min4_rem * 4.0) / slot_gib)
            z4_per = min(max(0, max_ram_exp - z8_per), z4_slots // n_layers)
            z4_per_node_gib = (z4_per * n_layers) * slot_gib / 4.0

            min2_rem = max(0.0, min(eff8[n] for n in z2_nodes) - z8_per_node_gib - z4_per_node_gib - eff_headroom)
            z2_slots = int((min2_rem * 2.0) / slot_gib)
            z2_per = min(max(0, max_ram_exp - z8_per - z4_per), z2_slots // n_layers)

            cold_per = max(0, max_ram_exp - z8_per - z4_per - z2_per)
            ring_slots = 0 if cold_per == 0 else max(multi_ring_floor, ((2 * cold_per + 31) // 32) * 32)
            # Ensure ring_slots never exceeds available Z8 budget
            if ring_slots > 0 and total8_cap < n_dspark_exp + ring_slots:
                ring_slots = max(64, total8_cap - n_dspark_exp)

        return z8_per, z4_per, z2_per, ring_slots, z4_nodes, z2_nodes

    # Case B: 1, 2, or 4 physical NUMA nodes (e.g., dual-socket Xeon/EPYC or 4-NUMA Kunpeng)
    # In C++, 8 logical strips map to physical node `s % n_phys`.
    # Zone-8 spreads evenly across ALL physical nodes; if nodes are imbalanced (n_phys in {2, 4}),
    # Zone-4 harvests extra free RAM from the richer half of physical nodes!
    min_phys_usable = max(0.0, min(eff_avail) - eff_headroom)
    z4_nodes = [4, 5, 6, 7]
    z2_nodes = [5, 6]
    z4_phys: list[int] = []
    if n_phys == 4:
        top2 = sorted(sorted(range(4), key=lambda p: eff_avail[p], reverse=True)[:2])
        z4_phys = top2
        z4_nodes = sorted([top2[0], top2[0] + 4, top2[1], top2[1] + 4])
    elif n_phys == 2:
        richer = 0 if eff_avail[0] >= eff_avail[1] else 1
        z4_phys = [richer]
        z4_nodes = [richer, richer + 2, richer + 4, richer + 6]

    z8_per = z4_per = z2_per = 0
    ring_slots = max(256, multi_ring_floor)
    for _ in range(3):
        total8_cap = int((min_phys_usable * n_phys) / slot_gib)
        eff_ring = min(ring_slots, max(0, total8_cap - n_dspark_exp))
        z8_slots = max(0, total8_cap - n_dspark_exp - eff_ring)
        z8_per = min(max_ram_exp, z8_slots // n_layers)
        z8_per_phys_gib = (z8_per * n_layers + n_dspark_exp + eff_ring) * slot_gib / float(n_phys)

        if z4_phys:
            min4_rem = max(0.0, min(eff_avail[p] for p in z4_phys) - z8_per_phys_gib - eff_headroom)
            z4_slots = int((min4_rem * len(z4_phys)) / slot_gib)
            z4_per = min(max(0, max_ram_exp - z8_per), z4_slots // n_layers)
        else:
            z4_per = 0

        cold_per = max(0, max_ram_exp - z8_per - z4_per)
        if cold_per == 0:
            ring_slots = 0
        else:
            desired_ring = max(multi_ring_floor, ((2 * cold_per + 31) // 32) * 32)
            ring_slots = min(desired_ring, max(64, total8_cap - n_dspark_exp))

    return z8_per, z4_per, z2_per, ring_slots, z4_nodes, z2_nodes
