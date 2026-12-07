"""Unit tests for PP=1/2/4/8 stage planning, L1 HBM budget planning, and dynamic NUMA RAM planning."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from dsv41_engine.planner import (
    auto_plan_l1_hbm,
    auto_plan_numa_zones,
    parse_linux_id_list,
    plan_pp_stages,
)


def test_parse_linux_id_list():
    assert parse_linux_id_list("0-3,6,8-10\n") == [0, 1, 2, 3, 6, 8, 9, 10]
    assert parse_linux_id_list("0") == [0]
    assert parse_linux_id_list("") == []


def test_pp_stages_1_2_4_8():
    # PP=1: all 40 layers on npu:0, zero mirrors, zero transitions, no dual-wave
    p1 = plan_pp_stages(40, 1)
    assert p1.layer_to_card == [0] * 40
    assert p1.kv_mirrors == {}
    assert p1.stage_transitions == {}
    assert p1.prefill_peer_card == [None]
    assert not p1.supports_lockstep_dual_wave

    # PP=2: L0..19 on npu:0, L20..39 on npu:1, zero mirrors, 1 clean transition at L20
    p2 = plan_pp_stages(40, 2)
    assert len(p2.card_layers[0]) == 20 and len(p2.card_layers[1]) == 20
    assert p2.kv_mirrors == {}
    assert list(p2.stage_transitions.keys()) == [20]
    assert p2.stage_transitions[20]["need_kv_sync_src"] is None
    assert not p2.stage_transitions[20]["need_topk_sync"]
    assert not p2.stage_transitions[20]["need_candidates_sync"]
    assert p2.supports_lockstep_dual_wave

    # PP=4: CSA2-clean split (8, 12, 8, 12), only L20 mirrored to card 3!
    p4 = plan_pp_stages(40, 4)
    assert [len(x) for x in p4.card_layers] == [8, 12, 8, 12]
    assert p4.kv_mirrors == {20: [3]}
    assert list(p4.stage_transitions.keys()) == [8, 20, 28]
    assert p4.stage_transitions[8]["need_kv_sync_src"] is None
    assert p4.stage_transitions[20]["need_kv_sync_src"] is None
    assert p4.stage_transitions[28]["need_kv_sync_src"] == 20
    assert p4.stage_transitions[28]["need_candidates_sync"] is True
    assert p4.stage_transitions[28]["need_topk_sync"] is False  # L28 is its own index source!
    assert p4.supports_lockstep_dual_wave

    # PP=8: balanced 5 layers/card, symmetric halves, mirrors for L2->1, L8->2, L14->3, L20->5,6,7
    p8 = plan_pp_stages(40, 8)
    assert [len(x) for x in p8.card_layers] == [5] * 8
    assert p8.kv_mirrors == {2: [1], 8: [2], 14: [3], 20: [5, 6, 7]}
    assert p8.stage_transitions[5]["need_kv_sync_src"] == 2
    assert p8.stage_transitions[5]["need_topk_sync"] is True
    assert p8.stage_transitions[25]["need_kv_sync_src"] == 20
    assert p8.stage_transitions[25]["need_candidates_sync"] is True
    assert p8.stage_transitions[25]["need_topk_sync"] is True  # L24 is index source for L25..27!
    assert p8.supports_lockstep_dual_wave
    print("[PASS] test_pp_stages_1_2_4_8")


def test_auto_plan_l1_hbm_matrix():
    configs = [
        ("1x32GB", 1, [32.0]),
        ("1x64GB", 1, [64.0]),
        ("2x32GB", 2, [32.0] * 2),
        ("2x64GB", 2, [64.0] * 2),
        ("4x32GB", 4, [32.0] * 4),
        ("4x64GB", 4, [64.0] * 4),
        ("8x32GB", 8, [32.0] * 8),
        ("8x64GB", 8, [64.0] * 8),
        ("16x64GB", 16, [64.0] * 16),
    ]
    for name, n, caps in configs:
        pp = plan_pp_stages(40, n)
        hp = auto_plan_l1_hbm(pp, caps, max_seq_len=131072, max_batch_slots=5, enable_dspark=True)
        for c in range(n):
            # Every card must stay at least 4.9 GiB below usable HBM for prefill activations
            assert hp.est_hbm_gib[c] <= hp.usable_hbm_gib[c] - 4.9, (
                f"{name} card {c}: est={hp.est_hbm_gib[c]} vs usable={hp.usable_hbm_gib[c]}"
            )
            assert hp.l1_pinned + hp.l1_lru_per_card[c] <= 384
        print(
            f"  {name:8s} -> pinned={hp.l1_pinned:3d}/L | lru={hp.l1_lru_per_card} | "
            f"dspark_l1={hp.dspark_l1_hot:3d} | est_hbm={hp.est_hbm_gib} / {hp.usable_hbm_gib} GiB | "
            f"all_hbm={hp.all_hbm_resident}"
        )
        if name == "1x32GB":
            assert hp.l1_pinned >= 4 and hp.dspark_l1_hot == 0
        elif name == "2x32GB":
            assert 12 <= hp.l1_pinned <= 18 and hp.dspark_l1_hot >= 10
        elif name == "8x32GB":
            assert hp.l1_pinned >= 65
        elif name == "8x64GB":
            assert hp.l1_pinned >= 190
        elif name == "16x64GB":
            assert hp.all_hbm_resident and hp.l1_pinned == 384 and hp.dspark_l1_hot == 128
    print("[PASS] test_auto_plan_l1_hbm_matrix")


def test_auto_plan_numa_zones_topologies():
    # 1. Single-NUMA 256 GiB host
    z8, z4, z2, ring, _, _ = auto_plan_numa_zones(40, 384, 14, 384, avail_gib_override=[256.0], max_batch_slots=5)
    assert z8 > 250 and z4 == 0 and z2 == 0 and ring >= 256
    used_1 = (z8 * 40 + 384 + ring) * 18.84 / 1024.0
    assert used_1 <= 256.0 - 10.0, f"1-node oversubscribed: {used_1}"

    # 2. Dual-NUMA asymmetric host (128G + 192G)
    z8, z4, z2, ring, z4n, _ = auto_plan_numa_zones(40, 384, 14, 384, avail_gib_override=[128.0, 192.0], max_batch_slots=5)
    assert z8 > 150 and z4 > 50 and z2 == 0 and z4n == [1, 3, 5, 7]

    # 3. 4-NUMA asymmetric host (96G, 96G, 160G, 160G) -> all 370 remaining experts fit in RAM (0 cold)!
    z8, z4, z2, ring, z4n, _ = auto_plan_numa_zones(40, 384, 14, 384, avail_gib_override=[96.0, 96.0, 160.0, 160.0], max_batch_slots=5)
    assert z8 + z4 == 370 and ring == 0 and z4n == [2, 3, 6, 7]

    # 4. 8-NUMA asymmetric host (Kunpeng-920 style: 20G..55G per node)
    avail8 = [20.5, 22.0, 48.0, 46.0, 50.0, 55.0, 55.0, 50.0]
    z8, z4, z2, ring, z4n, z2n = auto_plan_numa_zones(40, 384, 14, 384, avail_gib_override=avail8, max_batch_slots=5)
    assert z8 > 0 and z4 > 0 and z2 > 0 and ring >= 1200
    assert len(z4n) == 4 and len(z2n) == 2

    # 5. 100% HBM resident -> 0 CPU RAM needed
    z8, z4, z2, ring, _, _ = auto_plan_numa_zones(40, 384, 384, 0, avail_gib_override=[64.0])
    assert (z8, z4, z2, ring) == (0, 0, 0, 0)
    print("[PASS] test_auto_plan_numa_zones_topologies")


if __name__ == "__main__":
    test_parse_linux_id_list()
    test_pp_stages_1_2_4_8()
    test_auto_plan_l1_hbm_matrix()
    test_auto_plan_numa_zones_topologies()
    print("[ALL PLANNER TESTS PASSED]")
