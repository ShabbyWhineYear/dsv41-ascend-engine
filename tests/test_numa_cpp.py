"""Bit-exactness & topology tests for libdsv41_mxfp4.so (runs on both x86_64 and ARM64, no NPU required)."""
from __future__ import annotations

import ctypes
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

def resolve_so_path() -> str:
    env_p = os.environ.get("DSV41_LIB_PATH")
    if env_p and os.path.exists(env_p):
        return env_p
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "build", "libdsv41_mxfp4.so"))

HIDDEN = 5120
INTER = 2304
K_BLKS_H = HIDDEN // 32
K_BLKS_I = INTER // 32
E2M1_X2 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.int8)


def build_fp8_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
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


def dequant_mxfp4_np(w_u8: np.ndarray, s_u8: np.ndarray) -> np.ndarray:
    lo = E2M1_X2[(w_u8 & 0x0F)].astype(np.float32) * 0.5
    hi = E2M1_X2[((w_u8 >> 4) & 0x0F)].astype(np.float32) * 0.5
    w = np.stack([lo, hi], axis=-1).reshape(w_u8.shape[0], -1)
    sf = np.where(s_u8 == 0, 0.0, np.ldexp(1.0, s_u8.astype(np.int32) - 127)).astype(np.float32)
    return (w.reshape(w_u8.shape[0], -1, 32) * sf[:, :, None]).reshape(w_u8.shape[0], -1)


def ref_expert_forward(x: np.ndarray, w1: np.ndarray, s1: np.ndarray, w3: np.ndarray, s3: np.ndarray, w2: np.ndarray, s2: np.ndarray, lim: float = 10.0) -> np.ndarray:
    wf1 = dequant_mxfp4_np(w1, s1)
    wf3 = dequant_mxfp4_np(w3, s3)
    wf2 = dequant_mxfp4_np(w2, s2)
    g = x @ wf1.T
    u = x @ wf3.T
    if lim > 0.0:
        g = np.minimum(g, lim)
        u = np.clip(u, -lim, lim)
    h = (g / (1.0 + np.exp(-g))) * u
    return h @ wf2.T


def load_raw_lib() -> ctypes.CDLL:
    so = resolve_so_path()
    assert os.path.exists(so), f"Missing {so} - run `make` first!"
    lib = ctypes.CDLL(so)
    lib.dsv41_set_cpu_config.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.dsv41_get_topology_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.dsv41_get_topology_info.restype = ctypes.c_int
    lib.dsv41_pool_init_v4.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.dsv41_pool_shutdown.argtypes = []
    lib.dsv41_pool_load_expert.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.dsv41_moe_forward_b1.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
    lib.dsv41_moe_forward_batch.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
    lib.dsv41_unpack_slot_w8a16.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.dsv41_cold_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.dsv41_cold_sync.argtypes = []
    lib.dsv41_cold_dump_slot.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.dsv41_cold_fetch_batch.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.dsv41_hc_sinkhorn.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.dsv41_engram_open.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int]
    lib.dsv41_engram_lookup.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    return lib


def test_topology_and_mxfp4_kernels():
    lib = load_raw_lib()
    n_phys = ctypes.c_int(0)
    cpn = ctypes.c_int(0)
    n_workers = ctypes.c_int(0)
    n_cpus = ctypes.c_int(0)
    arm_dp = lib.dsv41_get_topology_info(
        ctypes.byref(n_phys), ctypes.byref(cpn), ctypes.byref(n_workers), ctypes.byref(n_cpus)
    )
    print(f"[TOPO] n_phys={n_phys.value} cpn={cpn.value} workers={n_workers.value} cpus={n_cpus.value} arm_dotprod={arm_dp}")
    assert n_phys.value >= 1 and cpn.value >= 1 and n_workers.value == 8 * cpn.value

    z4 = np.array([4, 5, 6, 7], dtype=np.int32)
    z2 = np.array([5, 6], dtype=np.int32)
    assert lib.dsv41_pool_init_v4(4, 2, 1, z4.ctypes.data, z2.ctypes.data) == 0

    try:
        rng = np.random.default_rng(42)
        experts = []
        # Load 3 experts across Zone-8 (slot 0), Zone-4 (slot 4), Zone-2 (slot 6)
        slot_targets = [0, 4, 6]
        for idx, slot in enumerate(slot_targets):
            w1 = rng.integers(0, 256, size=(INTER, HIDDEN // 2), dtype=np.uint8)
            s1 = rng.integers(120, 126, size=(INTER, K_BLKS_H), dtype=np.uint8)
            w3 = rng.integers(0, 256, size=(INTER, HIDDEN // 2), dtype=np.uint8)
            s3 = rng.integers(120, 126, size=(INTER, K_BLKS_H), dtype=np.uint8)
            w2 = rng.integers(0, 256, size=(HIDDEN, INTER // 2), dtype=np.uint8)
            s2 = rng.integers(120, 126, size=(HIDDEN, K_BLKS_I), dtype=np.uint8)
            rc = lib.dsv41_pool_load_expert(
                slot, 0, idx,
                w1.ctypes.data, s1.ctypes.data, w3.ctypes.data, s3.ctypes.data, w2.ctypes.data, s2.ctypes.data,
            )
            assert rc == 0
            experts.append((w1, s1, w3, s3, w2, s2))

        # 1. Test FORWARD_B1 combining Zone-8 + Zone-4 + Zone-2
        x = rng.standard_normal((1, HIDDEN)).astype(np.float32) * 0.2
        sids = np.array(slot_targets, dtype=np.int32)
        rws = np.array([0.5, 0.3, 0.2], dtype=np.float32)
        y_cpp = np.zeros((1, HIDDEN), dtype=np.float32)
        assert lib.dsv41_moe_forward_b1(x.ctypes.data, sids.ctypes.data, rws.ctypes.data, 3, ctypes.c_float(10.0), y_cpp.ctypes.data) == 0

        y_ref = sum(rws[i] * ref_expert_forward(x, *experts[i], lim=10.0) for i in range(3))
        cos_b1 = float(np.dot(y_cpp.ravel(), y_ref.ravel()) / (np.linalg.norm(y_cpp) * np.linalg.norm(y_ref) + 1e-12))
        print(f"[MXFP4-B1] cosine={cos_b1:.6f}")
        assert cos_b1 > 0.9995, f"B1 cosine too low: {cos_b1}"

        # 2. Test FORWARD_BATCH (B=5) combining Zone-8 + Zone-4 + Zone-2
        xb = rng.standard_normal((5, HIDDEN)).astype(np.float32) * 0.2
        sids_b = np.tile(sids[None, :], (5, 1)).astype(np.int32)
        rws_b = np.tile(rws[None, :], (5, 1)).astype(np.float32)
        yb_cpp = np.zeros((5, HIDDEN), dtype=np.float32)
        assert lib.dsv41_moe_forward_batch(5, xb.ctypes.data, sids_b.ctypes.data, rws_b.ctypes.data, 3, ctypes.c_float(10.0), yb_cpp.ctypes.data) == 0
        yb_ref = sum(rws[i] * ref_expert_forward(xb, *experts[i], lim=10.0) for i in range(3))
        cos_b5 = float(np.dot(yb_cpp.ravel(), yb_ref.ravel()) / (np.linalg.norm(yb_cpp) * np.linalg.norm(yb_ref) + 1e-12))
        print(f"[MXFP4-B5] cosine={cos_b5:.6f}")
        assert cos_b5 > 0.9995, f"B5 cosine too low: {cos_b5}"

        # 3. Test UNPACK_W8A16 bit-exactness on Zone-8 slot 0
        up_w13 = np.empty((2 * INTER, HIDDEN), dtype=np.int8)
        up_s13 = np.empty((2 * INTER, K_BLKS_H), dtype=np.uint16)
        up_w2 = np.empty((HIDDEN, INTER), dtype=np.int8)
        up_s2 = np.empty((HIDDEN, K_BLKS_I), dtype=np.uint16)
        assert lib.dsv41_unpack_slot_w8a16(0, up_w13.ctypes.data, up_s13.ctypes.data, up_w2.ctypes.data, up_s2.ctypes.data) == 0
        w1, s1, w3, s3, w2, s2 = experts[0]
        exp_w1 = np.stack([E2M1_X2[w1 & 0x0F], E2M1_X2[w1 >> 4]], axis=-1).reshape(INTER, HIDDEN)
        exp_w3 = np.stack([E2M1_X2[w3 & 0x0F], E2M1_X2[w3 >> 4]], axis=-1).reshape(INTER, HIDDEN)
        exp_w2 = np.stack([E2M1_X2[w2 & 0x0F], E2M1_X2[w2 >> 4]], axis=-1).reshape(HIDDEN, INTER)
        assert np.array_equal(up_w13[:INTER], exp_w1)
        assert np.array_equal(up_w13[INTER:], exp_w3)
        assert np.array_equal(up_w2, exp_w2)
        print("[UNPACK-W8A16] bit-exact=True")

        # 4. Test cold dump + cold fetch roundtrip (verifies cold_experts.bin roundtrip across any CPN!)
        with tempfile.TemporaryDirectory() as td:
            cpath = os.path.join(td, "cold_test.bin").encode()
            assert lib.dsv41_cold_open(cpath, 1) == 0
            assert lib.dsv41_cold_dump_slot(0, 0) == 0
            assert lib.dsv41_cold_sync() == 0
            assert lib.dsv41_cold_open(cpath, 0) == 0
            cidxs = np.array([0], dtype=np.int32)
            dslots = np.array([1], dtype=np.int32)
            assert lib.dsv41_cold_fetch_batch(1, cidxs.ctypes.data, dslots.ctypes.data) == 0
            y_rt = np.zeros((1, HIDDEN), dtype=np.float32)
            s_one = np.array([1], dtype=np.int32)
            r_one = np.array([1.0], dtype=np.float32)
            y_orig = np.zeros((1, HIDDEN), dtype=np.float32)
            s_zero = np.array([0], dtype=np.int32)
            assert lib.dsv41_moe_forward_b1(x.ctypes.data, s_zero.ctypes.data, r_one.ctypes.data, 1, ctypes.c_float(10.0), y_orig.ctypes.data) == 0
            assert lib.dsv41_moe_forward_b1(x.ctypes.data, s_one.ctypes.data, r_one.ctypes.data, 1, ctypes.c_float(10.0), y_rt.ctypes.data) == 0
            assert np.array_equal(y_orig, y_rt), "Cold dump/fetch mismatch!"
            print("[COLD-STORE] bit-exact roundtrip=True")

        # 5. Test Sinkhorn-20 C++ kernel
        mixes = rng.standard_normal((4, 24)).astype(np.float32)
        hscale = np.array([0.3, 0.4, 0.5], dtype=np.float32)
        hbase = rng.standard_normal(24).astype(np.float32) * 0.1
        pre = np.empty((4, 4), dtype=np.float32)
        post = np.empty((4, 4), dtype=np.float32)
        comb = np.empty((4, 4, 4), dtype=np.float32)
        lib.dsv41_hc_sinkhorn(4, mixes.ctypes.data, hscale.ctypes.data, hbase.ctypes.data, 20, ctypes.c_float(1e-6), pre.ctypes.data, post.ctypes.data, comb.ctypes.data)
        # Doubly stochastic check: row sums & col sums == 1.0
        assert np.allclose(comb.sum(axis=-1), 1.0, atol=1e-4)
        assert np.allclose(comb.sum(axis=-2), 1.0, atol=1e-4)
        print("[SINKHORN-20] doubly-stochastic=True")

        # 6. Test 32-thread parallel EngramPool (incl. e=0 and e=255 scale edge cases!)
        fp8_lut = build_fp8_lut()
        with tempfile.TemporaryDirectory() as td:
            epath = os.path.join(td, "engram_test.bin")
            n_vocab = 256
            hd = 256
            sc = hd // 32
            ew = rng.integers(0, 256, size=(n_vocab, hd), dtype=np.uint8)
            es = rng.integers(118, 134, size=(n_vocab, sc), dtype=np.uint8)
            es[0, :] = 0    # subnormal edge case
            es[1, :] = 255  # NaN/zero mask edge case
            w_off = 4096
            s_off = w_off + ew.nbytes
            with open(epath, "wb") as f:
                f.write(b"\x00" * w_off)
                f.write(ew.tobytes())
                f.write(es.tobytes())
            assert lib.dsv41_engram_open(0, epath.encode(), w_off, s_off, hd) == 0
            rids = np.array([0, 1, 2, 17, 255, -1, 42, 99] * 64, dtype=np.int64)
            out_cpp = np.empty((len(rids), hd), dtype=np.float32)
            assert lib.dsv41_engram_lookup(0, rids.ctypes.data, len(rids), out_cpp.ctypes.data) == 0
            out_ref = np.zeros_like(out_cpp)
            for i, rid in enumerate(rids):
                if rid < 0:
                    continue
                for b in range(sc):
                    e = int(es[rid, b])
                    sf = 0.0 if e == 255 else (math.ldexp(1.0, -127) if e == 0 else math.ldexp(1.0, e - 127))
                    out_ref[i, b * 32 : (b + 1) * 32] = fp8_lut[ew[rid, b * 32 : (b + 1) * 32]] * sf
            maxdiff = float(np.max(np.abs(out_cpp - out_ref)))
            print(f"[ENGRAM-32T] nrows={len(rids)} maxdiff={maxdiff:.2e}")
            assert maxdiff == 0.0
    finally:
        lib.dsv41_pool_shutdown()
    print("[ALL C++ DYNAMIC-NUMA KERNEL TESTS PASSED]")


if __name__ == "__main__":
    test_topology_and_mxfp4_kernels()
