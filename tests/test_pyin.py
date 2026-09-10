"""Unit tests for the PYIN tracker + hybrid helpers in rvc/lib/predictors/f0.py.

No torch model, no Applio pipeline import (rvc.infer.pipeline cannot be imported
on every CPU). f0.py is loaded through importlib with torchcrepe / torchfcpe
stubbed exactly as ai_council/benchmark.py does.

Run:  python3 -m pytest tests/test_pyin.py -q
  or  OMP_NUM_THREADS=1 python3 tests/test_pyin.py [path/to/f0.py]
"""

import ast
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import warnings

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = "/home/dhaya-28/Music/rmvpe_project/Applio-fork"
PROJ = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)  # for rvc.lib.predictors.RMVPE (torch-only, imports fine)
for name in ("torchcrepe",):
    sys.modules.setdefault(name, types.ModuleType(name))
tf = types.ModuleType("torchfcpe")
tf.spawn_infer_model_from_pt = lambda *a, **k: None
sys.modules.setdefault("torchfcpe", tf)

_argv_target = sys.argv[1] if __name__ == "__main__" and len(sys.argv) > 1 else None
SRC = _argv_target or os.path.join(ROOT, "rvc", "lib", "predictors", "f0.py")
spec = importlib.util.spec_from_file_location("f0mod", SRC)
f0mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f0mod)
os.chdir(tempfile.mkdtemp())  # no assets/config.json -> defaults

SR, HOP = 16000, 160
P = f0mod.PYIN(settings={})


def tone(f, dur, harmonics=1, sr=SR):
    t = np.arange(int(round(dur * sr))) / sr
    y = sum(np.sin(2 * np.pi * f * (k + 1) * t) for k in range(harmonics))
    return (0.5 * y / harmonics).astype(np.float32)


def cents(a, b):
    return 1200.0 * np.log2(a / b)


def rpa50(f0, ref):
    v = f0 > 0
    return float((np.abs(cents(f0[v], ref)) < 50).mean()) if v.any() else 0.0


def noise(kind="white", n=24000, seed=0):
    rng = np.random.default_rng(seed)
    white = (0.3 * rng.standard_normal(n)).astype(np.float32)
    if kind == "white":
        return white
    brown = np.cumsum(white.astype(np.float64))
    brown -= brown.mean()
    return (0.3 * brown / np.max(np.abs(brown))).astype(np.float32)


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _git_show(rel):
    return subprocess.run(
        ["git", "show", f"rmvpe-guide-v2:{rel}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout


def _def_source(src, name):
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name:
            return ast.get_source_segment(src, node)
    return None


# ---------------------------------------------------------------------------
# 1. regression: nothing else in f0.py changed
# ---------------------------------------------------------------------------
def test_import_regression_other_classes():
    for n in (
        "RMVPE",
        "CREPE",
        "FCPE",
        "load_high_register_settings",
        "HIGH_REGISTER_DEFAULTS",
        "_contiguous_runs",
        "_frame_rms",
        # new exports
        "PYIN",
        "PYIN_DEFAULTS",
        "PYIN_CHUNK_CONTEXT_S",
        "load_pyin_settings",
        "F0_METHODS",
        "HYBRID_AGREE_CENTS",
        "HYBRID_PYIN_LOW_MAX_HZ",
        "parse_hybrid_method",
        "combine_hybrid_f0",
    ):
        assert hasattr(f0mod, n), n
    assert f0mod.HIGH_REGISTER_DEFAULTS["low_comb_abs"] == 10000.0
    assert f0mod.load_high_register_settings() == f0mod.HIGH_REGISTER_DEFAULTS
    assert f0mod.HYBRID_PYIN_LOW_MAX_HZ == f0mod.HIGH_REGISTER_DEFAULTS["low_stock_max"]
    assert (
        str(inspect.signature(f0mod.CREPE.get_f0))
        == "(self, x, f0_min=50, f0_max=1100, p_len=None, model='full')"
    )
    now = open(SRC, encoding="utf-8").read()
    orig = _git_show("rvc/lib/predictors/f0.py")
    assert orig, "git show rmvpe-guide-v2:rvc/lib/predictors/f0.py failed"
    for n in (
        "RMVPE",
        "CREPE",
        "FCPE",
        "load_high_register_settings",
        "_contiguous_runs",
        "_frame_rms",
    ):
        assert _def_source(now, n) == _def_source(orig, n), f"{n} source changed"


# ---------------------------------------------------------------------------
# 2-3. defaults, geometry, validation
# ---------------------------------------------------------------------------
def test_defaults_and_geometry():
    q = f0mod.PYIN(device="cuda:0", settings={})
    assert (
        q.fmin,
        q.fmax,
        q.frame_ms,
        q.upsample,
        q.aperiodicity_max,
        q.resolution,
        q.chunk_seconds,
        q.min_rms_rel_db,
        q.min_rms_db,
    ) == (30, 4200, 128, 3, 0.2, 0.1, 30, -45, -60)
    assert set(f0mod.PYIN_DEFAULTS) == {
        "fmin",
        "fmax",
        "frame_ms",
        "upsample",
        "aperiodicity_max",
        "resolution",
        "chunk_seconds",
        "min_rms_rel_db",
        "min_rms_db",
    }
    off = f0mod.PYIN(settings={"min_rms_rel_db": None, "min_rms_db": -300})
    assert off.min_rms_rel_db == -np.inf and off.min_rms_db == -np.inf
    assert q.analysis_rate == 48000
    fl = f0mod.PYIN._frame_length
    assert fl(128, 48000, 30) == 8192
    assert fl(64, 48000, 30) == 4096
    assert fl(20, 48000, 30) == 4096  # 1024 -> need 3200 -> 4096
    assert fl(128, 48000, 80) == 8192
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = f0mod.PYIN(settings={"frame_ms": 20}).get_f0(tone(440, 1.0))
    assert out.shape == (100,)


def test_constructor_validation():
    assert raises(lambda: f0mod.PYIN(settings={"fmin": 5000, "fmax": 4200}))
    assert raises(lambda: f0mod.PYIN(settings={"fmax": 30000}))
    assert raises(lambda: f0mod.PYIN(settings={"frame_ms": 0}))
    assert raises(lambda: f0mod.PYIN(settings={"resolution": 0}))
    assert raises(lambda: f0mod.PYIN(settings={"resolution": -0.1}))
    assert f0mod.PYIN(settings={"upsample": 0}).upsample == 1
    x = tone(440, 0.5)
    assert P.get_f0(x, f0_min=80.0).shape == (50,)
    assert raises(lambda: P.get_f0(x, f0_min=50, f0_max=30000))


def test_narrow_override_band_is_validated():
    # librosa 0.11 needs n_pitch_bins >= its transition width (41 bins = 4
    # semitones at resolution 0.1 / 10 ms hop) and otherwise raises an opaque
    # ParameterError; _check_range replicates the arithmetic -> ValueError.
    x = tone(440, 0.5)
    for fmin, fmax in (
        (1000.0, 1001.0),
        (100.0, 100.5),
        (4100.0, 4200.0),
        (7000.0, 8000.0),
        (2000.0, 2200.0),
        (400.0, 424.0),
        (30.0, 32.0),
        (440.0, 440.0 * 2 ** (3.9 / 12)),
    ):
        assert raises(lambda: P.get_f0(x, f0_min=fmin, f0_max=fmax)), (fmin, fmax)
    # 41 bins (4 semitones) and wider work
    for fmin, fmax in (
        (440.0, 440.0 * 2 ** (4.1 / 12)),
        (5000.0, 8000.0),
        (300.0, 600.0),
    ):
        assert P.get_f0(x, f0_min=fmin, f0_max=fmax).shape == (50,), (fmin, fmax)
    assert raises(lambda: f0mod.PYIN(settings={"fmin": 400.0, "fmax": 424.0}))
    # wide bands still fine (window bumped for a 10 Hz floor)
    r = P.get_f0(x, f0_min=10.0, f0_max=24000.0)
    assert r.shape == (50,) and abs(cents(np.median(r[r > 0]), 440.0)) < 20


# ---------------------------------------------------------------------------
# 4-6. length / dtype / p_len / short / unvoiced contract
# ---------------------------------------------------------------------------
def test_length_dtype_p_len():
    for L in (16000, 16001, 16159, 16160, 24000):
        f0 = P.get_f0(tone(440, L / SR)[:L])
        assert f0.shape == (L // HOP,), (L, f0.shape)
        assert f0.dtype == np.float64 and f0.ndim == 1 and np.all(np.isfinite(f0))
    x = tone(440, 1.5)
    base = P.get_f0(x)
    assert len(base) == 150
    assert np.array_equal(P.get_f0(x, p_len=150), base)
    r90 = P.get_f0(x, p_len=90)
    assert len(r90) == 90 and np.array_equal(r90, base[:90])
    r300 = P.get_f0(x, p_len=300)
    assert len(r300) == 300 and np.all(r300[150:] == 0.0) and np.all(r300[:150] > 0)
    assert np.array_equal(
        P.get_f0(x, 50, 1100, 150), P.get_f0(x, f0_min=50, f0_max=1100, p_len=150)
    )
    import torch

    assert np.array_equal(P.get_f0(torch.from_numpy(x)), base)


def test_short_and_empty():
    assert np.array_equal(P.get_f0(np.zeros(800, np.float32)), np.zeros(5))
    assert P.get_f0(np.zeros(100, np.float32)).shape == (0,)
    assert P.get_f0(np.zeros(0, np.float32)).shape == (0,)
    assert np.array_equal(P.get_f0(np.zeros(0, np.float32), p_len=7), np.zeros(7))
    assert P.get_f0(np.zeros(1, np.float32)).shape == (0,)
    assert P.get_f0(tone(440, 0.05)).shape == (5,)


def test_unvoiced_is_zero_not_nan():
    z = P.get_f0(np.zeros(24000, np.float32))
    assert z.shape == (150,) and np.all(z == 0.0) and not np.isnan(z).any()
    x = np.concatenate([tone(440, 1.0), np.zeros(SR, np.float32), tone(440, 1.0)])
    f0 = P.get_f0(x)
    assert len(f0) == 300 and not np.isnan(f0).any()
    assert np.mean(f0[110:190] > 0) == 0.0, "silence must be exactly unvoiced"
    assert np.mean(f0[10:90] > 0) > 0.9 and np.mean(f0[210:290] > 0) > 0.9


# ---------------------------------------------------------------------------
# 7-9. accuracy on synthetic notes
# ---------------------------------------------------------------------------
def test_low_note_C1():
    ref = 32.703
    f0 = P.get_f0(tone(ref, 3.0, harmonics=12))[15:-15]
    v = f0 > 0
    assert v.mean() >= 0.95, v.mean()
    assert abs(cents(np.median(f0[v]), ref)) < 40
    assert rpa50(f0, ref) >= 0.95


def test_high_note_E7_via_upsampling():
    ref = 2637.02
    x = tone(ref, 2.0, harmonics=3)
    f0 = P.get_f0(x)[15:-15]
    v = f0 > 0
    assert v.mean() >= 0.90, v.mean()
    assert rpa50(f0, ref) >= 0.95
    err48 = np.median(np.abs(cents(f0[v], ref)))
    assert err48 < 15, err48
    f1 = f0mod.PYIN(settings={"upsample": 1}).get_f0(x)[15:-15]
    v1 = f1 > 0
    err16 = np.median(np.abs(cents(f1[v1], ref))) if v1.any() else np.inf
    print(f"info E7 median |cents| error: 48 kHz {err48:.2f} vs 16 kHz {err16:.2f}")
    assert err16 > 4 * err48, (err16, err48)


def test_vibrato_tracks():
    t = np.arange(2 * SR) / SR
    inst = 440.0 * 2 ** (50.0 / 1200.0 * np.sin(2 * np.pi * 6.0 * t))
    x = (0.5 * np.sin(2 * np.pi * np.cumsum(inst) / SR)).astype(np.float32)
    f0 = P.get_f0(x)
    ref = inst[np.arange(len(f0)) * HOP]
    core = slice(15, -15)
    v = f0[core] > 0
    assert v.mean() >= 0.95, v.mean()
    ok = np.abs(cents(f0[core][v], ref[core][v])) < 50
    assert ok.mean() >= 0.95, ok.mean()


# ---------------------------------------------------------------------------
# 10-11. CMND-min voicing gate
# ---------------------------------------------------------------------------
def test_noise_unvoiced_via_cmnd():
    white, brown = noise("white"), noise("brown")
    assert np.mean(P.get_f0(white) > 0) < 0.05
    assert np.mean(P.get_f0(brown) > 0) < 0.05
    P_off = f0mod.PYIN(settings={"aperiodicity_max": 0.0})  # gate disabled
    assert np.mean(P_off.get_f0(white) > 0) > 0.2
    ap = P._cmnd_min(tone(440, 1.5), 150, 30.0, 4200.0)
    assert ap.shape == (150,) and ap.max() < 0.01, ap.max()
    ap_noise = P._cmnd_min(white, 150, 30.0, 4200.0)
    assert ap_noise.min() > 0.5, ap_noise.min()
    # band too narrow for a single lag (lo == hi == 3) -> all unvoiced
    assert np.array_equal(P._cmnd_min(white, 150, 4100.0, 4200.0), np.ones(150))
    # the gate window never drops below two periods of fmin + 2: a 0.5 ms
    # frame_ms still gates (and keeps) C1 instead of returning all-ones
    tiny = f0mod.PYIN(settings={"frame_ms": 0.5})
    ap = tiny._cmnd_min(tone(32.703, 1.5, 12), 150, 30.0, 4200.0)
    assert ap.max() < 0.05, ap.max()
    assert tiny._cmnd_min(white, 150, 30.0, 4200.0).min() > 0.5


def _load_reference_tracker():
    # pyin_tracker.py sets a global warnings "ignore" filter at import; keep
    # that side effect out of the other tests.
    with warnings.catch_warnings():
        path = os.path.join(PROJ, "ai_council", "trackers", "pyin_tracker.py")
        s = importlib.util.spec_from_file_location("pyin_tracker_ref", path)
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
    return m


def test_cmnd_equals_reference_all_frames():
    ref = _load_reference_tracker()
    rt = ref.PYIN(gate="cmnd", gate_thr=0.2)
    for x in (tone(440, 1.5), noise("white"), tone(32.7, 1.5, 12)):
        a = P._cmnd_min(x, 150, 30.0, 4200.0)
        b = rt._cmnd_min(x, np.arange(150), 2048)
        assert np.allclose(a, b, atol=1e-9), np.max(np.abs(a - b))
    x = tone(440, 1.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = rt.get_f0(x)
    assert np.allclose(P.get_f0(x), r, rtol=1e-6)


# ---------------------------------------------------------------------------
# 12-13. chunking, warnings
# ---------------------------------------------------------------------------
def test_chunking_is_transparent():
    t = np.arange(40 * SR) / SR
    inst = 110.0 * 2 ** (3.0 * t / 40.0)  # 110 -> 880 Hz glide
    x = (0.5 * np.sin(2 * np.pi * np.cumsum(inst) / SR)).astype(np.float32)
    a = f0mod.PYIN(settings={"chunk_seconds": 10}).get_f0(x)
    b = f0mod.PYIN(settings={"chunk_seconds": 1e9}).get_f0(x)
    assert len(a) == len(b) == 4000
    differ = np.mean(a != b)
    print(f"info chunking: {100 * differ:.3f}% frames differ")
    assert differ < 0.005, differ
    assert np.mean(b > 0) > 0.95


def test_no_warnings_emitted():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        P.get_f0(tone(440, 1.0))
        P.get_f0(np.zeros(800, np.float32))
        f0mod.PYIN(settings={"frame_ms": 20}).get_f0(tone(440, 1.0))


# ---------------------------------------------------------------------------
# 14. config loader
# ---------------------------------------------------------------------------
def test_config_loader():
    here = os.getcwd()
    D = f0mod.PYIN_DEFAULTS

    def in_tmp(payload):
        d = tempfile.mkdtemp()
        os.chdir(d)
        if payload is not None:
            os.makedirs("assets")
            with open(os.path.join("assets", "config.json"), "w") as f:
                f.write(payload)
        return f0mod.load_pyin_settings()

    try:
        assert in_tmp(None) == D
        s = in_tmp(json.dumps({"pyin": {"frame_ms": 64}}))
        assert s["frame_ms"] == 64 and {k: s[k] for k in D if k != "frame_ms"} == {
            k: D[k] for k in D if k != "frame_ms"
        }
        q = f0mod.PYIN()  # settings=None -> reads config.json in cwd
        assert q.frame_ms == 64 and q._frame_length(q.frame_ms, 48000, q.fmin) == 4096
        assert in_tmp("{not json") == D
        assert in_tmp(json.dumps({"pyin": "junk"})) == D
        assert in_tmp(json.dumps({"rmvpe_high_register": {"enabled": True}})) == D
    finally:
        os.chdir(here)


# ---------------------------------------------------------------------------
# 15-17. hybrid
# ---------------------------------------------------------------------------
def test_hybrid_parse():
    ph = f0mod.parse_hybrid_method
    assert ph("rmvpe") is None and ph("crepe-tiny") is None and ph("pyin") is None
    assert ph("hybrid[rmvpe+pyin]") == ["rmvpe", "pyin"]
    assert ph("hybrid[crepe+rmvpe+fcpe]") == ["crepe", "rmvpe", "fcpe"]
    assert ph(" hybrid[rmvpe+pyin] ") == ["rmvpe", "pyin"]
    for bad in (
        "hybrid[rmvpe]",
        "hybrid[rmvpe+rmvpe]",
        "hybrid[rmvpe+nope]",
        "hybrid[rmvpe+pyin",
        "hybrid[]",
        "hybrid[+]",
        "hybridx",
        "hybrid[hybrid[a+b]+pyin]",
    ):
        assert raises(lambda: ph(bad)), bad


def _bench_bridged(a, b, K=8, gate=150.0):
    """Reference of the shipped 2-member rule (rmvpe, pyin): agree -> log-mean;
    both voiced but disagreeing -> pyin if < 262 Hz else rmvpe; single voiced ->
    that value; then pyin-as-voicing-authority: rmvpe-only frames survive only
    if a pyin-voiced frame within K frames agrees within `gate` cents."""
    n = min(len(a), len(b))
    a = np.nan_to_num(np.asarray(a, float)[:n])
    b = np.nan_to_num(np.asarray(b, float)[:n])
    both = (a > 0) & (b > 0)
    c = np.full(n, 1e9)
    c[both] = np.abs(1200 * np.log2(a[both] / b[both]))
    agree = both & (c < gate)
    lm = np.where(
        both,
        2 ** ((np.log2(np.maximum(a, 1e-9)) + np.log2(np.maximum(b, 1e-9))) / 2),
        0.0,
    )
    pick = np.where(b < 262.0, b, a)
    out = np.where(agree, lm, np.where(both, pick, np.where(a > 0, a, b)))
    pidx = np.where(b > 0)[0]
    for i in np.where((out > 0) & ~(b > 0))[0]:
        ok = False
        if pidx.size:
            j = pidx[np.argmin(np.abs(pidx - i))]
            # nearest on either side
            cands = set([j])
            ins = np.searchsorted(pidx, i)
            for side in (ins - 1, ins):
                if 0 <= side < pidx.size:
                    cands.add(pidx[side])
            for jj in cands:
                if abs(jj - i) <= K and abs(1200 * np.log2(out[i] / b[jj])) < gate:
                    ok = True
        if not ok:
            out[i] = 0.0
    return out


def test_hybrid_combine_rule():
    C = f0mod.combine_hybrid_f0
    a = np.array([440.0, 440.0, 110.0, 880.0, 0.0, 0.0])
    b = np.array([442.0, 220.0, 55.0, 0.0, 300.0, 0.0])
    h = C([a, b], ["rmvpe", "pyin"])
    assert h.dtype == np.float64 and not np.isnan(h).any()
    assert abs(h[0] - np.sqrt(440 * 442)) < 1e-9
    assert h[1] == 220.0 and h[2] == 55.0
    # index 3: rmvpe-only 880 Hz with no agreeing pyin frame within 8 -> vetoed
    assert h[3] == 0.0 and h[4] == 300.0 and h[5] == 0.0
    assert C([np.array([600.0]), np.array([1200.0])], ["rmvpe", "pyin"])[0] == 600.0
    assert C([np.array([300.0]), np.array([600.0])], ["crepe", "rmvpe"])[0] == 300.0
    three = ["crepe", "rmvpe", "pyin"]
    g = C([np.array([440.0]), np.array([441.0]), np.array([220.0])], three)[0]
    assert abs(g - np.sqrt(440 * 441)) < 1e-9  # pyin outvoted
    assert (
        C([np.array([440.0]), np.array([880.0]), np.array([220.0])], three)[0] == 220.0
    )
    assert (
        C([np.array([440.0]), np.array([880.0]), np.array([1000.0])], three)[0] == 440.0
    )
    assert C([np.zeros(1), np.zeros(1), np.zeros(1)], three)[0] == 0.0
    # equivalence with the bridged reference on random tracks
    for seed in range(5):
        rng = np.random.default_rng(seed)
        n = 2000
        a = 2 ** rng.uniform(np.log2(30), np.log2(4000), n)
        b = a * 2 ** (rng.normal(0, 0.02, n))
        oct_ = rng.random(n) < 0.2
        b[oct_] *= np.where(rng.random(oct_.sum()) < 0.5, 0.5, 2.0)
        a[rng.random(n) < 0.3] = 0.0
        b[rng.random(n) < 0.3] = 0.0
        assert np.allclose(C([a, b], ["rmvpe", "pyin"]), _bench_bridged(a, b)), seed


def test_hybrid_bridged_voicing():
    C = f0mod.combine_hybrid_f0
    n = 60
    a = np.zeros(n)
    b = np.zeros(n)
    # pyin holds 440 Hz on frames 10-29, rmvpe holds 440 Hz on frames 8-33
    b[10:30] = 440.0
    a[8:34] = 440.0
    # rmvpe alone hallucinates 300 Hz in a "breath" region 45-58, far from pyin
    a[45:59] = 300.0
    h = C([a, b], ["rmvpe", "pyin"])
    assert np.all(h[10:30] > 0)  # pyin-voiced frames voiced
    assert np.all(h[8:10] == 440.0) and np.all(
        h[30:34] == 440.0
    )  # bridged transition frames kept
    assert np.all(h[45:59] == 0.0)  # isolated rmvpe-only voicing vetoed
    assert np.all(h[:8] == 0.0) and np.all(h[34:45] == 0.0)
    # rmvpe-only frames within 8 of pyin but an OCTAVE off are vetoed
    a2 = a.copy()
    a2[30:34] = 880.0
    h2 = C([a2, b], ["rmvpe", "pyin"])
    assert np.all(h2[30:34] == 0.0)
    # beyond the bridge window (9+ frames) even agreeing rmvpe-only frames are vetoed
    a3 = np.zeros(n)
    b3 = np.zeros(n)
    b3[10:20] = 440.0
    a3[10:31] = 440.0
    h3 = C([a3, b3], ["rmvpe", "pyin"])
    assert np.all(h3[20:28] == 440.0) and np.all(h3[29:31] == 0.0)
    # bridge disabled -> union voicing (old behaviour)
    h4 = C([a, b], ["rmvpe", "pyin"], bridge_frames=0)
    assert np.all(h4[45:59] == 300.0)
    # no pyin member -> union voicing untouched
    h5 = C([a, b], ["crepe", "rmvpe"])
    assert np.all(h5[45:59] == 300.0)


def test_hybrid_lengths():
    C = f0mod.combine_hybrid_f0
    n = 100
    a = np.full(n + 1, 440.0)
    b = np.full(n, 441.0)
    assert len(C([a, b], ["rmvpe", "pyin"])) == n
    assert len(C([a, b], ["rmvpe", "pyin"], p_len=n)) == n
    r = C([a, b], ["rmvpe", "pyin"], p_len=n + 5)
    assert len(r) == n + 5 and np.all(r[n:] == 0.0)
    r = C([a, b], ["rmvpe", "pyin"], p_len=n - 5)
    assert len(r) == n - 5 and np.allclose(r, np.sqrt(440 * 441))


def test_speed_indicative():
    for sec in (3.0, 30.0):
        x = tone(330, sec)
        t0 = time.time()
        P.get_f0(x)
        dt = time.time() - t0
        print(f"info speed: {sec:.0f} s audio -> {dt:.2f} s ({sec / dt:.2f}x realtime)")


# ---------------------------------------------------------------------------
# 19-26. adversarial review: caller contracts, edge inputs, alignment
# ---------------------------------------------------------------------------
def _coarse_pipeline(f0, f0_min=50.0, f0_max=1100.0):
    # verbatim quantiser from rvc/infer/pipeline.py Pipeline.get_f0 tail
    f0_mel_min = 1127 * np.log(1 + f0_min / 700)
    f0_mel_max = 1127 * np.log(1 + f0_max / 700)
    f0_mel = 1127 * np.log(1 + f0 / 700)
    f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (
        f0_mel_max - f0_mel_min
    ) + 1
    f0_mel[f0_mel <= 1] = 1
    f0_mel[f0_mel > 255] = 255
    return np.rint(f0_mel).astype(int)


def _coarse_extract(f0, f0_min=50.0, f0_max=1100.0, f0_bin=256):
    # verbatim from rvc/train/extract/extract.py FeatureInput.coarse_f0
    f0_mel_min = 1127 * np.log(1 + f0_min / 700)
    f0_mel_max = 1127 * np.log(1 + f0_max / 700)
    f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
    f0_mel = np.clip(
        (f0_mel - f0_mel_min) * (f0_bin - 2) / (f0_mel_max - f0_mel_min) + 1,
        1,
        f0_bin - 1,
    )
    return np.rint(f0_mel).astype(int)


def test_pipeline_padded_p_len_contract():
    # Pipeline.pipeline(): audio_pad = reflect pad of x_pad seconds, p_len =
    # len(audio_pad) // 160, then pitch[:p_len] - so len(f0) must be >= p_len
    # for every input length, and the quantiser must stay in [1, 255].
    for L in (32001, 32159, 32160, 47999, 48001):
        audio = tone(220, L / SR)[:L]
        audio_pad = np.pad(audio, (SR, SR), mode="reflect")
        p_len = audio_pad.shape[0] // HOP
        f0 = P.get_f0(audio_pad, p_len=p_len)
        assert f0.shape == (p_len,) and f0.dtype == np.float64, (L, f0.shape)
        assert np.isfinite(f0).all()
        c = _coarse_pipeline(f0.copy())
        assert c.min() >= 1 and c.max() <= 255
    x = tone(220, 1.0)
    assert P.get_f0(x, p_len=np.int64(100)).shape == (100,)
    assert P.get_f0(x, p_len=1).shape == (1,)
    assert P.get_f0(x, p_len=0).shape == (0,)


def test_extraction_lengths_and_coarse_bins():
    # FeatureInput.process_file: compute_f0(np_arr) with p_len=None, then
    # coarse_f0 - lengths are len // hop for every L, including L < hop.
    for L in (159, 160, 161, 1000, 3199, 3200, 16077):
        f0 = P.get_f0(tone(220, max(L, 1) / SR)[:L])
        assert f0.shape == (L // HOP,), (L, f0.shape)
        c = _coarse_extract(f0)
        assert len(c) == 0 or (c.min() >= 1 and c.max() <= 255)
    # Documented quantiser fact (pre-existing, f0_min/f0_max hard-coded to
    # 50/1100 in both callers): everything pyin reports below ~51 Hz lands in
    # coarse bin 1 == the unvoiced bin, everything above 1100 Hz in bin 255.
    # C1 (32.7 Hz) therefore reaches the encoder as "unvoiced"; only pitchf
    # carries it. C2 survives.
    low = np.array([32.703, 49.0, 51.0])
    assert (_coarse_pipeline(low.copy()) == 1).all()
    assert (_coarse_extract(low) == 1).all()
    assert _coarse_pipeline(np.array([0.0]))[0] == 1
    high = np.array([1100.0, 2637.0, 4186.0])
    assert (_coarse_pipeline(high.copy()) == 255).all()
    assert (_coarse_extract(high) == 255).all()
    assert _coarse_pipeline(np.array([65.4]))[0] > 1


def test_short_clips_below_frame_length():
    # frame_length 8192 @ 48 kHz == 2731 samples @ 16 kHz; everything shorter
    # (and everything < 0.2 s) must still return len // hop finite frames.
    for L in (160, 320, 800, 1600, 2730, 2731, 3199):
        f0 = P.get_f0(tone(440, L / SR)[:L])
        assert f0.shape == (L // HOP,) and np.isfinite(f0).all(), (L, f0.shape)
        assert (f0 > 0).all() and abs(cents(np.median(f0), 440.0)) < 20, (L, f0)
    assert P.get_f0(tone(440, 0.01), p_len=10).shape == (10,)
    assert P.get_f0(np.zeros(3, np.float32), p_len=4).shape == (4,)


def test_alignment_is_centred():
    # A gated tone must smear symmetrically (window half-width), never shift:
    # onset lead == offset lag within 2 frames, both <= 10 frames (8192 / 48 kHz
    # half window = 8.5 frames).
    burst = np.concatenate(
        [np.zeros(SR, np.float32), tone(440, 1.0), np.zeros(SR, np.float32)]
    )
    v = np.where(P.get_f0(burst) > 0)[0]
    lead, lag = 100 - v.min(), v.max() - 199
    assert abs(lead - lag) <= 2, (lead, lag)
    assert max(lead, lag) <= 10, (lead, lag)
    # 220 -> 440 Hz step at frame 100: both plateaus exact away from the step
    # (the Viterbi transition lag itself is the known structural weakness).
    t = np.arange(2 * SR) / SR
    inst = np.where(t < 1.0, 220.0, 440.0)
    step = (0.5 * np.sin(2 * np.pi * np.cumsum(inst) / SR)).astype(np.float32)
    f0 = P.get_f0(step)
    assert (np.abs(cents(f0[20:90], 220.0)) < 20).all()
    assert (np.abs(cents(f0[115:180], 440.0)) < 20).all()


def test_chunk_tail_non_hop_multiple():
    # chunked vs whole decoding with a 77-sample tail and a 1-frame last chunk
    # (chunk 500 frames, ctx 100; n = 1001 -> chunks [0,500) [500,1000) [1000,1001)).
    n = 1001
    L = n * HOP + 77
    t = np.arange(L) / SR
    inst = 110.0 * 2 ** (3.0 * t / t[-1])
    x = (0.5 * np.sin(2 * np.pi * np.cumsum(inst) / SR)).astype(np.float32)
    a = f0mod.PYIN(settings={"chunk_seconds": 5}).get_f0(x)
    b = f0mod.PYIN(settings={"chunk_seconds": 1e9}).get_f0(x)
    assert a.shape == b.shape == (n,)
    assert np.mean(a != b) < 0.005, np.mean(a != b)
    assert (a > 0).mean() > 0.95


def test_hybrid_nan_members_are_unvoiced():
    C = f0mod.combine_hybrid_f0
    a = np.array([440.0, np.nan, 220.0, np.nan])
    b = np.array([441.0, 300.0, np.nan, np.nan])
    r = C([a, b], ["rmvpe", "pyin"])
    assert not np.isnan(r).any()
    assert abs(r[0] - np.sqrt(440 * 441)) < 1e-9
    # index 2: rmvpe-only 220 Hz, nearest pyin frames 441/300 disagree -> vetoed
    assert r[1] == 300.0 and r[2] == 0.0 and r[3] == 0.0
    r = C([np.zeros(0), np.zeros(0)], ["rmvpe", "pyin"], p_len=5)
    assert r.shape == (5,) and (r == 0).all()


def test_non_finite_input_raises_value_error():
    # A NaN / inf sample (corrupt decode) is reported as a ValueError with the
    # "pyin:" prefix, never hidden by nan_to_num and never leaked as NaN f0.
    for bad in (np.nan, np.inf, -np.inf):
        x = tone(440, 0.5)
        x[3000] = bad
        assert raises(lambda: P.get_f0(x)), bad
    assert raises(lambda: P.get_f0(np.full(8000, np.nan, np.float32)))
    assert raises(lambda: f0mod.PYIN(settings={"upsample": 1}).get_f0(x))


def test_cmnd_gate_floor_covers_fmin_for_every_frame_ms():
    # The CMND gate's window is round(frame_ms * sr) but never less than two
    # periods of fmin + 2 samples, so its longest lag int(sr / fmin) always
    # fits: C1 / G1 stay voiced at 128 (default), 64 (fast), 32 and 20 ms.
    # (Before the floor, 32 ms gated at 62.7 Hz: C1 2 %, G1 0 % voiced.)
    for fm in (128.0, 64.0, 32.0, 20.0):
        Q = f0mod.PYIN(settings={"frame_ms": fm})
        frame = max(int(round(fm / 1000.0 * SR)), 2 * (int(SR / Q.fmin) + 2))
        assert frame // 2 - 1 >= int(SR / Q.fmin), fm
        for hz in (32.703, 49.0):
            f0 = Q.get_f0(tone(hz, 2.0, harmonics=8))[20:-20]
            assert (f0 > 0).mean() >= 0.9, (fm, hz, (f0 > 0).mean())
    # the default geometry is untouched (2048 >= 1070)
    assert max(2048, 2 * (int(SR / 30.0) + 2)) == 2048


def test_level_floor_unvoices_hum_in_pauses():
    # pyin + CMND are scale-free: a 50 Hz mains hum 40-50 dB under the notes
    # used to be a voiced 50 Hz note in the pause (rmvpe: 0 %). The level
    # floor (-45 dB relative to the loud voiced frames, -60 dBFS absolute)
    # must leave the pause unvoiced and the notes intact.
    rng = np.random.default_rng(1)
    note = tone(440.0, 1.0, harmonics=6)
    note = (0.3 / 0.5 * note).astype(np.float32)  # amp 0.3 -> -21 dBFS RMS
    for hum_amp in (1e-3, 3e-4):  # -63 / -73 dBFS
        pause = tone(50.0, 1.0)
        pause = (hum_amp / 0.5 * pause).astype(np.float32)
        pause += (1e-4 * rng.standard_normal(SR)).astype(np.float32)
        f0 = P.get_f0(np.concatenate([note, pause, note]))
        assert (f0[112:188] > 0).mean() < 0.05, (hum_amp, (f0[112:188] > 0).mean())
        assert (f0[10:90] > 0).mean() > 0.95 and (f0[210:290] > 0).mean() > 0.95
    # relative floor alone: notes at -17 dBFS RMS with a -69 dBFS hum (-52 dB)
    loud = tone(440.0, 1.0, harmonics=6)  # amp 0.5 -> ~-17 dBFS RMS
    hum = (5e-4 / 0.5 * tone(60.0, 1.0)).astype(np.float32)  # -69 dBFS
    f0 = f0mod.PYIN(settings={"min_rms_db": None}).get_f0(
        np.concatenate([loud, hum, loud])
    )
    assert (f0[112:188] > 0).mean() < 0.05, (f0[112:188] > 0).mean()
    # both floors off -> the hum is voiced again (documents the scale-freeness)
    off = f0mod.PYIN(settings={"min_rms_db": None, "min_rms_rel_db": None})
    f0 = off.get_f0(np.concatenate([loud, hum, loud]))
    assert (f0[112:188] > 0).mean() > 0.5, (f0[112:188] > 0).mean()
    # a -100 dBFS lone tone is below the absolute floor
    assert (P.get_f0(tone(440.0, 1.0) * 2e-5) > 0).mean() == 0.0
    # frames the floor keeps are exactly the CMND-gated values
    x = tone(220.0, 1.0)
    a, b = P.get_f0(x), off.get_f0(x)
    assert np.array_equal(a, b)
    # the file-relative reference does not punish an all-quiet file
    q = P.get_f0(0.01 * tone(220.0, 1.0))  # -49 dBFS
    assert (q > 0).mean() > 0.95


if __name__ == "__main__":
    fails = []
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            try:
                fn()
                print(f"PASS {name} ({time.time() - t0:.1f}s)")
            except Exception as e:  # noqa: BLE001
                print(f"FAIL {name}: {type(e).__name__}: {e}")
                fails.append(name)
    print(f"\n{len(fails)} failures", fails)
    sys.exit(1 if fails else 0)
