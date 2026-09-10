import os
import re
import json
import torch
import numpy as np
import librosa

from rvc.lib.predictors.RMVPE import RMVPE0Predictor

# Defaults for the "rmvpe_high_register" section of assets/config.json
# (edited from the Settings tab; see assets/config_template.json).
HIGH_REGISTER_DEFAULTS = {
    "enabled": False,
    "mode": "true_pitch",
    "f0_ceil": 1250.0,
    # Highest slow-guide factor to consult. 4 keeps the original two-pass
    # behaviour (usable to ~2 kHz, enough for voice and flute). 8 adds a
    # further octave-down pass and is required for instruments that play
    # above rmvpe's 2005 Hz grid - violin reaches E7 at 2637 Hz, where the
    # x2 guide itself reads f/2 and the correction silently fails.
    "guide_max_factor": 4,  # 8 or 16 to reach above rmvpe's 2005 Hz grid
    # --- low-register corrector (AI Council v3); acts only below low_stock_max ---
    "low_enabled": False,
    "low_ceil": 150.0,
    "low_stock_max": 262.0,
    "low_replace_max": 65.0,
    "low_gate": 150.0,
    "low_fill_min_run": 8,
    "low_fill_min_run_anchorless": 15,
    "low_fill_rms_db": -12.0,
    "low_comb_abs": 10000.0,
    "low_stability_cents": 40.0,
    "low_solo_max": 65.0,
}


def load_high_register_settings():
    # Missing file, malformed JSON or missing keys fall back to the defaults
    # (corrector disabled), so RMVPE keeps stock behaviour outside the UI.
    settings = dict(HIGH_REGISTER_DEFAULTS)
    try:
        with open(os.path.join("assets", "config.json"), "r", encoding="utf-8") as f:
            section = json.load(f).get("rmvpe_high_register")
        if isinstance(section, dict):
            settings.update(section)
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    return settings


import scipy.signal as _sps


def _contiguous_runs(mask):
    runs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def _frame_rms(x, n, hop, win=320):
    yp = np.pad(np.asarray(x, np.float64), (0, win))
    return np.sqrt(
        np.array([np.mean(yp[i * hop : i * hop + win] ** 2) for i in range(n)]) + 1e-12
    )


class RMVPE:
    def __init__(
        self,
        device,
        model_name="rmvpe.pt",
        sample_rate=16000,
        hop_size=160,
        high_register=None,
    ):
        self.device = device
        self.sample_rate = sample_rate
        self.hop_size = hop_size
        # high_register: settings for the high-register corrector (keys:
        # enabled, mode, f0_ceil). None reads them from assets/config.json;
        # callers pass a dict to override (extraction pins the mode, realtime
        # disables it).
        if high_register is None:
            high_register = load_high_register_settings()
        self.high_register = {**HIGH_REGISTER_DEFAULTS, **high_register}
        self.model = RMVPE0Predictor(
            os.path.join("rvc", "models", "predictors", model_name),
            device=self.device,
        )

    def get_f0(self, x, filter_radius=0.03):
        f0 = self.model.infer_from_audio(x, thred=filter_radius)
        if self.high_register["enabled"]:
            f0 = self._fix_high_register(x, f0, filter_radius)
        if self.high_register.get("low_enabled", False):
            f0 = self._fix_low_register(x, f0, filter_radius)
        return f0

    def _wide_guides(self, x, normal, thred, gate=150.0):
        """Consensus across several octave-down passes.

        rmvpe's own pitch grid ends at 2005 Hz, so for a note above that every
        pass that still lands above the grid reads a sub-harmonic. Slowing the
        audio by 4x or 8x brings such a note back into the register where rmvpe
        is accurate (measured: 2637 Hz reads to 1 cent via the x4 pass, 3951 Hz
        via x8). Per frame we take the largest group of guides that agree with
        each other, which rejects a pass that has fallen an octave."""
        n = len(normal)
        cap = int(self.high_register.get("guide_max_factor", 4))
        factors = [f for f in (2, 4, 8, 16) if f <= cap]
        guides = [self._slow_guide(x, n, thred, f) for f in factors]
        G = np.vstack(guides)

        # A guide is only believable if it is a HARMONIC RELATIVE of the normal
        # pass: rmvpe's errors are f/2, f/3 and f/4, so a valid correction is
        # 1x, 2x, 3x or 4x what the normal pass said. Anything else is the slowed
        # pass having locked onto noise - which is exactly what happens low down,
        # where slowing a 65 Hz note by 8 puts it at 8 Hz, under rmvpe's floor,
        # and two bad passes can then agree with each other on nonsense.
        nv = normal > 0
        ratio = np.where(
            nv & (G > 0), G / np.where(nv, np.maximum(normal, 1e-9), 1.0), 0.0
        )
        ok = np.zeros_like(G, dtype=bool)
        for mult in (1.0, 2.0, 3.0, 4.0):
            ok |= (ratio > 0) & (
                np.abs(1200.0 * np.log2(np.where(ratio > 0, ratio, 1.0) / mult)) < gate
            )

        # among the believable guides, take the largest group that agree
        out = np.zeros(n, dtype=float)
        Gm = np.where(ok, G, 0.0)
        pos = Gm > 0
        safe = np.where(pos, Gm, 1.0)
        cents = np.abs(1200.0 * np.log2(safe[:, None, :] / safe[None, :, :]))
        agree = (cents < gate) & pos[:, None, :] & pos[None, :, :]
        counts = agree.sum(axis=1)
        pick = np.argmax(counts, axis=0)
        idx = np.arange(n)
        sel = agree[pick, :, idx].T
        tot = sel.sum(axis=0)
        good = tot > 0
        out[good] = (np.where(sel, Gm, 0.0).sum(axis=0)[good]) / tot[good]
        return out

    def _fix_high_register(self, x, normal, thred, gate=150.0):
        # rmvpe.pt cannot track fundamentals above ~1040 Hz: its training data
        # (vocal pitch corpora) tops out near C6, so for higher notes the
        # salience net confidently reports f/2 or f/3 instead. A second rmvpe
        # pass on octave-down-resampled audio reads those registers correctly;
        # it is used only to fix the octave class of the normal pass, keeping
        # the normal 10 ms contour wherever it already agrees.
        # Mode "true_pitch" (default) writes the true pitch, capped at f0_ceil
        # (default 1250 Hz) because RVC models trained on stock rmvpe labels
        # cannot synthesize above that and collapse; above the ceiling stock's
        # octave-down drive is kept (the vocoder folds its harmonics back up).
        # Mode "fold" is a compatibility mode for such models: it fixes only
        # wrong-pitch-class frames, using half the true pitch so every drive
        # stays in the model's trained register.
        ceil = float(self.high_register["f0_ceil"])
        wide = int(self.high_register.get("guide_max_factor", 4)) >= 8
        guide = (
            self._wide_guides(x, normal, thred, gate)
            if wide
            else self._slow_guide(x, len(normal), thred, 2)
        )
        # The half-speed pass has a blind spot of its own: on some instrument
        # timbres (measured on bansuri samples at 1109-1319 Hz) it returns f/4,
        # so both passes agree on the wrong octave and nothing is corrected. A
        # quarter-speed pass reads those notes correctly. It is consulted only
        # where the half-speed guide merely agrees with the normal pass and the
        # doubled pitch would be >= 1000 Hz, so it can never touch frames below
        # the register where stock rmvpe is trustworthy.
        nv = normal > 0
        agree_half = nv & (self._cents(normal, guide) < gate)
        deep = agree_half & (2.0 * normal >= 1000.0)
        if np.any(deep) and not wide:
            guide4 = self._slow_guide(x, len(normal), thred, 4)
            override = deep & (self._cents(2.0 * normal, guide4) < gate)
            guide = np.where(override, guide4, guide)
        out = normal.copy()
        gv = guide > 0
        both = nv & gv
        c_keep = self._cents(normal, guide)
        c_double = self._cents(2.0 * normal, guide)
        agree = both & (c_keep < gate)
        cand_dbl = both & ~agree & (c_double < gate)
        if self.high_register["mode"] == "fold":
            fold_other = (both & ~agree & ~cand_dbl) & (guide >= 990.0)
            fold_fill = (~nv) & gv & (guide >= 900.0)
            out[fold_other] = guide[fold_other] / 2.0
            out[fold_fill] = guide[fold_fill] / 2.0
            return out
        dbl = cand_dbl & (guide >= 460.0) & (2.0 * normal <= ceil)
        other = (both & ~agree & ~cand_dbl) & (guide >= 990.0) & (guide <= ceil)
        filled = (~nv) & gv & (guide >= 460.0) & (guide <= ceil)
        out[dbl] = 2.0 * normal[dbl]
        out[other] = guide[other]
        out[filled] = guide[filled]
        return out

    @staticmethod
    def _cents(a, b):
        # |cents| between two f0 arrays; 1e9 where either side is unvoiced
        out = np.full(len(a), 1e9)
        ok = (a > 0) & (b > 0)
        out[ok] = np.abs(1200.0 * np.log2(a[ok] / b[ok]))
        return out

    def _slow_guide(self, x, n_target, thred, factor):
        # rmvpe pass on audio slowed down `factor` times (resampled up and
        # relabelled at the original rate), mapped back to the normal frame
        # grid and multiplied by `factor` to recover the original pitch.
        y = np.asarray(x, dtype=np.float32)
        y2 = librosa.resample(
            y,
            orig_sr=self.sample_rate,
            target_sr=int(round(factor * self.sample_rate)),
            res_type="soxr_vhq",
        )
        # Speed-up guides (factor < 1) shorten the audio; on a short slice the
        # result can fall below rmvpe's minimum input length and crash its mel
        # padding. Zero-pad to a safe floor - the frame mapping below only
        # indexes the real content, so the silent tail is never read.
        min_len = 8192
        if len(y2) < min_len:
            y2 = np.pad(y2, (0, min_len - len(y2)))
        f0h = self.model.infer_from_audio(y2, thred=thred)
        pos = np.arange(n_target) * float(factor)
        j0 = np.minimum(np.floor(pos).astype(int), len(f0h) - 1)
        j1 = np.minimum(j0 + 1, len(f0h) - 1)
        w = pos - np.floor(pos)
        v0, v1 = f0h[j0] > 0, f0h[j1] > 0
        voiced = np.where(w == 0, v0, v0 & v1)
        lg0 = np.log2(np.where(f0h[j0] > 0, f0h[j0], 1.0))
        lg1 = np.log2(np.where(f0h[j1] > 0, f0h[j1], 1.0))
        lg = (1 - w) * lg0 + w * lg1
        return np.where(voiced, 2.0 ** (lg + np.log2(factor)), 0.0)

    def _guide_stable(self, g):
        d = np.full(len(g), np.inf)
        ok = (g[1:] > 0) & (g[:-1] > 0)
        d[1:][ok] = np.abs(1200.0 * np.log2(g[1:][ok] / g[:-1][ok]))
        med = _sps.medfilt(np.where(np.isfinite(d), d, 1e6), 5)
        return (g > 0) & (med < float(self.high_register["low_stability_cents"]))

    def _comb_abs(self, x, i0, i1, g_med):
        # harmonic-comb score of the ORIGINAL audio at candidate pitch g_med,
        # relative to the spectral floor. Real periodic low tones score >4.6e5,
        # every measured noise trap <1.7e3.
        if g_med <= 0:
            return 0.0
        sr, hop = self.sample_rate, self.hop_size
        need = int(max(0.25, 8.0 / g_med) * sr)
        c = (i0 + i1) // 2 * hop
        a, b = max(0, c - need // 2), min(len(x), c + need // 2)
        if b - a < need:
            a, b = max(0, b - need), min(len(x), a + need)
        seg = np.asarray(x[a:b], np.float64)
        if len(seg) < need:
            return 0.0
        seg = seg * np.hanning(len(seg))
        nfft = 4 * (1 << int(np.ceil(np.log2(len(seg)))))
        S = np.abs(np.fft.rfft(seg, nfft))
        fr = np.fft.rfftfreq(nfft, 1 / sr)

        def bp(f):
            i = (fr > 0.97 * f) & (fr < 1.03 * f)
            return float(S[i].max()) if i.any() else 0.0

        score = sum(bp(k * g_med) for k in range(1, 7))
        floor = float(np.median(S[(fr > 25) & (fr < 2000)])) + 1e-12
        return score / floor

    def _comb_contrast(self, x, i0, i1, g_med, f_med, div):
        # for octave-LOWERING writes on voiced frames: does the original audio
        # carry the sub-slot series of g_med not explained by f_med?
        if g_med <= 0 or f_med <= 0:
            return False
        sr, hop = self.sample_rate, self.hop_size
        need = int(max(0.15, 8.0 / g_med) * sr)
        c = (i0 + i1) // 2 * hop
        a, b = max(0, c - need // 2), min(len(x), c + need // 2)
        if b - a < need:
            a, b = max(0, b - need), min(len(x), a + need)
        seg = np.asarray(x[a:b], np.float64)
        if len(seg) < need:
            return False
        seg = seg * np.hanning(len(seg))
        nfft = 4 * (1 << int(np.ceil(np.log2(len(seg)))))
        S = np.abs(np.fft.rfft(seg, nfft))
        fr = np.fft.rfftfreq(nfft, 1 / sr)

        def bp(f):
            i = (fr > 0.97 * f) & (fr < 1.03 * f)
            return float(S[i].max()) if i.any() else 0.0

        marker = sum(bp(k * g_med) for k in range(1, 4 * div + 1) if k % div != 0)
        base = sum(bp(k * f_med) for k in range(1, 5)) + 1e-9
        return marker >= 0.15 * base

    def _fix_low_register(self, x, normal, thred):
        hr = self.high_register
        gate = float(hr["low_gate"])
        CEIL = float(hr["low_ceil"])
        SMAX = float(hr["low_stock_max"])
        n = len(normal)
        nv = normal > 0
        if not (np.any(~nv) or np.any(nv & (normal < SMAX))):
            return normal
        g2 = self._slow_guide(x, n, thred, 0.5)
        g2 = np.where(g2 < CEIL, g2, 0.0)
        g4 = self._slow_guide(x, n, thred, 0.25)
        g4 = np.where(g4 < CEIL, g4, 0.0)
        dual = (g2 > 0) & (g4 > 0) & (self._cents(g2, g4) < gate)
        solo = (~dual) & (g2 <= 0) & (g4 > 0) & (g4 < float(hr["low_solo_max"]))
        gs = np.where(dual, np.sqrt(np.maximum(g2, 1e-12) * np.maximum(g4, 1e-12)), 0.0)
        gs = np.where(solo, g4, gs)
        out = normal.copy()
        # ---- voiced frames: octave-class repair (dual evidence only) ----
        g = np.where(dual, gs, 0.0)
        exam_v = nv & (normal < SMAX)
        agree = exam_v & (self._cents(normal, g) < gate)
        rem = exam_v & (g > 0) & ~agree
        dbl = rem & (self._cents(2.0 * normal, g) < gate) & (2.0 * normal < CEIL)
        halve = rem & ~dbl & (self._cents(normal / 2.0, g) < gate)
        third = rem & ~dbl & ~halve & (self._cents(normal / 3.0, g) < gate)
        quart = rem & ~dbl & ~halve & ~third & (self._cents(normal / 4.0, g) < gate)
        for mask, div in ((halve, 2), (third, 3), (quart, 4)):
            for i0, i1 in _contiguous_runs(mask):
                med = float(np.median(normal[i0:i1]))
                if not self._comb_contrast(x, i0, i1, med / div, med, div):
                    mask[i0:i1] = False
        replace = (
            rem
            & ~dbl
            & ~halve
            & ~third
            & ~quart
            & (g <= float(hr["low_replace_max"]))
            & self._guide_stable(g)
        )
        # ---- unvoiced frames: verified fill (dual or sub-65Hz solo) ----
        stab = self._guide_stable(gs)
        rms = _frame_rms(x, n, self.hop_size)
        anchor_ok = int(np.count_nonzero(nv)) >= 20
        if anchor_ok:
            lvl = float(np.median(rms[nv])) * 10 ** (
                float(hr["low_fill_rms_db"]) / 20.0
            )
            min_run = int(hr["low_fill_min_run"])
        else:
            lvl = max(1e-4, float(np.percentile(rms, 95)) * 10 ** (-25.0 / 20.0))
            min_run = int(hr["low_fill_min_run_anchorless"])
        cand = (~nv) & (gs > 0) & stab & (rms >= lvl)
        fill = np.zeros(n, bool)
        for i0, i1 in _contiguous_runs(cand):
            if i1 - i0 < min_run:
                continue
            if self._comb_abs(x, i0, i1, float(np.median(gs[i0:i1]))) >= float(
                hr["low_comb_abs"]
            ):
                fill[i0:i1] = True
        out[dbl] = 2.0 * normal[dbl]
        out[halve] = normal[halve] / 2.0
        out[third] = normal[third] / 3.0
        out[quart] = normal[quart] / 4.0
        out[replace] = g[replace]
        out[fill] = gs[fill]
        return out


class CREPE:
    def __init__(self, device, sample_rate=16000, hop_size=160):
        self.device = device
        self.sample_rate = sample_rate
        self.hop_size = hop_size

    def get_f0(self, x, f0_min=50, f0_max=1100, p_len=None, model="full"):
        import torchcrepe

        if p_len is None:
            p_len = x.shape[0] // self.hop_size

        if not torch.is_tensor(x):
            x = torch.from_numpy(x)

        batch_size = 512

        f0, pd = torchcrepe.predict(
            x.float().to(self.device).unsqueeze(dim=0),
            self.sample_rate,
            self.hop_size,
            f0_min,
            f0_max,
            model=model,
            batch_size=batch_size,
            device=self.device,
            return_periodicity=True,
        )
        pd = torchcrepe.filter.median(pd, 3)
        f0 = torchcrepe.filter.mean(f0, 3)
        f0[pd < 0.1] = 0
        f0 = f0[0].cpu().numpy()

        return f0


class FCPE:
    def __init__(self, device, sample_rate=16000, hop_size=160):
        from torchfcpe import spawn_infer_model_from_pt

        self.device = device
        self.sample_rate = sample_rate
        self.hop_size = hop_size
        self.model = spawn_infer_model_from_pt(
            os.path.join("rvc", "models", "predictors", "fcpe.pt"),
            self.device,
            bundled_model=True,
        )

    def get_f0(self, x, p_len=None, filter_radius=0.006):
        if p_len is None:
            p_len = x.shape[0] // self.hop_size

        if not torch.is_tensor(x):
            x = torch.from_numpy(x)

        f0 = (
            self.model.infer(
                x.float().to(self.device).unsqueeze(0),
                sr=self.sample_rate,
                decoder_mode="local_argmax",
                threshold=filter_radius,
            )
            .squeeze()
            .cpu()
            .numpy()
        )

        return f0


# ---------------------------------------------------------------------------
# pyin: librosa probabilistic YIN (classical, CPU-only, range-agnostic)
# ---------------------------------------------------------------------------
# Defaults for the optional "pyin" section of assets/config.json (same loader
# pattern as "rmvpe_high_register"; see assets/config_template.json).
PYIN_DEFAULTS = {
    # C1 = 32.7 Hz; 30 Hz leaves ~150 cents of headroom under the lowest measured note.
    "fmin": 30.0,
    # above C8 (4186 Hz); with 48 kHz analysis E7 / h2dom C7 / A7 measured 100%.
    "fmax": 4200.0,
    # Analysis window in ms, rounded UP to a power of two at the analysis rate
    # (128 -> 6144 -> 8192 samples = 170.7 ms at 48 kHz; 64 -> 3072 -> 4096).
    # The measured numbers were produced with exactly this rounding - do not
    # "fix" it. 128 is the balanced default (C1 99%, C2 100%, vibrato 100% at
    # 4 cents jitter, B1 vibrato 99.9%); 64 is the fast-passage option
    # (16 notes/s 71% -> 85%, 4 notes/s high melody 86% -> 94%) at a low-floor
    # cost (C1 91%); 256 is bad for anything moving. The CMND voicing gate
    # uses the un-rounded window at 16 kHz (2048 samples at 128 ms) but never
    # less than two periods of fmin + 2 samples (1070 at 30 Hz), so a short
    # frame_ms cannot silently unvoice the low register pyin itself tracks.
    "frame_ms": 128.0,
    # pYIN runs at sample_rate * upsample. 3 (16 kHz -> 48 kHz) fixes every
    # measured >2 kHz octave / sub-harmonic failure (E7, C7, A7: 0% -> 100%)
    # at identical cost (Viterbi cost is per frame; the hop scales with it).
    "upsample": 3,
    # Voicing gate on YIN's own cumulative-mean-normalised-difference minimum
    # (0 = perfectly periodic .. ~1 = noise), computed on the original-rate
    # signal. Measured: real bansuri 0.001-0.003, synthetic 0.000-0.003,
    # white/brown/rumble noise 0.58-1.49 -> ~190x margin; 0.2 is mid-gap.
    # pYIN's voiced_prob is NOT usable (thr 0.5 kills C1 flute: 0% voiced)
    # and the harmonic-comb ratio rejects real notes. <= 0 disables the gate.
    "aperiodicity_max": 0.2,
    # Level floor. pYIN and the CMND gate are both scale-free, so a periodic
    # hum in a pause (50/60 Hz mains at -60 dBFS, 50 dB under the notes) is
    # otherwise a voiced 50 Hz note (rmvpe: 0% voiced there). A frame is kept
    # only if its RMS (over the same centred window pyin analyses) is within
    # min_rms_rel_db of the file's loud voiced frames (95th percentile of the
    # RMS of frames that survived the CMND gate) AND above min_rms_db (dBFS,
    # absolute). Flute dynamics span ~25-30 dB, so -45 leaves >= 15 dB of
    # margin; -60 dBFS only catches near-digital-silence signals. null (or
    # any value <= -200) disables the respective floor. Full-scale test
    # tones are unaffected. Validate against real breath pauses on Jarvis.
    "min_rms_rel_db": -45.0,
    "min_rms_db": -60.0,
    # Pitch grid in semitones; finer leaves jitter unchanged and costs 10-50x.
    "resolution": 0.1,
    # Inputs longer than chunk_seconds + 2 s are decoded in hop-aligned chunks
    # with PYIN_CHUNK_CONTEXT_S of context each side to bound Viterbi memory
    # (~16 MB per second of audio decoded whole; 5 min ~ 5 GB). Measured:
    # 0.00% frames differ vs whole-file decoding, +8% time.
    "chunk_seconds": 30.0,
}
PYIN_CHUNK_CONTEXT_S = 1.0


def load_pyin_settings():
    # Missing file, malformed JSON or missing section fall back to the
    # defaults, exactly like load_high_register_settings().
    settings = dict(PYIN_DEFAULTS)
    try:
        with open(os.path.join("assets", "config.json"), "r", encoding="utf-8") as f:
            section = json.load(f).get("pyin")
        if isinstance(section, dict):
            settings.update(section)
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    return settings


class PYIN:
    """librosa probabilistic-YIN tracker with the Applio get_f0 contract.

    CPU only (`device` is accepted for construction symmetry with
    CREPE/FCPE/RMVPE and ignored). No model file is loaded, so construction
    is free and the per-call construct/del pattern of pipeline.get_f0 is fine.

    Known limits (not fixable here without touching every other method):
    * the RVC coarse-pitch grid is hard-coded to 50-1100 Hz in both callers
      (pipeline.get_f0 tail, extract.FeatureInput.coarse_f0), so C1-G#1
      (32.7-51.9 Hz) - reported correctly by this tracker - fold into coarse
      bin 1 == the unvoiced embedding, and everything above 1100 Hz shares
      bin 255; only the fine f0 (pitchf / the NSF source) carries them.
    * offline only: too slow for rvc/realtime, which never dispatches it.
    * a NaN/inf sample raises ValueError instead of being hidden (a corrupt
      decode should be seen, not silently unvoiced).
    """

    def __init__(self, device=None, sample_rate=16000, hop_size=160, settings=None):
        self.device = device
        self.sample_rate = int(sample_rate)
        self.hop_size = int(hop_size)
        if settings is None:
            settings = load_pyin_settings()
        s = {**PYIN_DEFAULTS, **settings}
        self.fmin = float(s["fmin"])
        self.fmax = float(s["fmax"])
        self.frame_ms = float(s["frame_ms"])
        self.upsample = max(1, int(s["upsample"]))
        self.aperiodicity_max = float(s["aperiodicity_max"])
        self.resolution = float(s["resolution"])
        self.chunk_seconds = float(s["chunk_seconds"])
        self.min_rms_rel_db = self._db_floor(s.get("min_rms_rel_db"))
        self.min_rms_db = self._db_floor(s.get("min_rms_db"))
        if self.frame_ms <= 0:
            raise ValueError("pyin: frame_ms must be positive")
        if self.resolution <= 0:
            raise ValueError("pyin: resolution must be positive (semitones)")
        self._check_range(self.fmin, self.fmax)

    @staticmethod
    def _db_floor(v):
        # null / missing / <= -200 dB -> floor disabled (-inf)
        if v is None:
            return -np.inf
        v = float(v)
        return v if v > -200.0 else -np.inf

    @property
    def analysis_rate(self):
        return self.sample_rate * self.upsample

    # librosa.pyin's default transition rate (semitones per second)
    LIBROSA_MAX_TRANSITION_RATE = 35.92

    def _check_range(self, fmin, fmax):
        nyq = self.analysis_rate / 2.0
        if not (0.0 < fmin < fmax <= nyq):
            raise ValueError(
                f"pyin: need 0 < fmin < fmax <= {nyq:.0f} Hz, got fmin={fmin}, fmax={fmax}"
            )
        # librosa 0.11 pads its triangular transition window to the pitch grid
        # and raises an opaque ParameterError when the band has fewer bins
        # than that window (41 bins = 4 semitones at 0.1 st / 10 ms hop);
        # replicate its arithmetic so a narrow band fails with a clear message.
        nbps = int(np.ceil(1.0 / self.resolution))
        n_bins = int(np.floor(12 * nbps * np.log2(fmax / fmin))) + 1
        per_frame = round(
            self.LIBROSA_MAX_TRANSITION_RATE * 12 * self.hop_size / self.sample_rate
        )
        width = per_frame * nbps + 1
        if n_bins < width:
            raise ValueError(
                f"pyin: fmin={fmin}..fmax={fmax} spans {n_bins} pitch bins at "
                f"resolution {self.resolution:g}, librosa needs at least {width} "
                f"(about {(width - 1) / nbps:.1f} semitones)"
            )

    @staticmethod
    def _frame_length(frame_ms, sr, fmin):
        # Nominal window rounded UP to a power of two, floor 1024 - the exact
        # derivation the measurements were made with (128 ms @ 48 kHz -> 6144
        # -> 8192; 64 ms -> 4096). Then guarantee at least two periods of fmin:
        # librosa 0.11 raises below ceil(sr/fmin)+1 samples and warns below
        # 2*sr/fmin (verified: 1024 raises, 2048 warns at 30 Hz / 48 kHz).
        n = int(round(frame_ms / 1000.0 * sr))
        frame = max(1024, 1 << int(np.ceil(np.log2(max(n, 2)))))
        need = 2 * int(np.ceil(sr / fmin))
        while frame < need:
            frame *= 2
        return frame

    @staticmethod
    def _fit(a, m):
        # truncate or zero-pad (0.0 = unvoiced) to exactly m frames
        return a[:m] if len(a) >= m else np.pad(a, (0, m - len(a)))

    def get_f0(self, x, f0_min=None, f0_max=None, p_len=None):
        """f0 in Hz per hop as float64, 0.0 = unvoiced (never NaN).

        len(result) == int(p_len) when given (truncated / zero-padded), else
        len(x) // hop_size. f0_min / f0_max override the configured search band
        for this call only (None = config). Dispatch sites pass ONLY p_len:
        the pipeline's 50/1100 are mel-quantisation bounds, not tracker
        limits (rmvpe and fcpe ignore them too) and would discard exactly the
        C1 and E7 registers this tracker is added for.
        """
        if torch.is_tensor(x):
            x = x.detach().cpu().numpy()
        y = np.asarray(x, dtype=np.float32).reshape(-1)
        if not np.isfinite(y).all():
            raise ValueError("pyin: input contains NaN/inf samples")
        fmin = self.fmin if f0_min is None else float(f0_min)
        fmax = self.fmax if f0_max is None else float(f0_max)
        if f0_min is not None or f0_max is not None:
            self._check_range(fmin, fmax)
        n = len(y) // self.hop_size
        target = n if p_len is None else int(p_len)
        if n <= 0 or target <= 0:
            return np.zeros(max(target, 0), dtype=np.float64)
        f0 = self._pyin_chunked(y, n, fmin, fmax)
        if self.aperiodicity_max > 0:
            ap = self._cmnd_min(y, n, fmin, fmax)
            f0 = np.where(ap <= self.aperiodicity_max, f0, 0.0)
        f0 = self._level_gate(y, f0, fmin)
        return self._fit(f0, target).astype(np.float64)

    def _frame_level_db(self, y, n, fmin):
        """RMS in dBFS per hop frame over the same centred, zero-padded window
        pyin analyses (frame_length at the analysis rate, expressed at the
        input rate), so nothing pyin can see is invisible to the level gate."""
        win = int(
            np.ceil(
                self._frame_length(self.frame_ms, self.analysis_rate, fmin)
                / self.upsample
            )
        )
        sq = np.pad(np.asarray(y, dtype=np.float64) ** 2, (win // 2, win))
        cs = np.concatenate([[0.0], np.cumsum(sq)])
        starts = np.arange(n) * self.hop_size
        rms = np.sqrt((cs[starts + win] - cs[starts]) / win)
        return 20.0 * np.log10(np.maximum(rms, 1e-10))  # floor -200 dB, no warnings

    def _level_gate(self, y, f0, fmin):
        # Both floors disabled, or nothing voiced to take a reference from:
        # leave the track exactly as the CMND gate produced it.
        voiced = f0 > 0
        if not voiced.any() or (
            self.min_rms_rel_db == -np.inf and self.min_rms_db == -np.inf
        ):
            return f0
        db = self._frame_level_db(y, len(f0), fmin)
        ok = db >= self.min_rms_db
        if self.min_rms_rel_db > -np.inf:
            ref = np.percentile(db[voiced], 95)
            ok &= db >= ref + self.min_rms_rel_db
        return np.where(ok, f0, 0.0)

    def _pyin_frames(self, seg16k, fmin, fmax):
        sr_up = self.analysis_rate
        if self.upsample > 1:
            seg = librosa.resample(
                seg16k, orig_sr=self.sample_rate, target_sr=sr_up, res_type="soxr_hq"
            )
        else:
            seg = seg16k
        f0, _voiced_flag, _voiced_prob = librosa.pyin(
            seg,
            fmin=fmin,
            fmax=fmax,
            sr=sr_up,
            frame_length=self._frame_length(self.frame_ms, sr_up, fmin),
            hop_length=self.hop_size * self.upsample,
            resolution=self.resolution,
            fill_na=0.0,
        )
        return np.nan_to_num(np.asarray(f0, dtype=np.float64))

    def _pyin_chunked(self, y, n, fmin, fmax):
        # hop-aligned chunks: chunk frame j == global frame a0 + j exactly
        # (center=True), only the discarded context sees different padding.
        hop = self.hop_size
        chunk = int(self.chunk_seconds * self.sample_rate) // hop  # 3000
        ctx = int(PYIN_CHUNK_CONTEXT_S * self.sample_rate) // hop  # 100
        if chunk <= 0 or n <= chunk + 2 * ctx:
            return self._fit(self._pyin_frames(y, fmin, fmax), n)
        out = np.zeros(n, dtype=np.float64)
        n_chunks = -(-n // chunk)
        for k, a in enumerate(range(0, n, chunk)):
            b = min(n, a + chunk)
            a0, b0 = max(0, a - ctx), min(len(y) // hop, b + ctx)
            # long inputs only (> chunk_seconds + 2 s, i.e. never a training
            # slice): one console line per chunk so a 5 min file shows progress
            print(f"pyin: chunk {k + 1}/{n_chunks}", flush=True)
            f0 = self._pyin_frames(y[a0 * hop : b0 * hop], fmin, fmax)
            piece = f0[a - a0 : b - a0]
            out[a : a + len(piece)] = piece
        return out

    def _cmnd_min(self, y, n, fmin, fmax, batch=256):
        """Per frame centred at i*hop: min over the search lags of YIN's
        cumulative-mean-normalised difference (0 periodic .. ~1 noise)."""
        sr, hop = self.sample_rate, self.hop_size
        # 2048 @ 128 ms; NO pow2 rounding (the measured recipe), but never
        # shorter than two periods of fmin + 2 samples so the longest lag
        # int(sr / fmin) always fits below W - 1: defaults 2048 >= 1070
        # (unchanged); 64 ms 1024 -> 1070; 32 ms 512 -> 1070 (was 62.7 Hz floor).
        frame = max(int(round(self.frame_ms / 1000.0 * sr)), 2 * (int(sr / fmin) + 2))
        W = frame // 2  # 1024 = YIN correlation window
        lo = max(1, int(sr / fmax))  # 3
        hi = min(W - 1, int(sr / fmin))  # 533
        out = np.ones(n, dtype=np.float64)
        if hi <= lo or n <= 0:
            return out  # band too narrow for any lag -> all unvoiced
        yp = np.pad(np.asarray(y, dtype=np.float64), (frame // 2, frame))
        win = np.lib.stride_tricks.sliding_window_view(yp, frame)
        nfft = 2 * frame
        taus = np.arange(1, W, dtype=np.float64)
        for s in range(0, n, batch):
            idx = np.arange(s, min(n, s + batch))
            # reference recipe: window start = max(0, i*hop - frame//2) in y,
            # i.e. clipped (not shifted) for the first frame//2/hop frames
            starts = np.maximum(idx * hop, frame // 2)
            seg = win[starts]  # (b, frame)
            x0 = seg[:, :W]
            e0 = np.sum(x0 * x0, axis=1, keepdims=True)
            cs = np.cumsum(seg * seg, axis=1)
            etau = cs[:, W - 1 : 2 * W - 1] - np.concatenate(
                [np.zeros((len(idx), 1)), cs[:, : W - 1]], axis=1
            )  # energy of seg[tau:tau+W]
            xc = np.fft.irfft(
                np.fft.rfft(seg, nfft) * np.conj(np.fft.rfft(x0, nfft)), nfft
            )[
                :, :W
            ]  # sum_t x0[t]*seg[t+tau]
            d = e0 + etau - 2.0 * xc  # YIN d(tau); d[:,0] unused
            cm = np.ones((len(idx), W))
            cm[:, 1:] = d[:, 1:] * taus / np.maximum(np.cumsum(d[:, 1:], axis=1), 1e-12)
            out[idx] = cm[:, lo:hi].min(axis=1)
        return out


# ---------------------------------------------------------------------------
# hybrid[a+b+...]: per-frame consensus of several trackers (inference only)
# ---------------------------------------------------------------------------
F0_METHODS = ("crepe", "crepe-tiny", "rmvpe", "fcpe", "pyin")
# Two estimates agree within this many cents (the gate the rmvpe corrector
# uses for its octave-class decisions and the offline hyb_gated benchmark).
HYBRID_AGREE_CENTS = 150.0
# On total disagreement a voiced pyin estimate below this wins outright:
# rmvpe's measured weak zone starts at C4 (== HIGH_REGISTER_DEFAULTS
# ["low_stock_max"]); pyin measured 100% at C1/C2/G2.
HYBRID_PYIN_LOW_MAX_HZ = 262.0
# When pyin is a member it is also the VOICING authority: a frame that only
# other members call voiced survives only if a pyin-voiced frame within this
# many frames (80 ms) agrees with it within HYBRID_AGREE_CENTS - that keeps
# the 1-3 frames pyin drops at every note transition (rmvpe leads there,
# 0-6 ms lag) while rejecting isolated voicing in breath/noise, where rmvpe
# hallucinates (measured lowbreath: rmvpe 0.775 voiced, pyin+CMND 0.000).
# Measured on the full suite: identical accuracy/recall to plain union
# voicing, trap hallucination 12.6% -> 2.8%.
HYBRID_BRIDGE_FRAMES = 8
_HYBRID_RE = re.compile(r"hybrid\[([^\[\]]*)\]")


def parse_hybrid_method(f0_method):
    """'hybrid[rmvpe+pyin]' -> ['rmvpe', 'pyin'] (listing order = priority);
    a plain method name -> None; malformed / unknown / duplicate -> ValueError."""
    name = str(f0_method).strip()
    if not name.startswith("hybrid"):
        return None
    m = _HYBRID_RE.fullmatch(name)
    if m is None:
        raise ValueError(f"malformed hybrid f0 method {name!r} (expected hybrid[a+b])")
    methods = [t.strip() for t in m.group(1).split("+")]
    unknown = [t for t in methods if t not in F0_METHODS]
    if unknown:
        raise ValueError(
            f"unknown f0 method(s) {unknown} in {name!r} (known: {', '.join(F0_METHODS)})"
        )
    if len(methods) < 2:
        raise ValueError(f"hybrid f0 method needs at least two members: {name!r}")
    if len(set(methods)) != len(methods):
        raise ValueError(f"duplicate member in hybrid f0 method {name!r}")
    return methods


def combine_hybrid_f0(
    f0s,
    methods,
    p_len=None,
    agree_cents=HYBRID_AGREE_CENTS,
    pyin_low_max_hz=HYBRID_PYIN_LOW_MAX_HZ,
    bridge_frames=HYBRID_BRIDGE_FRAMES,
):
    """Per-frame consensus of several f0 tracks (Hz, 0 = unvoiced) -> float64.

    Members are truncated to their common length (rmvpe returns len//hop+1,
    pyin/crepe len//hop), the result is fitted to p_len when given. Rule per
    frame: no voiced member -> 0.0; exactly one voiced -> that value, exact;
    several voiced -> the best-supported member (the one with the most other
    members within agree_cents of it; ties -> earliest-listed) is averaged in
    the log domain with every member within agree_cents of IT (a star around
    the seed, not a pairwise clique - identical for two members, and for
    three only differs on a chain such as 0 / +100 / +200 cents, where all
    three are averaged); when every voiced member disagrees with every
    other, 'pyin' wins if it is voiced below pyin_low_max_hz, else the
    first-listed voiced member wins. Finally, when 'pyin' is a member it is
    the voicing authority: a frame voiced only by other members is kept only
    if a pyin-voiced frame within bridge_frames agrees with it within
    agree_cents (bridges pyin's short transition gaps, rejects isolated
    voicing in noise); bridge_frames <= 0 disables this and restores union
    voicing.
    """
    n = min(len(f) for f in f0s)
    F = np.vstack([np.asarray(f, dtype=np.float64)[:n] for f in f0s])  # (k, n)
    pos = F > 0
    lg = np.log2(np.where(pos, F, 1.0))
    cents = np.abs(1200.0 * (lg[:, None, :] - lg[None, :, :]))  # (k, k, n)
    agree = (cents < agree_cents) & pos[:, None, :] & pos[None, :, :]
    counts = agree.sum(
        axis=1
    )  # (k, n): cluster size seeded at each member, 0 if unvoiced
    pick = np.argmax(
        counts, axis=0
    )  # largest cluster; first max -> list-order priority
    idx = np.arange(n)
    sel = agree[pick, :, idx].T  # (k, n): members of the chosen cluster
    tot = sel.sum(axis=0)
    out = np.zeros(n, dtype=np.float64)
    single = tot == 1
    out[single] = F[pick[single], idx[single]]  # exact passthrough
    multi = tot > 1
    out[multi] = 2.0 ** (np.where(sel, lg, 0.0).sum(axis=0)[multi] / tot[multi])
    if "pyin" in methods:
        p = methods.index("pyin")
        # total disagreement (>= 2 voiced, every cluster a singleton) and pyin low
        override = (
            (tot == 1) & (pos.sum(axis=0) > 1) & pos[p] & (F[p] < pyin_low_max_hz)
        )
        out[override] = F[p][override]
        if bridge_frames and bridge_frames > 0:
            pv = pos[p]
            cand = np.where((out > 0) & ~pv)[0]  # voiced without pyin support
            if cand.size:
                pidx = np.where(pv)[0]
                keep = np.zeros(cand.size, dtype=bool)
                if pidx.size:
                    lp = np.log2(F[p][pidx])
                    lo = np.log2(out[cand])
                    ins = np.searchsorted(pidx, cand)
                    for side in (ins - 1, ins):
                        ok = (side >= 0) & (side < pidx.size)
                        j = np.clip(side, 0, pidx.size - 1)
                        near = ok & (np.abs(pidx[j] - cand) <= bridge_frames)
                        agree_p = np.abs(1200.0 * (lo - lp[j])) < agree_cents
                        keep |= near & agree_p
                out[cand[~keep]] = 0.0
    if p_len is not None:
        out = PYIN._fit(out, int(p_len))
    return out
