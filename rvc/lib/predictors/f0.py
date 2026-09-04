import os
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
