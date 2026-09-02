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
    "guide_max_factor": 4,   # 8 or 16 to reach above rmvpe's 2005 Hz grid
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
        ratio = np.where(nv & (G > 0), G / np.where(nv, np.maximum(normal, 1e-9), 1.0), 0.0)
        ok = np.zeros_like(G, dtype=bool)
        for mult in (1.0, 2.0, 3.0, 4.0):
            ok |= (ratio > 0) & (np.abs(1200.0 * np.log2(np.where(ratio > 0, ratio, 1.0) / mult)) < gate)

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
            target_sr=factor * self.sample_rate,
            res_type="soxr_vhq",
        )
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
