"""NREM with detached reconstruction residuals, SRE and a frozen TRAIN anchor."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from .backbone import ConvWindowAE, MLPWindowAE
from .sre import SampleResidualEncoding
from .ara import AsymmetricResidualAnchoring
from ..modules.student_t import StudentTEnergy
from ..modules.anti_collapse import AntiCollapseRegularizer
from ..modules.windowing import windowize
from ..modules.masking import complementary_element_mask
from ..modules.rea import ResidualEvidenceAggregator


@dataclass
class NREMForward:
    loss:          Optional[torch.Tensor]
    sample_score:  torch.Tensor   # [B]  full inference uses frozen REA
    window_energy: torch.Tensor   # [B, M]  raw u1 + u2, or rec for Benchmark
    rec_window:    torch.Tensor   # [B, M]
    u1_window:     torch.Tensor   # [B, M]  within-sample
    u2_window:     torch.Tensor   # [B, M]  distance to the TRAIN anchor
    logs:          Dict[str, float | torch.Tensor]


class NREMModel(nn.Module):
    """Hierarchical residual evidence model.  Instantiate via cfg dict."""

    def __init__(self, cfg: dict):
        super().__init__()
        ncfg = cfg.get("nrem", {}) or {}
        dcfg = cfg.get("data", {}) or {}
        mcfg = cfg.get("model", {}) or {}

        # Dimensions
        self.channels    = int(dcfg.get("channels", mcfg.get("channels", 6)))
        self.window_size = int(ncfg.get("window_size", 1024))
        self.stride      = int(ncfg.get("stride", 512))
        self.d_model     = int(ncfg.get("d_model", 128))
        self.input_dim   = self.channels * self.window_size
        max_len          = int(dcfg.get("max_len", 48000))
        self.m_windows   = self._n_windows(max_len, self.window_size, self.stride)

        # Flags
        self.use_view     = bool(ncfg.get("use_view", True))
        if any(k.startswith(("ctm_", "dyn", "eval_dyn", "detach_ctm", "use_dyn", "resa_"))
               for k in ncfg) or "dyn" in (ncfg.get("loss_weights") or {}):
            raise ValueError("Legacy configuration. Use the current release YAML for ARA")
        self.use_ara = bool(ncfg.get("use_ara", self.use_view))
        if self.use_ara and not self.use_view:
            raise ValueError("ARA requires SRE")
        self.variant = "NREM" if self.use_ara else "SRE" if self.use_view else "Benchmark"
        default = {"Benchmark": "rec_mean", "SRE": "u1_mean", "NREM": "rea"}[self.variant]
        self.default_score_mode = str(ncfg.get("score_mode", default)).lower()
        self.rec_mode     = str(ncfg.get("reconstruction_mode", "decoupled")).lower()
        if self.rec_mode not in {"full", "decoupled", "masked_input"}:
            raise ValueError(f"Unknown reconstruction_mode: {self.rec_mode}")

        nu      = float(ncfg.get("student_t_nu", 4.0))
        dropout = float(ncfg.get("dropout", 0.0))

        # AE and SRE are the only trainable components.
        lw = ncfg.get("loss_weights", {}) or {}
        self.w_rec  = float(lw.get("rec",  1.0))
        self.w_view = float(lw.get("view", 0.1))
        self.w_var  = float(lw.get("var",  0.05))
        self.w_cov  = float(lw.get("cov",  1.0))

        # Backbone
        bb = str(ncfg.get("backbone", "mlp")).lower()
        if bb == "conv":
            self.backbone = ConvWindowAE(
                channels=self.channels,
                window_size=self.window_size,
                hidden_channels=tuple(ncfg.get("conv_hidden", [32, 64, 128])),
                latent_channels=int(ncfg.get("conv_latent", 64)),
                kernel_size=int(ncfg.get("conv_kernel", 7)),
                dropout=dropout,
            )
        elif bb == "mlp":
            self.backbone = MLPWindowAE(
                input_dim=self.input_dim,
                latent_dim=int(ncfg.get("latent_dim", 256)),
                hidden_dim=int(ncfg.get("hidden_dim", 1024)),
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown backbone: {bb}")

        # Reconstruction energy
        self.rec_energy = StudentTEnergy(nu=nu)
        # rec_loss controls the per-window reconstruction objective:
        #   'student_t' — robust Student-t energy (default, contamination-aware)
        #   'mse'       — plain mean squared error (conventional AE, no robustness)
        self.rec_loss_type = str(ncfg.get("rec_loss", "student_t")).lower()
        if self.rec_loss_type not in {"student_t", "mse"}:
            raise ValueError(
                f"rec_loss must be 'student_t' or 'mse', got '{self.rec_loss_type}'"
            )

        # Within-sample
        if self.use_view:
            self.intra_sample = SampleResidualEncoding(
                channels=self.channels,
                window_size=self.window_size,
                d_model=self.d_model,
                residual_enc_hidden=tuple(ncfg.get("residual_enc_hidden", [64, 128])),
                predictor_hidden_dim=int(ncfg.get("predictor_hidden_dim", 256)),
                mask_ratio=float(ncfg.get("mask_ratio", 0.30)),
                nu=nu,
                view_mode=str(ncfg.get("view_mode", "byol")),
                kernel_size=int(ncfg.get("conv_kernel", 7)),
                dropout=dropout,
            )
            self.anti_collapse = AntiCollapseRegularizer(
                gamma=float(ncfg.get("var_gamma", 0.2)),
                eps=float(ncfg.get("var_eps", 1e-4)),
                use_covariance=bool(ncfg.get("use_covariance", True)),
            )
        else:
            self.intra_sample  = None
            self.anti_collapse = None

        if self.use_ara and self.rec_mode == "masked_input":
            raise ValueError("ARA requires masking the residual after reconstruction")
        self.ara = AsymmetricResidualAnchoring(self.d_model, nu) if self.use_ara else None
        self.rea = ResidualEvidenceAggregator() if self.use_ara else None

    @property
    def sre(self):
        """Keep the registered shared EMA keys under intra_sample."""
        return self.intra_sample

    def validate_reference(self):
        if self.use_ara:
            if self.ara.mu_ref.dtype != torch.float32 or not torch.isfinite(self.ara.mu_ref).all():
                raise ValueError("Invalid ARA reference")
            self.rea.calibrations()

    @staticmethod
    def _n_windows(t: int, w: int, s: int) -> int:
        return 1 if t < w else 1 + (t - w) // s

    def _residuals(self, x):
        win, _ = windowize(x, self.window_size, self.stride)
        b, m, c, w = win.shape
        flat = win.reshape(b * m, c * w)
        residual = flat - self.backbone(flat)[0]
        return residual, (b, m, c, w)

    @torch.inference_mode()
    def reference_views(self, x, generator):
        """Share one reconstruction between the two offline TRAIN mask policies."""
        if self.training or not self.use_ara:
            raise ValueError("Reference extraction requires an ARA model in eval mode")
        r, (b, m, c, w) = self._residuals(x)
        residual = r.view(b * m, c, w)
        u1, _, _, alternating = self.sre(residual, training=False)
        _, _, _, random = self.sre(residual, training=True, generator=generator)
        return (u1.view(b, m), alternating.view(b, m, self.d_model),
                random.view(b, m, self.d_model))

    def forward(
        self, x: torch.Tensor, training: bool | None = None, *, tensor_logs: bool = False
    ) -> NREMForward:
        if training is None:
            training = self.training
        if not training:
            self.validate_reference()
        if self.rec_mode in {"full", "decoupled"}:
            r, (B, M, C, W) = self._residuals(x)
        else:
            win, _ = windowize(x, self.window_size, self.stride)
            B, M, C, W = win.shape
            flat = win.reshape(B * M, C * W)
            # Optional masked-input ablation
            xw   = flat.view(B * M, C, W)
            kr   = self.sre.mask_ratio if self.sre else 0.5
            ma_i, mb_i = complementary_element_mask(xw, mask_ratio=kr, training=training)
            recon_a, _ = self.backbone((ma_i * xw).flatten(1))
            recon_b, _ = self.backbone((mb_i * xw).flatten(1))
            r           = 0.5 * ((flat - recon_a) + (flat - recon_b))
            mi_masks    = (ma_i, mb_i, recon_a, recon_b)

        # Per-window reconstruction energy — Student-t (robust) or plain MSE
        if self.rec_loss_type == "mse":
            rec_w = (r ** 2).mean(dim=-1).view(B, M)          # [B, M] plain MSE
        else:
            rec_w = self.rec_energy(r).view(B, M)             # [B, M] Student-t

        # ── Within-sample ─────────────────────────────────────────
        u1_w      = r.new_zeros(B, M)
        var_loss  = r.new_tensor(0.0)
        cov_loss  = r.new_tensor(0.0)
        e_std_mean = r.new_tensor(0.0)
        e_std_min  = r.new_tensor(0.0)
        ea = eb = None

        if self.use_view and self.sre is not None:
            if self.rec_mode in {"full", "decoupled"}:
                r_sg = r.detach().view(B * M, C, W)
                u1, ea, eb, e = self.sre(r_sg, training=training)
            else:
                # Encode per-view residuals directly (already masked)
                r_a = (flat - mi_masks[2]).detach().view(B * M, C, W)
                r_b = (flat - mi_masks[3]).detach().view(B * M, C, W)
                ea  = self.sre.residual_encoder(mi_masks[0] * r_a)
                eb  = self.sre.residual_encoder(mi_masks[1] * r_b)
                if self.sre.view_mode == "byol":
                    pa  = self.sre.predictor(ea)
                    pb  = self.sre.predictor(eb)
                    u1  = 0.5 * (self.sre.energy(pa - eb.detach()) +
                                 self.sre.energy(pb - ea.detach()))
                else:
                    u1 = self.sre.energy(ea - eb)
                e  = 0.5 * (ea + eb)

            u1_w = u1.view(B, M)
            E    = e.view(B, M, self.d_model)
            if training:
                var_loss, cov_loss, e_std_mean, e_std_min = self.anti_collapse(ea, eb)

        # ARA never participates in the optimizer or in the training loss.
        u2_w = self.ara(E) if self.use_ara and not training else r.new_zeros(B, M)
        window_energy = u1_w + u2_w if self.use_view else rec_w
        sample_score = (self.rea(u1_w, u2_w) if self.use_ara and not training
                        else window_energy.mean(dim=1))
        loss = None
        if training:
            loss = (self.w_rec * rec_w.mean() + self.w_view * u1_w.mean()
                    + self.w_var * var_loss + self.w_cov * cov_loss)

        # Keep diagnostics on device in the training hot path. Default forward
        # still returns Python floats for existing callers and serialization.
        logs = {
            "rec":        rec_w.mean().detach(),
            "u1":         u1_w.mean().detach(),
            "var":        var_loss.detach(),
            "cov":        cov_loss.detach(),
            "e_std_mean": e_std_mean.detach(),
            "e_std_min":  e_std_min.detach(),
            "score":      sample_score.mean().detach(),
        }
        if not tensor_logs:
            logs = {k: float(v.cpu()) for k, v in logs.items()}
        return NREMForward(loss=loss, sample_score=sample_score,
                           window_energy=window_energy, rec_window=rec_w,
                           u1_window=u1_w, u2_window=u2_w, logs=logs)

    @torch.inference_mode()
    def score(self, x: torch.Tensor, score_mode: str | None = None):
        """Apply the frozen endpoint, with explicit raw readouts for ablations."""
        was_training = self.training
        try:
            self.eval()
            out = self.forward(x, training=False, tensor_logs=True)
            mode = (score_mode or self.default_score_mode).lower()
            if mode == "rec_mean":
                score = out.rec_window.mean(dim=1)
            elif mode == "u1_mean" and self.use_view:
                score = out.u1_window.mean(dim=1)
            elif mode == "u2_mean" and self.use_ara:
                score = out.u2_window.mean(dim=1)
            elif mode == "u12_mean" and self.use_ara:
                score = out.window_energy.mean(dim=1)
            elif mode == "rea" and self.use_ara:
                score = out.sample_score
            else:
                raise ValueError(f"Unsupported score mode {mode!r} for {self.variant}")
            return score, {k: getattr(out, k) for k in
                           ("rec_window", "u1_window", "u2_window",
                            "window_energy", "sample_score")}
        finally:
            self.train(was_training)
