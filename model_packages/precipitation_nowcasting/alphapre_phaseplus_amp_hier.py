import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=8, kernel_size=3, padding_mode='zeros', groupnorm=True):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim_out, kernel_size=kernel_size, padding=kernel_size // 2, padding_mode=padding_mode)
        self.norm = nn.GroupNorm(groups, dim_out) if groupnorm else nn.BatchNorm2d(dim_out)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.norm(self.proj(x)))


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, groups=8, kernel_size=3, padding_mode='zeros'):
        super().__init__()
        self.block1 = Block(dim, dim_out, groups=groups, kernel_size=kernel_size, padding_mode=padding_mode)
        self.block2 = Block(dim_out, dim_out, groups=groups, kernel_size=kernel_size, padding_mode=padding_mode)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x):
        h = self.block1(x)
        h = self.block2(h)
        return h + self.res_conv(x)


class ConvNormSiLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, groups=8, padding_mode='zeros'):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2, padding_mode=padding_mode),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.block(x)


class AmpTimeCell(nn.Module):
    def __init__(self, t_in, t_out, size_factor=1):
        super().__init__()
        self.t_in, self.t_out = t_in, t_out
        self.tmlp = nn.Sequential(
            nn.Linear(t_in, int(t_out * size_factor)),
            nn.SELU(True),
            nn.Linear(int(t_out * size_factor), t_out),
        )
        self.scale = 0.02
        self.w1 = nn.Parameter((self.scale * torch.randn(2, t_in, t_out * size_factor)))
        self.b1 = nn.Parameter((self.scale * torch.randn(2, 1, 1, 1, t_out * size_factor)))
        self.w2 = nn.Parameter((self.scale * torch.randn(2, t_out * size_factor, t_out)))
        self.b2 = nn.Parameter((self.scale * torch.randn(2, 1, 1, 1, t_out)))

    def forward(self, x):
        x = x.permute(0, 2, 3, 4, 1)
        bias = self.tmlp(x)
        xf = torch.fft.rfft2(x, dim=[2, 3], norm='ortho')
        x1_real = torch.einsum('bchwt,to->bchwo', xf.real, self.w1[0]) - torch.einsum('bchwt,to->bchwo', xf.imag, self.w1[1]) + self.b1[0]
        x1_imag = torch.einsum('bchwt,to->bchwo', xf.real, self.w1[1]) + torch.einsum('bchwt,to->bchwo', xf.imag, self.w1[0]) + self.b1[1]
        x1_real, x1_imag = F.relu(x1_real), F.relu(x1_imag)
        x2_real = torch.einsum('bchwt,to->bchwo', x1_real, self.w2[0]) - torch.einsum('bchwt,to->bchwo', x1_imag, self.w2[1]) + self.b2[0]
        x2_imag = torch.einsum('bchwt,to->bchwo', x1_real, self.w2[1]) + torch.einsum('bchwt,to->bchwo', x1_imag, self.w2[0]) + self.b2[1]
        x2 = torch.view_as_complex(torch.stack([x2_real, x2_imag], dim=-1))
        x = torch.fft.irfft2(x2, dim=[2, 3], norm='ortho')
        x = x + bias
        return x.permute(0, 4, 1, 2, 3)


class AmpCell(nn.Module):
    def __init__(self, t_in, t_out, dim, size_factor=1.0):
        super().__init__()
        self.t_in, self.t_out = t_in, t_out
        self.tmlp = nn.Sequential(
            nn.Linear(t_in, int(t_out * size_factor)),
            nn.SELU(True),
            nn.Linear(int(t_out * size_factor), t_out),
        )
        self.amptime = AmpTimeCell(t_in, t_out)
        self.conv = nn.Sequential(
            nn.Conv2d(dim * t_out, dim * t_out, kernel_size=3, padding=1),
            nn.GroupNorm(4, dim * t_out),
            nn.SiLU(),
            nn.Conv2d(dim * t_out, dim * t_out, kernel_size=3, padding=1),
        )

    def forward(self, x):
        residual = self.tmlp(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
        x = self.amptime(x)
        x = x + residual
        residual = x
        x = rearrange(x, 'b t c h w -> b (t c) h w')
        x = self.conv(x)
        x = rearrange(x, 'b (t c) h w -> b t c h w', t=self.t_out)
        x = x + residual
        return x


class AmpliNetHier(nn.Module):
    def __init__(self, pre_seq_length, aft_seq_length, dim, hidden_dim, n_layers=3, mlp_ratio=2):
        super().__init__()
        self.pre_seq_length, self.aft_seq_length = pre_seq_length, aft_seq_length
        self.dim, self.hidden_dim = dim, hidden_dim
        self.tmlp = nn.Sequential(
            nn.Linear(pre_seq_length, int(aft_seq_length * mlp_ratio)),
            nn.SELU(True),
            nn.Linear(int(aft_seq_length * mlp_ratio), aft_seq_length),
        )
        self.convin = nn.Sequential(
            ResnetBlock(dim, hidden_dim),
            ResnetBlock(hidden_dim, hidden_dim),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
        )
        self.amplist = nn.ModuleList([
            AmpCell(pre_seq_length if i == 0 else aft_seq_length, aft_seq_length, hidden_dim)
            for i in range(n_layers)
        ])

        self.convout_base = nn.Sequential(
            ResnetBlock(hidden_dim, hidden_dim),
            ResnetBlock(hidden_dim, hidden_dim),
            nn.Conv2d(hidden_dim, dim, kernel_size=1)
        )
        self.convout_growth = nn.Sequential(
            ResnetBlock(hidden_dim, hidden_dim),
            ResnetBlock(hidden_dim, hidden_dim),
            nn.Conv2d(hidden_dim, dim, kernel_size=1)
        )

    def forward(self, x):
        x = rearrange(x, 'b t c h w -> (b t) c h w')
        x = self.convin(x)
        x = rearrange(x, '(b t) c h w -> b t c h w', t=self.pre_seq_length)
        x_ = x.permute(0, 2, 3, 4, 1)
        xr = self.tmlp(x_)
        xr = rearrange(xr, 'b c h w t -> (b t) c h w')

        for ampcell in self.amplist:
            x = ampcell(x)

        feat = xr + rearrange(x, 'b t c h w -> (b t) c h w')
        abase = self.convout_base(feat)
        agrowth = self.convout_growth(feat)
        apred = abase + agrowth

        abase = rearrange(abase, '(b t) c h w -> b t c h w', t=self.aft_seq_length)
        agrowth = rearrange(agrowth, '(b t) c h w -> b t c h w', t=self.aft_seq_length)
        apred = rearrange(apred, '(b t) c h w -> b t c h w', t=self.aft_seq_length)
        return apred, abase, agrowth




class MotionHead(nn.Module):
    def __init__(self, pre_seq_length, input_dim, hidden_dim, aft_seq_length):
        super().__init__()
        in_ch = pre_seq_length * input_dim
        mid = max(hidden_dim // 2, 16)
        self.net = nn.Sequential(
            ConvNormSiLU(in_ch, mid, kernel_size=3),
            ResnetBlock(mid, mid),
            ResnetBlock(mid, mid),
            nn.Conv2d(mid, 2 * aft_seq_length, kernel_size=1),
        )
        self.aft_seq_length = aft_seq_length

    def forward(self, x):
        b, t, c, h, w = x.shape
        z = rearrange(x, 'b t c h w -> b (t c) h w')
        v = self.net(z)
        return rearrange(v, 'b (t c) h w -> b t c h w', t=self.aft_seq_length, c=2)


class PhaseGuidedNet(nn.Module):
    def __init__(self, input_shape, pre_seq_length, aft_seq_length, input_dim, hidden_dim, n_layers, residual_scale=0.35):
        super().__init__()
        h, w = input_shape
        wf = w // 2 + 1
        self.pre_seq_length = pre_seq_length
        self.aft_seq_length = aft_seq_length
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.residual_scale = residual_scale
        in_ch = 2 + input_dim * pre_seq_length

        phase_blocks = [ConvNormSiLU(in_ch, hidden_dim, kernel_size=1)]
        n_blocks = max(2, n_layers)
        for i in range(n_blocks - 1):
            phase_blocks.append(ResnetBlock(hidden_dim, hidden_dim, kernel_size=1))
        phase_blocks.append(ResnetBlock(hidden_dim, hidden_dim, kernel_size=3, padding_mode='circular'))
        phase_blocks.append(ConvNormSiLU(hidden_dim, hidden_dim, kernel_size=1))
        self.phase_encoder = nn.Sequential(*phase_blocks)

        self.motion_head = MotionHead(pre_seq_length, input_dim, hidden_dim, aft_seq_length)
        self.def_head = nn.Sequential(
            ConvNormSiLU(hidden_dim, hidden_dim, kernel_size=1),
            nn.Conv2d(hidden_dim, input_dim * aft_seq_length, kernel_size=1),
        )
        self.carrier_head = nn.Sequential(
            ConvNormSiLU(hidden_dim, hidden_dim, kernel_size=1),
            nn.Conv2d(hidden_dim, input_dim * aft_seq_length, kernel_size=1),
        )

        u = torch.fft.fftfreq(h)
        v = torch.fft.rfftfreq(w)
        u, v = torch.meshgrid(u, v, indexing='ij')
        uv = torch.stack((u, v), dim=0)
        self.register_buffer('uv', uv)

    @staticmethod
    def pha_norm(x):
        return x / torch.pi

    @staticmethod
    def pha_unnorm(x):
        return x * torch.pi

    def _flow_to_grid(self, flow, h, w):
        device = flow.device
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=device),
            torch.linspace(-1, 1, w, device=device),
            indexing='ij'
        )
        base_grid = torch.stack((xx, yy), dim=-1).unsqueeze(0).repeat(flow.shape[0], 1, 1, 1)
        fx = flow[:, 0] / max((w - 1) / 2, 1)
        fy = flow[:, 1] / max((h - 1) / 2, 1)
        flow_grid = torch.stack((fx, fy), dim=-1)
        return base_grid + flow_grid

    def _warp(self, x, flow):
        b, c, h, w = x.shape
        grid = self._flow_to_grid(flow, h, w)
        return F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=True)

    def forward(self, x):
        # x: [b,t,c,h,w]
        b, t, c, h, w = x.shape
        x_fft = torch.fft.rfft2(x, dim=[-2, -1])
        x_amps = torch.abs(x_fft)
        x_phas = torch.angle(x_fft)

        # frequency-domain phase features
        x_phas_norm = self.pha_norm(x_phas)
        x_phas_cat = rearrange(x_phas_norm, 'b t c h w -> b (t c) h w')
        uv = self.uv.unsqueeze(0).repeat(b, 1, 1, 1)
        z_p = torch.cat((x_phas_cat, uv), dim=1)
        f_phase = self.phase_encoder(z_p)

        # spatial motion prediction
        motions = self.motion_head(x)  # [b, t_out, 2, h, w]

        # advection recursion in spatial domain
        adv_seq = []
        cur = x[:, -1]
        for i in range(self.aft_seq_length):
            cur = self._warp(cur, motions[:, i])
            adv_seq.append(cur)
        x_adv = torch.stack(adv_seq, dim=1)
        x_adv_fft = torch.fft.rfft2(x_adv, dim=[-2, -1])
        p_adv = torch.angle(x_adv_fft)
        a_adv = torch.abs(x_adv_fft)

        # deformation residual in frequency domain
        d_hat = self.def_head(f_phase)
        d_hat = rearrange(d_hat, 'b (t c) h w -> b t c h w', t=self.aft_seq_length, c=self.input_dim)
        d_phase = self.residual_scale * torch.pi * torch.tanh(d_hat)
        p_pred = p_adv + d_phase

        # dynamic spectral carrier
        lam = self.carrier_head(f_phase)
        lam = rearrange(lam, 'b (t c) h w -> b t c h w', t=self.aft_seq_length, c=self.input_dim)
        lam = torch.sigmoid(lam)
        a_last = x_amps[:, -1:].repeat(1, self.aft_seq_length, 1, 1, 1)
        a_car = lam * a_last + (1.0 - lam) * a_adv

        # reconstruction
        y_p_fft = a_car * torch.exp(1j * p_pred)
        y_p = torch.fft.irfft2(y_p_fft, s=(h, w), dim=[-2, -1])
        return y_p, p_pred, a_car, a_adv, p_adv, motions


class AlphaMixer(nn.Module):
    def __init__(self, input_shape, spec_num, input_dim, hidden_dim, aft_seq_length) -> None:
        super().__init__()
        h, w = input_shape
        self.aft_seq_length = aft_seq_length
        self.spec_num = spec_num
        spec_mask = torch.zeros(h, w // 2 + 1)
        spec_mask[..., :spec_num, :spec_num] = 1.
        spec_mask[..., -spec_num:, :spec_num] = 1.
        self.register_buffer('spec_mask', spec_mask)
        self.out_mixer = nn.Sequential(
            ResnetBlock(3 * input_dim, hidden_dim),
            ResnetBlock(hidden_dim, hidden_dim),
            nn.Conv2d(hidden_dim, input_dim, kernel_size=1),
        )

    def forward(self, xas, xps, phas):
        xas_fft = torch.fft.rfft2(xas, dim=[-2, -1])
        amps = torch.abs(xas_fft)
        alpha_fft = amps * self.spec_mask * torch.exp(1j * phas)
        alpha = torch.fft.irfft2(alpha_fft, s=(xas.shape[-2], xas.shape[-1]), dim=[-2, -1])
        xap = torch.cat([xas, xps, alpha], dim=2)
        xap = rearrange(xap, 'b t c h w -> (b t) c h w')
        xt = self.out_mixer(xap)
        xt = rearrange(xt, '(b t) c h w -> b t c h w', t=self.aft_seq_length)
        return xt


class AlphaPrePhasePlusAmpHier(nn.Module):
    def __init__(self, pre_seq_length, aft_seq_length, input_shape, input_dim,
                 hidden_dim, n_layers, spec_num=20,
                 pha_weight=0.01, anet_weight=0.1, amp_weight=0.01,
                 rec_phase_weight=0.05, abg_weight=0.05, agr_weight=0.08,
                 aweight_stop_steps=10000, base_kernel_size=3):
        super().__init__()
        self.amplinet = AmpliNetHier(pre_seq_length, aft_seq_length, input_dim, hidden_dim, n_layers)
        self.phasenet = PhaseGuidedNet(input_shape, pre_seq_length, aft_seq_length, input_dim, hidden_dim, n_layers)
        self.alphamixer = AlphaMixer(input_shape, spec_num, input_dim, hidden_dim, aft_seq_length)

        self.input_shape = input_shape
        self.input_dim = input_dim
        self.spec_num = spec_num
        self.pha_weight = pha_weight
        self.anet_weight = anet_weight
        self.amp_weight = amp_weight
        self.rec_phase_weight = rec_phase_weight
        self.abg_weight = abg_weight
        self.agr_weight = agr_weight
        self.base_kernel_size = base_kernel_size
        self.pre_seq_length = pre_seq_length
        self.aft_seq_length = aft_seq_length
        self.criterion = nn.MSELoss()
        self.l1 = nn.L1Loss()
        self.itr = 0
        self.aweight_stop_steps = aweight_stop_steps
        self.sampling_changing_rate = self.amp_weight / self.aweight_stop_steps

        h, w = input_shape
        spec_mask = torch.zeros(h, w // 2 + 1)
        spec_mask[..., :spec_num, :spec_num] = 1.
        spec_mask[..., -spec_num:, :spec_num] = 1.
        self.register_buffer('spec_mask', spec_mask)

    def build_base_target(self, frames_gt):
        btchw = rearrange(frames_gt, 'b t c h w -> (b t) c h w')
        base = F.avg_pool2d(btchw, kernel_size=self.base_kernel_size, stride=1, padding=self.base_kernel_size // 2)
        base = rearrange(base, '(b t) c h w -> b t c h w', t=self.aft_seq_length)
        return base

    def forward(self, x, y=None, cmp_fft_loss=False):
        self.itr += 1
        xas_raw, xas_base_raw, xas_growth_raw = self.amplinet(x)
        xas = torch.sigmoid(xas_raw)
        xas_base = torch.sigmoid(xas_base_raw)
        xps, x_phas_t, a_car, a_adv, p_adv, motions = self.phasenet(x)
        xt = self.alphamixer(xas, xps, x_phas_t)
        return xt, xps, xas, xas_base, xas_growth_raw, x_phas_t, a_car, a_adv, p_adv, motions

    def predict(self, frames_in, frames_gt=None, compute_loss=False):
        pred, xps, xas, xas_base, xas_growth_raw, x_phas_t, a_car, a_adv, p_adv, motions = self(frames_in, frames_gt, compute_loss)
        if not compute_loss:
            return pred, None

        if self.itr < self.aweight_stop_steps:
            self.amp_weight -= self.sampling_changing_rate
        else:
            self.amp_weight = 0.

        frames_fft = torch.fft.rfft2(frames_gt, dim=[-2, -1])
        frames_pha = torch.angle(frames_fft)
        frames_abs = torch.abs(frames_fft)

        pred_loss = self.criterion(pred, frames_gt)
        pha_core = (1 - torch.cos((frames_pha - x_phas_t) * self.spec_mask)).sum() / (self.spec_mask.sum() * frames_gt.shape[0] * self.aft_seq_length * self.input_dim)
        pha_loss = self.pha_weight * pha_core
        rec_phase_loss = self.rec_phase_weight * self.l1(xps, frames_gt)

        xas_fft = torch.fft.rfft2(xas, dim=[-2, -1])
        xas_abs = torch.abs(xas_fft)
        amp_loss = self.amp_weight * self.criterion(xas_abs, frames_abs)
        anet_loss = self.anet_weight * self.criterion(xas, frames_gt)

        frames_gt_base = self.build_base_target(frames_gt)
        frames_gt_growth = frames_gt - frames_gt_base
        xas_growth = xas - xas_base

        abase_loss = self.abg_weight * self.criterion(xas_base, frames_gt_base)
        agrowth_loss = self.agr_weight * self.criterion(xas_growth, frames_gt_growth)

        total = pred_loss + pha_loss + rec_phase_loss + amp_loss + anet_loss + abase_loss + agrowth_loss
        loss = {
            'total_loss': total,
            'pred_loss': pred_loss,
            'phase_loss': pha_loss,
            'phase_rec_loss': rec_phase_loss,
            'ampli_loss': amp_loss,
            'anet_loss': anet_loss,
            'abase_loss': abase_loss,
            'agrowth_loss': agrowth_loss,
        }
        return pred, loss



def get_model(
    img_channels=1,
    dim=64,
    T_in=5,
    T_out=20,
    input_shape=(128, 128),
    n_layers=3,
    spec_num=20,
    pha_weight=0.01,
    anet_weight=0.1,
    amp_weight=0.01,
    rec_phase_weight=0.05,
    abg_weight=0.05,
    agr_weight=0.08,
    aweight_stop_steps=10000,
    base_kernel_size=3,
    **kwargs,
):
    return AlphaPrePhasePlusAmpHier(
        pre_seq_length=T_in,
        aft_seq_length=T_out,
        input_shape=input_shape,
        input_dim=img_channels,
        hidden_dim=dim,
        n_layers=n_layers,
        spec_num=spec_num,
        pha_weight=pha_weight,
        anet_weight=anet_weight,
        amp_weight=amp_weight,
        rec_phase_weight=rec_phase_weight,
        abg_weight=abg_weight,
        agr_weight=agr_weight,
        aweight_stop_steps=aweight_stop_steps,
        base_kernel_size=base_kernel_size,
    )
