"""Define the models."""
import functools

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import utils
import yaml


def init_weights(net):
    classname = net.__class__.__name__
    if classname.find("Conv") != -1:
        net.weight.data.normal_(0.0, 0.001)
    elif classname.find("BatchNorm") != -1:
        net.weight.data.normal_(1.0, 0.02)
        net.bias.data.fill_(0)
    elif classname.find("Linear") != -1:
        net.weight.data.normal_(0.0, 0.0001)

def compute_sisnr(estimate, target, eps=1e-8, min_thres=-100.0):
    """
    计算 Scale-Invariant Signal-to-Noise Ratio（以 dB 为单位）
    输入：
      estimate: 模型预测的信号，形状 (B, 1, F, T)
      target:     目标信号，形状 (B, 1, F, T)
    输出：
      平均 SISNR（dB）
    """
    # 将 (B, 1, F, T) 展平为 (B, F*T)
    # import pdb;pdb.set_trace()
    B = estimate.size(0)
    estimate_flat = estimate.view(B, -1)
    target_flat = target.view(B, -1)
    # 投影：alpha = <estimate, target> / ||target||^2
    dot = torch.sum(estimate_flat * target_flat, dim=1, keepdim=True)
    target_energy = torch.sum(target_flat ** 2, dim=1, keepdim=True) + eps
    projection = (dot / target_energy) * target_flat
    # 计算误差部分
    noise = estimate_flat - projection
    # 计算 SISNR（注意：噪声能量不可为零）
    sisnr = 10 * torch.log10(torch.sum(projection ** 2, dim=1) / (torch.sum(noise ** 2, dim=1) + eps))
    sisnr = torch.clamp(sisnr, min=min_thres)
    return sisnr.mean()

def get_feature(model, obj_list, modality='text', device='cpu', model_name='imagebind'):
    if model_name == 'imagebind':
        from imagebind import data
        from imagebind.models.imagebind_model import ModalityType
        if modality == 'text':
            key = ModalityType.TEXT
            # split = torch.unbind(obj_list, dim=0)
            # text_list = [t.unsqueeze(0) for t in split]
            value = data.load_and_transform_text(obj_list, device)
        elif modality == 'image':
            key = ModalityType.VISION
            value = data.load_and_transform_vision_data(obj_list, device)
        elif modality == 'audio':
            key = ModalityType.AUDIO
            if isinstance(obj_list, torch.Tensor):
                waveform_list = list(obj_list.unbind(dim=0))
            else:
                waveform_list = obj_list
            value = data.load_and_transform_audio_wav(waveform_list, device)
        inputs = {key: value}
        with torch.no_grad():
            embeddings = model(inputs)[key]
    return embeddings

def recover_wav(
    mag_mix: torch.Tensor,
    phase_mix: torch.Tensor,
    pred_mask: torch.Tensor,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
    use_log_freq: bool = True,
    use_binary_mask: bool = False,  # 建议 RL 中不要二值化！Soft mask 才可导
) -> torch.Tensor:
    """
    Recover time-domain waveform from magnitude, phase, and predicted mask.
    Fully differentiable and numerically stable for backprop in RL.

    Args:
        mag_mix:   (B, 1, F, T)  — mixed signal magnitude spectrum (F = n_fft//2 + 1)
        phase_mix: (B, 1, F, T)  — mixed signal phase spectrum (radians)
        pred_mask: (B, C, F', T')— predicted soft mask (from network output, usually F' may differ)
        n_fft, hop_length, win_length: STFT parameters
        use_log_freq: whether to input mask as log-scaled frequency
        use_binary_mask: whether to binarize mask (note: if used for RL, should be set to False to maintain gradient)

    Returns:
        wav: (B, C, L) — reconstructed time-domain waveform, supports gradient backpropagation
    """
    B, _, F_, T = mag_mix.shape
    C = pred_mask.size(1)

    # 1. [optional] log frequency → linear frequency: use grid_sample to interpolate back to linear spectrum
    if use_log_freq:
        # construct reverse warp grid: from log(F')xT to linear(F)xT
        grid = torch.from_numpy(
            utils.warpgrid(B, F_, T, warp=False)  # warp=False for linear grid
        ).to(pred_mask.device)  # shape: (B, F, T, 2)

        # adjust pred_mask size to (B, C, F, T)
        mask_upsampled = F.interpolate(
            pred_mask, size=(F_, T), mode='bilinear', align_corners=True
        )
    else:
        mask_upsampled = F.interpolate(
            pred_mask, size=(F_, T), mode='bilinear', align_corners=True
        )

    # 2. no binarization in RL; keep soft mask for gradient smoothness
    if use_binary_mask:
        mask_lin = (mask_upsampled > 0.5).float().detach()  # detach to avoid gradient pollution
    else:
        mask_lin = mask_upsampled  # keep soft, differentiable

    # 3. apply mask to obtain target source magnitude spectrum
    # mag_mix: (B, 1, F, T) -> broadcast to (B, C, F, T)
    pred_mag = mag_mix * mask_lin  # (B, C, F, T)

    # 4. synthesize complex spectrum: use cos and sin to construct real and imaginary parts
    phase_broadcast = phase_mix.expand(-1, C, -1, -1)
    real = pred_mag * torch.cos(phase_broadcast)
    imag = pred_mag * torch.sin(phase_broadcast)
    spec = torch.complex(real, imag)  # (B, C, F, T), complex64

    # 5. merge batch and channel dimensions for batched istft
    Bc = B * C
    spec_flat = spec.view(Bc, F_, T)  # (B*C, F, T)

    # 6. construct window: must match STFT
    window = torch.hann_window(win_length, device=mag_mix.device)

    # 7. batch ISTFT: center=True, normalized=False (consistent with torchaudio.stft)
    try:
        wav_flat = torch.istft(
            spec_flat,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=True,
            normalized=False,
            onesided=True,
            length=None  # auto infer length
        )  # -> (B*C, L)
    except RuntimeError as e:
        print(f"[Warning] ISTFT failed with error: {e}")
        print(f"spec_flat max: {spec_flat.abs().max().item()}, min: {spec_flat.abs().min().item()}")
        # apply minor noise to prevent singular values
        eps = 1e-8
        spec_flat = spec_flat + torch.randn_like(spec_flat) * eps
        wav_flat = torch.istft(
            spec_flat,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=True,
            normalized=False,
            onesided=True,
            length=None
        )

    return wav_flat


class MultiModalLowRankBilinearPooling(nn.Module):
    def __init__(self, input_dims, output_dim):
        super(MultiModalLowRankBilinearPooling, self).__init__()
        self.output_dim = output_dim

        self.proj_layers = nn.ModuleList(
            [nn.Linear(dim, output_dim, bias=False) for dim in input_dims]
        )
        
        self.output_proj = nn.Linear(output_dim, output_dim, bias=True)

    def forward(self, *inputs):
        if len(inputs) != len(self.proj_layers):
            raise ValueError(
                f"Input Number ({len(inputs)}) mismatch number of initialized projection layers ({len(self.proj_layers)})"
            )

        projected_inputs = [
            self.proj_layers[i](inputs[i]) for i in range(len(inputs))
        ]
        from functools import reduce
        hadamard_product = reduce(torch.mul, projected_inputs)

        output = self.output_proj(hadamard_product)

        return output

class MARSSep(torch.nn.Module):
    """Separation model based on the CLIP model."""

    def __init__(
        self,
        n_mix,
        layers=7,
        channels=32,
        use_log_freq=True,
        use_weighted_loss=True,
        use_binary_mask=True,
        emb_dim=512,
        num_heads=8,
        dim_ff=2048,
        config_path="conf/base.yaml"
    ):
        super().__init__()
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.n_mix = n_mix
        self.use_log_freq = use_log_freq
        self.use_weighted_loss = use_weighted_loss
        self.use_binary_mask = use_binary_mask

        self.num_heads = num_heads
        self.dim_ff = dim_ff

        # Create the neural net
        self.sound_net = UNet(in_dim=1, out_dim=channels, num_downs=layers)
        self.frame_net = nn.Linear(emb_dim, channels)
        self.synth_net = InnerProd(fc_dim=channels)

        # Initialize the weights
        self.sound_net.apply(init_weights)
        self.frame_net.apply(init_weights)
        self.synth_net.apply(init_weights)

        # Embedding weights of each modality
        self.weights = nn.Parameter(torch.ones(3))
        
        if self.config['marssep']['strategy'] == 'pooling':
            input_dims = [1024, 1024, 1024]
            self.modal_pooling = MultiModalLowRankBilinearPooling(
                input_dims=input_dims,
                output_dim=1024
            )

    def forward(self, batch, img_emb, drop_closest=None, reward_models=None):

        N = self.n_mix
        mag_mix = batch["mag_mix"]
        mags = batch["mags"]
        phase_mix = batch["phase_mix"]

        # Pass through the frame net -> Bx1xC
        feat_frames_pre = [self.frame_net(img_emb[n]) for n in range(N)]
        feat_frames = [torch.sigmoid(feat) for feat in feat_frames_pre]

        # Compute similarities
        if drop_closest is not None:
            assert N == 2, "N must be 2 when `drop_closest` is enabled."
            similarities = F.cosine_similarity(
                img_emb[0].detach(), img_emb[1].detach()
            )

        # Drop most similar pairs
        if drop_closest is not None and drop_closest > 0:
            # Sort the similarities
            sorted_indices = torch.argsort(similarities)

            # Keep only those with low similarities
            mag_mix = mag_mix[sorted_indices[:-drop_closest]]
            
            phase_mix = phase_mix[sorted_indices[:-drop_closest]]
            
            for n in range(N):
                mags[n] = mags[n][sorted_indices[:-drop_closest]]
                feat_frames[n] = feat_frames[n][sorted_indices[:-drop_closest]]
        mag_mix = mag_mix + 1e-10

        B = mag_mix.size(0)
        T = mag_mix.size(3)

        mag_mix_unwarp = mag_mix
        phase_mix_unwarp = phase_mix
        # Warp the spectrogram
        if self.use_log_freq:
            grid_warp = torch.from_numpy(
                utils.warpgrid(B, 256, T, warp=True)
            )
            grid_warp = grid_warp.to(mag_mix.device)
            mag_mix = F.grid_sample(mag_mix, grid_warp, align_corners=True)
            # phase_mix = F.grid_sample(phase_mix, grid_warp, align_corners=True)
            for n in range(N):
                mags[n] = F.grid_sample(mags[n], grid_warp, align_corners=True)
        # Calculate loss weighting coefficient (magnitude of input mixture)
        if self.use_weighted_loss:
            weight = torch.log1p(mag_mix)
            weight = torch.clamp(weight, 1e-3, 10)
        else:
            weight = torch.ones_like(mag_mix)

        # Drop most similar pairs
        if drop_closest is not None and drop_closest == -1:
            # Desired weight as a function of similarity:
            #   sim    -1 <-> 0.5 <---------------> 1
            #   weight  1      1    2 x (1 - sim)   0
            w = F.relu(1 - 2 * F.relu(similarities - 0.5))
            weight *= w.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        # Compute ground truth masks after warping!
        gt_masks = [None] * N
        for n in range(N):
            if self.use_binary_mask:
                gt_masks[n] = (mags[n] > 0.5 * mag_mix).float()
            else:
                gt_masks[n] = mags[n] / sum(mags[n])
                gt_masks[n].clamp_(0.0, 1.0)

        # Compute log magnitude
        log_mag_mix = torch.log(mag_mix).detach()

        # Pass through the sound net -> BxCxHxW
        feat_sound = self.sound_net(log_mag_mix)
        # Pass through the synth net
        pred_masks = [
            self.synth_net(feat_frames[n], feat_sound) for n in range(N)
        ]

        # Activate with Sigmoid function if using binary mask
        if self.use_binary_mask:
            pred_masks = [torch.sigmoid(mask) for mask in pred_masks]

        if self.config['marssep']['strategy'] != 'base':
            clip_range = self.config['rl'].get('clip_range', 0.2) # PPO-clip epsilon
            entropy_coef = self.config['rl'].get('entropy_coef', 0.1)
            kl_coef = self.config['rl'].get('kl_coef', 0.01) # KL divergence penalty
            use_grpo = self.config['rl'].get('use_grpo', True)
            beta_baseline = self.config['rl'].get('baseline_momentum', 0.92)

            if not hasattr(self, "_old_alpha_beta"):
                self._old_alpha_beta = [None for _ in range(N)]

            device = mag_mix.device
            pred_masks = torch.stack(pred_masks, dim=0)
            ib_model = reward_models if reward_models else None
            baseline = 0.0
            entropy_coef = 0.1

            rl_losses = []
            eps = 1e-6

            for n in range(N):
                Alpha_new = 1 + 9 * pred_masks[n]
                Beta_new = 1 + 9 * (1 - pred_masks[n])
                dist_new = torch.distributions.Beta(Alpha_new, Beta_new)
                # old policy: use the parameters of last iteration; if none, use current parameters
                if self._old_alpha_beta[n] is not None:
                    Alpha_old, Beta_old = self._old_alpha_beta[n]
                    Alpha_old = Alpha_old.to(device)
                    Beta_old = Beta_old.to(device)
                else:
                    Alpha_old = Alpha_new.detach()
                    Beta_old = Beta_new.detach()
                dist_old = torch.distributions.Beta(Alpha_old, Beta_old)
                # sample action from old policy
                mask_sample = dist_old.sample()
                with torch.no_grad():
                    separated_audio = recover_wav(mag_mix_unwarp, phase_mix_unwarp, mask_sample)
                    sep_features_ib = get_feature(ib_model, separated_audio, 'audio', mag_mix.device)
                if self.config['marssep']['strategy'] == 'pooling':
                    feat_gt = self.modal_pooling(batch['audio_feat'][n], batch['text_feat'][n], batch['frames_feat'][n].mean(1))
                    reward = F.cosine_similarity(sep_features_ib, feat_gt.detach())
                else:
                    reward_a2a, reward_t2a, reward_v2a = 0, 0, 0
                    if 'audio' in self.config['marssep']['modalities']:
                        reward_a2a = F.cosine_similarity(sep_features_ib, batch['audio_feat'][n].detach())
                    if 'text' in self.config['marssep']['modalities']:
                        reward_t2a = F.cosine_similarity(sep_features_ib, batch['text_feat'][n].detach())
                    if 'video' in self.config['marssep']['modalities']:
                        reward_v2a = F.cosine_similarity(sep_features_ib, batch['frames_feat'][n].mean(1).detach())
                    # query-mixup
                    if self.config['marssep']['strategy'] == 'mixup':
                        normalized_weights = F.normalize(self.weights, dim=0)
                        reward = normalized_weights[0] * reward_a2a + normalized_weights[1] * reward_t2a + normalized_weights[2] * reward_v2a
                    elif self.config['marssep']['strategy'] == 'adaptive':
                        alpha = 0.5 if reward_t2a.mean() > 0.3 else 0.8
                        reward = reward_a2a * alpha + reward_t2a * (1 - alpha) / 2 + reward_v2a * (1 - alpha) / 2
                new_baseline = beta_baseline * baseline + (1 - beta_baseline) * reward.mean().item()
                # REINFORCE style advantage
                adv = reward - baseline
                # GRPO on batch level
                if use_grpo:
                    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + eps)
                # probability ratio r = pi_new(a|s) / pi_old(a|s)
                logp_old = dist_old.log_prob(mask_sample).detach()
                logp_new = dist_new.log_prob(mask_sample)
                ratio = torch.exp(logp_new - logp_old)
                # PPO-clip surrogate
                adv_b = adv[:, None, None, None].detach() # broadcast to mask dimension; no backprop
                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * adv_b
                pg_obj = torch.min(surr1, surr2).mean()
                # entropy and KL
                entropy = dist_new.entropy().mean()
                kl = torch.distributions.kl.kl_divergence(dist_new, dist_old).mean()
                total_loss = -pg_obj - entropy_coef * entropy + kl_coef * kl
                rl_losses.append(total_loss)
                # update baseline at the end of iteration (scalar)
                baseline = new_baseline
            # update old policy
            with torch.no_grad():
                self._old_alpha_beta = [
                    ( (1 + 9 * pred_masks[i]).detach().cpu(),
                     (1 + 9 * (1 - pred_masks[i])).detach().cpu() )
                    for i in range(N)
                ]
        # Compute the loss
        loss = torch.mean(
            torch.stack(
                [
                    F.binary_cross_entropy(pred_masks[n], gt_masks[n], weight)
                    for n in range(N)
                ]
            )
        )
        if self.config['marssep']['strategy'] != 'base':
            rl_loss = torch.stack(rl_losses).mean()
            gamma = 0.01
            loss += gamma * rl_loss
        
        return (
            loss,
            {
                "pred_masks": [p.detach() for p in pred_masks],
                "gt_masks": [g.detach() for g in gt_masks],
                "mag_mix": mag_mix.detach(),
                "mags": [x.detach() for x in mags],
                "weight": weight.detach(),
            },
        )

    def infer(self, mag_mix, img_emb, n_mix=1):
        N = n_mix

        # Pass through the frame net -> Bx1xC
        feat_frames_pre = [self.frame_net(img_emb[n]) for n in range(N)]
        feat_frames = [torch.sigmoid(feat) for feat in feat_frames_pre]

        mag_mix = mag_mix + 1e-10

        B = mag_mix.size(0)
        T = mag_mix.size(3)

        # Warp the spectrogram
        if self.use_log_freq:
            grid_warp = torch.from_numpy(
                utils.warpgrid(B, 256, T, warp=True)
            ).to(mag_mix.device)
            mag_mix = F.grid_sample(mag_mix, grid_warp, align_corners=True)

        # Compute log magnitude
        log_mag_mix = torch.log(mag_mix).detach()

        # Pass through the sound net -> BxCxHxW
        feat_sound = self.sound_net(log_mag_mix)

        # Pass through the synth net
        pred_masks = [
            self.synth_net(feat_frames[n], feat_sound) for n in range(N)
        ]

        # Activate with Sigmoid function if using binary mask
        if self.use_binary_mask:
            pred_masks = [torch.sigmoid(mask) for mask in pred_masks]

        return pred_masks

    def infer2(self, batch, img_emb):
        N = self.n_mix
        mag_mix = batch["mag_mix"]
        mags = batch["mags"]

        # Pass through the frame net -> Bx1xC
        feat_frames_pre = [self.frame_net(img_emb[0])]
        feat_frames = [torch.sigmoid(feat) for feat in feat_frames_pre]

        mag_mix = mag_mix + 1e-10

        B = mag_mix.size(0)
        T = mag_mix.size(3)

        # Warp the spectrogram
        if self.use_log_freq:
            grid_warp = torch.from_numpy(
                utils.warpgrid(B, 256, T, warp=True)
            ).to(mag_mix.device)
            mag_mix = F.grid_sample(mag_mix, grid_warp, align_corners=True)
            for n in range(N):
                mags[n] = F.grid_sample(mags[n], grid_warp, align_corners=True)

        # Calculate loss weighting coefficient (magnitude of input mixture)
        if self.use_weighted_loss:
            weight = torch.log1p(mag_mix)
            weight = torch.clamp(weight, 1e-3, 10)
        else:
            weight = torch.ones_like(mag_mix)

        # Compute ground truth masks after warping!
        gt_masks = [None] * N
        for n in range(N):
            if self.use_binary_mask:
                gt_masks[n] = (mags[n] > 0.5 * mag_mix).float()
            else:
                gt_masks[n] = mags[n] / sum(mags[n])
                gt_masks[n].clamp_(0.0, 1.0)

        # Compute log magnitude
        log_mag_mix = torch.log(mag_mix).detach()

        # Pass through the sound net -> BxCxHxW
        feat_sound = self.sound_net(log_mag_mix)

        # Pass through the synth net
        pred_masks = [self.synth_net(feat_frames[0], feat_sound)]

        # Activate with Sigmoid function if using binary mask
        if self.use_binary_mask:
            pred_masks = [torch.sigmoid(pred_masks[0])]
        # print("pred_masks[0]", pred_masks[0].shape)
        # print("sum of total", pred_masks[0].numel())
        # print("sum of ones", pred_masks[0].sum().item())

        return {
            "pred_masks": pred_masks,
            "gt_masks": gt_masks,
            "mag_mix": mag_mix,
            "mags": mags,
            "weight": weight,
        }

    def infer3(self, batch, img_emb):

        mag_mix = batch["mag_mix"]

        # Pass through the frame net -> Bx1xC
        feat_frames_pre = [self.frame_net(img_emb)]
        feat_frames = [torch.sigmoid(feat) for feat in feat_frames_pre]

        mag_mix = mag_mix + 1e-10

        B = mag_mix.size(0)
        T = mag_mix.size(3)

        # Warp the spectrogram
        if self.use_log_freq:
            grid_warp = torch.from_numpy(
                utils.warpgrid(B, 256, T, warp=True)
            ).to(mag_mix.device)
            mag_mix = F.grid_sample(mag_mix, grid_warp, align_corners=True)

        # Calculate loss weighting coefficient (magnitude of input mixture)
        if self.use_weighted_loss:
            weight = torch.log1p(mag_mix)
            weight = torch.clamp(weight, 1e-3, 10)
        else:
            weight = torch.ones_like(mag_mix)

        # Compute log magnitude
        log_mag_mix = torch.log(mag_mix).detach()

        # Pass through the sound net -> BxCxHxW
        feat_sound = self.sound_net(log_mag_mix)

        # Pass through the synth net
        pred_masks = [self.synth_net(feat_frames[0], feat_sound)]

        # Get the input to the PIT stream
        # mean_feat_frames_pre = feat_frames_pre[0]
        # feat_pit_pre = [net(mean_feat_frames_pre) for net in self.pit_nets]
        # feat_pit = [torch.sigmoid(feat) for feat in feat_pit_pre]

        # Pass through the synth net for the PIT stream
        # pit_masks = [self.synth_net(feat, feat_sound) for feat in feat_pit]

        # Mean activation
        mean_act = torch.mean(torch.sigmoid(pred_masks[0]))
        # mean_pit_act = torch.mean(
        #     torch.sigmoid(pit_masks[0]) + torch.sigmoid(pit_masks[1])
        # )

        return {
            "pred_masks": pred_masks,
            # "pit_masks": pit_masks,
            "mag_mix": mag_mix,
            "weight": weight,
            "mean_act": mean_act,
            # "mean_pit_act": mean_pit_act,
        }


class ResnetDilated(nn.Module):
    def __init__(self, orig_resnet, pool_type="maxpool", dilate_scale=16):
        super().__init__()

        self.pool_type = pool_type

        if dilate_scale == 8:
            orig_resnet.layer3.apply(
                functools.partial(self._nostride_dilate, dilate=2)
            )
            orig_resnet.layer4.apply(
                functools.partial(self._nostride_dilate, dilate=4)
            )
        elif dilate_scale == 16:
            orig_resnet.layer4.apply(
                functools.partial(self._nostride_dilate, dilate=2)
            )

        self.features = nn.Sequential(*list(orig_resnet.children())[:-2])

    def _nostride_dilate(self, m, dilate):
        classname = m.__class__.__name__
        if classname.find("Conv") != -1:
            # Convolution layers with stride
            if m.stride == (2, 2):
                m.stride = (1, 1)
                if m.kernel_size == (3, 3):
                    m.dilation = (dilate // 2, dilate // 2)
                    m.padding = (dilate // 2, dilate // 2)
            # Other convolution layers
            else:
                if m.kernel_size == (3, 3):
                    m.dilation = (dilate, dilate)
                    m.padding = (dilate, dilate)

    def forward(self, x, pool=True):
        x = self.features(x)

        if not pool:
            return x

        if self.pool_type == "avgpool":
            x = F.adaptive_avg_pool2d(x, 1)
        elif self.pool_type == "maxpool":
            x = F.adaptive_max_pool2d(x, 1)

        x = x.view(x.size(0), x.size(1))
        return x


class UNetBlock(nn.Module):
    """A U-Net block that defines the submodule with skip connection.

    X ---------------------identity-------------------- X
      |-- downsampling --| submodule |-- upsampling --|

    """

    def __init__(
            self,
            outer_nc,
            inner_input_nc,
            input_nc=None,
            submodule=None,
            outermost=False,
            innermost=False,
            use_dropout=False,
            inner_output_nc=None,
            noskip=False,
    ):
        super().__init__()
        self.outermost = outermost
        self.noskip = noskip
        use_bias = False
        if input_nc is None:
            input_nc = outer_nc
        if innermost:
            inner_output_nc = inner_input_nc
        elif inner_output_nc is None:
            inner_output_nc = 2 * inner_input_nc

        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = nn.BatchNorm2d(inner_input_nc)
        uprelu = nn.ReLU(True)
        upnorm = nn.BatchNorm2d(outer_nc)
        upsample = nn.Upsample(
            scale_factor=2, mode="bilinear", align_corners=True
        )

        if outermost:
            downconv = nn.Conv2d(
                input_nc,
                inner_input_nc,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=use_bias,
            )
            upconv = nn.Conv2d(
                inner_output_nc, outer_nc, kernel_size=3, padding=1
            )

            down = [downconv]
            up = [uprelu, upsample, upconv]
            model = down + [submodule] + up
        elif innermost:
            downconv = nn.Conv2d(
                input_nc,
                inner_input_nc,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=use_bias,
            )
            upconv = nn.Conv2d(
                inner_output_nc,
                outer_nc,
                kernel_size=3,
                padding=1,
                bias=use_bias,
            )

            down = [downrelu, downconv]
            up = [uprelu, upsample, upconv, upnorm]
            model = down + up
        else:
            downconv = nn.Conv2d(
                input_nc,
                inner_input_nc,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=use_bias,
            )
            upconv = nn.Conv2d(
                inner_output_nc,
                outer_nc,
                kernel_size=3,
                padding=1,
                bias=use_bias,
            )
            down = [downrelu, downconv, downnorm]
            up = [uprelu, upsample, upconv, upnorm]

            if use_dropout:
                model = down + [submodule] + up + [nn.Dropout(0.5)]
            else:
                model = down + [submodule] + up

        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost or self.noskip:
            return self.model(x)
        else:
            return torch.cat([x, self.model(x)], 1)


class UNet(nn.Module):
    """A UNet model."""

    def __init__(
            self,
            in_dim=1,
            out_dim=64,
            num_downs=5,
            ngf=64,
            use_dropout=False,
    ):
        super().__init__()

        # Construct the U-Net structure
        unet_block = UNetBlock(
            ngf * 8, ngf * 8, input_nc=None, submodule=None, innermost=True
        )
        for i in range(num_downs - 5):
            unet_block = UNetBlock(
                ngf * 8,
                ngf * 8,
                input_nc=None,
                submodule=unet_block,
                use_dropout=use_dropout,
            )
        unet_block = UNetBlock(
            ngf * 4, ngf * 8, input_nc=None, submodule=unet_block
        )
        unet_block = UNetBlock(
            ngf * 2, ngf * 4, input_nc=None, submodule=unet_block
        )
        unet_block = UNetBlock(
            ngf, ngf * 2, input_nc=None, submodule=unet_block
        )
        unet_block = UNetBlock(
            out_dim,
            ngf,
            input_nc=in_dim,
            submodule=unet_block,
            outermost=True,
        )

        self.bn0 = nn.BatchNorm2d(in_dim)
        self.unet_block = unet_block

    def forward(self, x):
        x = self.bn0(x)
        x = self.unet_block(x)
        return x


class CondUNetBlock(nn.Module):
    """A U-Net block that defines the submodule with skip connection.

    X ---------------------identity-------------------- X
      |-- downsampling --| submodule |-- upsampling --|

    """

    def __init__(
            self,
            outer_nc,
            inner_input_nc,
            input_nc=None,
            submodule=None,
            outermost=False,
            innermost=False,
            inner_output_nc=None,
            noskip=False,
            cond_nc=None,
    ):
        super().__init__()
        self.outermost = outermost
        self.innermost = innermost
        self.noskip = noskip
        self.cond_nc = cond_nc
        self.submodule = submodule

        use_bias = False
        if input_nc is None:
            input_nc = outer_nc
        if innermost:
            assert cond_nc > 0
            inner_output_nc = inner_input_nc + cond_nc
        elif inner_output_nc is None:
            inner_output_nc = 2 * inner_input_nc

        self.downnorm = nn.BatchNorm2d(inner_input_nc)
        self.uprelu = nn.ReLU(True)
        self.upsample = nn.Upsample(
            scale_factor=2, mode="bilinear", align_corners=True
        )

        if outermost:
            self.downconv = nn.Conv2d(
                input_nc,
                inner_input_nc,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=use_bias,
            )
            self.upconv = nn.Conv2d(
                inner_output_nc, outer_nc, kernel_size=3, padding=1
            )

        elif innermost:
            self.downrelu = nn.LeakyReLU(0.2, True)
            self.downconv = nn.Conv2d(
                input_nc,
                inner_input_nc,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=use_bias,
            )
            self.upconv = nn.Conv2d(
                inner_output_nc,
                outer_nc,
                kernel_size=3,
                padding=1,
                bias=use_bias,
            )
            self.upnorm = nn.BatchNorm2d(outer_nc)

        else:
            self.downrelu = nn.LeakyReLU(0.2, True)
            self.downconv = nn.Conv2d(
                input_nc,
                inner_input_nc,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=use_bias,
            )
            self.upconv = nn.Conv2d(
                inner_output_nc,
                outer_nc,
                kernel_size=3,
                padding=1,
                bias=use_bias,
            )
            self.upnorm = nn.BatchNorm2d(outer_nc)

    def forward(self, x, cond):
        if self.outermost:
            x_ = self.downconv(x)
            x_ = self.submodule(x_, cond)
            x_ = self.upconv(self.upsample(self.uprelu(x_)))

        elif self.innermost:
            x_ = self.downconv(self.downrelu(x))

            B, _, H, W = x_.size()
            cond_ = cond.unsqueeze(-1).unsqueeze(-1) * torch.ones(
                (B, self.cond_nc, H, W), device=x_.device
            )
            x_ = torch.concat((x_, cond_), 1)

            x_ = self.upnorm(self.upconv(self.upsample(self.uprelu(x_))))

        else:
            x_ = self.downnorm(self.downconv(self.downrelu(x)))
            x_ = self.submodule(x_, cond)
            x_ = self.upnorm(self.upconv(self.upsample(self.uprelu(x_))))

        if self.outermost or self.noskip:
            return x_
        else:
            return torch.cat([x, x_], 1)


class CondUNet(nn.Module):
    """A UNet model."""

    def __init__(
            self,
            in_dim=1,
            out_dim=64,
            cond_dim=32,
            num_downs=5,
            ngf=64,
            use_dropout=False,
    ):
        super().__init__()

        # Construct the U-Net structure
        unet_block = CondUNetBlock(
            ngf * 8,
            ngf * 8,
            input_nc=None,
            submodule=None,
            innermost=True,
            cond_nc=cond_dim,
        )
        for _ in range(num_downs - 5):
            unet_block = CondUNetBlock(
                ngf * 8, ngf * 8, input_nc=None, submodule=unet_block
            )
        unet_block = CondUNetBlock(
            ngf * 4, ngf * 8, input_nc=None, submodule=unet_block
        )
        unet_block = CondUNetBlock(
            ngf * 2, ngf * 4, input_nc=None, submodule=unet_block
        )
        unet_block = CondUNetBlock(
            ngf, ngf * 2, input_nc=None, submodule=unet_block
        )
        unet_block = CondUNetBlock(
            out_dim,
            ngf,
            input_nc=in_dim,
            submodule=unet_block,
            outermost=True,
        )

        self.bn0 = nn.BatchNorm2d(in_dim)
        self.unet_block = unet_block

    def forward(self, x, cond):
        x = self.bn0(x)
        x = self.unet_block(x, cond)
        return x


class InnerProd(nn.Module):
    def __init__(self, fc_dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(fc_dim))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, feat_img, feat_sound):
        sound_size = feat_sound.size()
        B, C = sound_size[0], sound_size[1]
        feat_img = feat_img.view(B, 1, C)
        z = torch.bmm(feat_img * self.scale, feat_sound.view(B, C, -1)).view(
            B, 1, *sound_size[2:]
        )
        z = z + self.bias
        return z

    def forward_nosum(self, feat_img, feat_sound):
        (B, C, H, W) = feat_sound.size()
        feat_img = feat_img.view(B, C)
        z = (feat_img * self.scale).view(B, C, 1, 1) * feat_sound
        z = z + self.bias
        return z

    # inference purposes
    def forward_pixelwise(self, feats_img, feat_sound):
        (B, C, HI, WI) = feats_img.size()
        (B, C, HS, WS) = feat_sound.size()
        feats_img = feats_img.view(B, C, HI * WI)
        feats_img = feats_img.transpose(1, 2)
        feat_sound = feat_sound.view(B, C, HS * WS)
        z = torch.bmm(feats_img * self.scale, feat_sound).view(
            B, HI, WI, HS, WS
        )
        z = z + self.bias
        return z


class Bias(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, feat_img, feat_sound):
        (B, C, H, W) = feat_sound.size()
        feat_img = feat_img.view(B, 1, C)
        z = torch.bmm(feat_img, feat_sound.view(B, C, H * W)).view(B, 1, H, W)
        z = z + self.bias
        return z

    def forward_nosum(self, feat_img, feat_sound):
        (B, C, H, W) = feat_sound.size()
        z = feat_img.view(B, C, 1, 1) * feat_sound
        z = z + self.bias
        return z

    # inference purposes
    def forward_pixelwise(self, feats_img, feat_sound):
        (B, C, HI, WI) = feats_img.size()
        (B, C, HS, WS) = feat_sound.size()
        feats_img = feats_img.view(B, C, HI * WI)
        feats_img = feats_img.transpose(1, 2)
        feat_sound = feat_sound.view(B, C, HS * WS)
        z = torch.bmm(feats_img, feat_sound).view(B, HI, WI, HS, WS)
        z = z + self.bias
        return z
