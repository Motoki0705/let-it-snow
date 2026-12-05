"""Frozen CogVideoX weights and bounded component residency for Video-SDS."""

from contextlib import nullcontext
from pathlib import Path

import torch
from accelerate import cpu_offload
from diffusers import CogVideoXDPMScheduler, CogVideoXVideoToVideoPipeline
from diffusers.models.autoencoders.autoencoder_kl_cogvideox import CogVideoXCausalConv3d
from huggingface_hub import snapshot_download
from torch.utils.checkpoint import checkpoint

from guidance.cogvideox_guidance import CogVideoXDirectGuidance
from weather_io import MODEL_ID, MODEL_REVISION, atomic_write
from weather_vae import LayoutConv3d, StripedConv3d


def configure_vae_frame_batch(vae, frames):
    # Diffusers 0.30.3 batches samples in groups of eight by default.
    # A five-frame diagnostic needs the four-frame compression group.
    chunk = vae.num_sample_frames_batch_size
    if 1 < frames < chunk:
        chunk = vae.config.temporal_compression_ratio
    if frames > 1 and (frames < chunk or frames % chunk not in (0, 1)):
        raise ValueError(f"Cannot encode {frames} frames with VAE frame batch {chunk}")
    vae.num_sample_frames_batch_size = chunk


class EncoderStage(torch.nn.Module):
    """Checkpoint a VAE block while passing temporal convolution caches explicitly."""

    def __init__(self, block):
        super().__init__()
        self.block = block
        self.causal_convs = tuple(
            layer
            for layer in block.modules()
            if isinstance(layer, CogVideoXCausalConv3d)
        )

    def caches(self):
        return tuple(layer.conv_cache for layer in self.causal_convs)

    def set_caches(self, values):
        for layer, value in zip(self.causal_convs, values, strict=True):
            layer.conv_cache = value

    def forward(self, hidden, *args, **kwargs):
        def compute(sample, *incoming):
            previous = self.caches()
            self.set_caches(incoming)
            try:
                output = self.block(sample, *args, **kwargs)
                return output, self.caches()
            finally:
                self.set_caches(previous)

        output, outgoing = checkpoint(
            compute, hidden, *self.caches(), use_reentrant=False
        )
        self.set_caches(outgoing)
        return output


class FixedWeatherGuidance(CogVideoXDirectGuidance):
    def __init__(self, args, prompt, height, width):
        self.device = torch.device("cuda")
        self.weights_dtype = torch.bfloat16
        self.min_step = 20
        self.max_step = 980
        self.guidance_scale = 100.0
        self.sds_variant = "sds"
        self.strict_gradient = True
        self.num_frames = 5 if args.small_fixture else 9
        self.max_step_schedule = None
        self.spatial_size = (height, width)
        self.offload = args.offload
        self.cfg_execution = args.cfg_execution
        self.host_activations = args.host_activations
        prompt_key = {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "dtype": "bfloat16",
            "prompt": prompt,
            "negative_prompt": args.negative_prompt,
        }
        cache = Path(args.embedding_cache)
        snapshot = snapshot_download(
            MODEL_ID, revision=MODEL_REVISION, local_files_only=True
        )
        components = {}
        if cache.exists():
            stored = torch.load(cache, map_location="cpu", weights_only=True)
            if stored["key"] != prompt_key:
                raise ValueError(
                    "Cached T5 embeddings belong to a different prompt or model"
                )
            self.text_embeddings = stored["embeddings"]
            components = {"text_encoder": None, "tokenizer": None}
        self.pipe = CogVideoXVideoToVideoPipeline.from_pretrained(
            snapshot,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=self.weights_dtype,
            **components,
        )
        self.pipe.scheduler = CogVideoXDPMScheduler.from_config(
            self.pipe.scheduler.config
        )
        self.alphas = self.pipe.scheduler.alphas_cumprod.to(self.device)
        if not components:
            self.pipe.text_encoder.eval().requires_grad_(False)
            with torch.no_grad():
                positive, negative = self.pipe.encode_prompt(
                    prompt=prompt,
                    negative_prompt=args.negative_prompt,
                    do_classifier_free_guidance=True,
                    num_videos_per_prompt=1,
                    device=torch.device("cpu"),
                    dtype=self.weights_dtype,
                )
                self.text_embeddings = torch.cat([negative, positive], dim=0).cpu()
            atomic_write(
                cache,
                lambda h: torch.save(
                    {"key": prompt_key, "embeddings": self.text_embeddings}, h
                ),
            )
            self.pipe.text_encoder = None
            self.pipe.tokenizer = None
        self.pipe.vae.eval().requires_grad_(False)
        self.pipe.transformer.eval().requires_grad_(False)
        configure_vae_frame_batch(self.pipe.vae, self.num_frames)
        self.stripe_rows = args.vae_stripe_rows
        self.striped_convs = []
        self.layout_convs = []
        if args.vae_stripe_rows:
            for layer in self.pipe.vae.encoder.modules():
                if isinstance(layer, CogVideoXCausalConv3d):
                    layer.conv = StripedConv3d(layer.conv, args.vae_stripe_rows)
                    self.striped_convs.append(layer.conv)
        if args.vae_cudnn_layout:
            # Only the high-resolution resnets need the bounded cuDNN path.
            for layer in self.pipe.vae.encoder.down_blocks[0].modules():
                if isinstance(layer, CogVideoXCausalConv3d):
                    layer.conv = LayoutConv3d(layer.conv)
                    self.layout_convs.append(layer.conv)
            self.set_encoder_memory_optimization(True)
        if args.vae_checkpoint:
            encoder = self.pipe.vae.encoder
            encoder.down_blocks = torch.nn.ModuleList(
                EncoderStage(b) for b in encoder.down_blocks
            )
            encoder.mid_block = EncoderStage(encoder.mid_block)
        if args.vae_slicing:
            self.pipe.vae.enable_slicing()
        if args.vae_tiling:
            self.pipe.vae.enable_tiling()
        if args.attention_slicing:
            self.pipe.enable_attention_slicing()
        if self.offload == "sequential":
            cpu_offload(
                self.pipe.transformer,
                execution_device=self.device,
                offload_buffers=True,
            )
        elif self.offload == "none":
            self.pipe.transformer.to(self.device)
        # VAE remains on the execution device until input backward has completed.
        self.pipe.vae.to(self.device)

    def set_encoder_memory_optimization(self, enabled):
        for conv in self.striped_convs:
            conv.rows = self.stripe_rows if enabled else 0
        for conv in self.layout_convs:
            conv.set_channels_last(enabled)

    def predict_cfg(self, latents, embeddings, timesteps, rotary):
        if self.offload == "model":
            self.pipe.transformer.to(self.device)
        try:
            if self.cfg_execution == "batch":
                return super().predict_cfg(latents, embeddings, timesteps, rotary)
            return torch.cat(
                [
                    super(FixedWeatherGuidance, self).predict_cfg(
                        latents[i : i + 1],
                        embeddings[i : i + 1],
                        timesteps[i : i + 1],
                        rotary,
                    )
                    for i in range(2)
                ],
                dim=0,
            )
        finally:
            if self.offload == "model":
                self.pipe.transformer.to("cpu")

    def pixel_gradient(self, video, scaler, step):
        # Compute the upstream loss on the clip, then backpropagate through the
        # VAE while the weather frames are leaves. The renderer replays each
        # detached recurrent step below its own activation-memory bound.
        pixels = video.detach().requires_grad_(True)
        context = (
            torch.autograd.graph.save_on_cpu()
            if self.host_activations
            else torch.enable_grad()
        )
        trace = getattr(self, "sds_tensor_trace", None)
        layers = trace.vae_layers(self.pipe.vae.encoder) if trace else nullcontext()
        with layers:
            if trace:
                trace.observe("renderer.rgb", video)
            with context, torch.autocast("cuda", dtype=torch.float16):
                loss = self(pixels, num_frames=self.num_frames, current_step=step)[
                    "loss_sds_video"
                ]
            if trace:
                trace.observe("sds.loss", loss)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite Video-SDS loss")
            scaled_loss = scaler.scale(loss)
            if trace:
                trace.observe("sds.scaled_loss", scaled_loss)
            scaled_loss.backward()
        if trace:
            trace.observe("renderer.rgb_gradient", pixels.grad, phase="backward")
        if (
            pixels.grad is None
            or not torch.isfinite(pixels.grad).all()
            or not torch.any(pixels.grad)
        ):
            raise FloatingPointError(
                "Missing, all-zero or nonfinite Video-SDS RGB gradient"
            )
        return loss.detach(), pixels.grad.detach()
