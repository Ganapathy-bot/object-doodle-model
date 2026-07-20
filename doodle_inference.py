from __future__ import annotations

import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from peft import LoraConfig
from peft.utils import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import CLIPTextModel, CLIPTokenizer

# Avoid Windows OpenMP crash when torch + numpy both ship runtimes.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ProgressFn = Optional[Callable[[str, float], None]]


def _open_rgb_on_white(value) -> Image.Image:
    image = value.copy() if isinstance(value, Image.Image) else Image.open(value)
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white, rgba).convert("RGB")
    return image.convert("RGB")


def _fit_square(image: Image.Image, size: int) -> Image.Image:
    image = _open_rgb_on_white(image)
    width, height = image.size
    scale = min(size / width, size / height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    image = image.resize(new_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(image, ((size - new_size[0]) // 2, (size - new_size[1]) // 2))
    return canvas


def _to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _wide_conv(old: nn.Conv2d) -> nn.Conv2d:
    if old.in_channels != 4:
        raise ValueError(f"Expected a 4-channel base convolution, got {old.in_channels}")
    new = nn.Conv2d(
        in_channels=8,
        out_channels=old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        dilation=old.dilation,
        groups=old.groups,
        bias=old.bias is not None,
        padding_mode=old.padding_mode,
        device=old.weight.device,
        dtype=old.weight.dtype,
    )
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :4].copy_(old.weight)
        if old.bias is not None:
            new.bias.copy_(old.bias)
    return new


def _local_base_ready(local_dir: Path) -> bool:
    needed = [
        local_dir / "tokenizer" / "vocab.json",
        local_dir / "text_encoder" / "config.json",
        local_dir / "vae" / "config.json",
        local_dir / "unet" / "config.json",
        local_dir / "scheduler" / "scheduler_config.json",
    ]
    return all(p.exists() for p in needed)


def ensure_base_model(
    model_dir,
    repo_id: str | None = None,
    hf_token: str | None = None,
    progress: ProgressFn = None,
) -> str:
    """
    Ensure SD 1.5 weights live under model_dir/base_sd15 for fast local loads.
    First call downloads (~2–4 GB); later calls return the path immediately.
    """
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "model_config.json").read_text(encoding="utf-8"))
    repo_id = repo_id or config["base_model"]
    local_dir = model_dir / "base_sd15"

    if _local_base_ready(local_dir):
        if progress:
            progress("Base model ready (local cache)", 1.0)
        return str(local_dir)

    if progress:
        progress("Downloading SD 1.5 base once into base_sd15/ …", 0.05)

    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        token=hf_token,
        # Only pieces used by DoodleGenerator — skips safety checker etc.
        allow_patterns=[
            "model_index.json",
            "tokenizer/*",
            "text_encoder/*",
            "vae/*",
            "unet/*",
            "scheduler/*",
        ],
        ignore_patterns=[
            "*.msgpack",
            "*.h5",
            "*.ot",
            "*.ckpt",
            "safety_checker/*",
            "feature_extractor/*",
            "v1-5-pruned*",
            "v1-inference.yaml",
        ],
    )

    if not _local_base_ready(local_dir):
        raise RuntimeError(
            f"Base model download incomplete under {local_dir}. "
            "Check network / Hugging Face access and retry."
        )

    (local_dir / ".ready").write_text("ok", encoding="utf-8")
    if progress:
        progress("Base model downloaded", 0.35)
    return str(local_dir)


class DoodleGenerator:
    def __init__(
        self,
        model_dir,
        device=None,
        dtype=None,
        hf_token=None,
        progress: ProgressFn = None,
        prefer_local: bool = True,
    ):
        def report(msg: str, frac: float):
            if progress:
                progress(msg, frac)

        self.model_dir = Path(model_dir)
        self.config = json.loads((self.model_dir / "model_config.json").read_text(encoding="utf-8"))
        self.resolution = int(self.config["resolution"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if dtype is None:
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.dtype = dtype

        # Prefer fully-local base weights for fast reloads.
        remote_id = self.config["base_model"]
        local_base = self.model_dir / "base_sd15"
        if prefer_local and _local_base_ready(local_base):
            self.base_model = str(local_base)
            local_only = True
            report("Loading from local base_sd15 cache", 0.4)
        else:
            # Auto-cache on first load so next boots are local/fast.
            try:
                self.base_model = ensure_base_model(
                    self.model_dir, repo_id=remote_id, hf_token=hf_token, progress=progress
                )
                local_only = True
            except Exception:
                # Fall back to hub streaming if snapshot fails.
                self.base_model = remote_id
                local_only = False
                report(f"Loading base from Hugging Face: {remote_id}", 0.4)

        token_kw = {"token": hf_token} if hf_token else {}
        load_kwargs = {
            **token_kw,
            "torch_dtype": self.dtype,
            "low_cpu_mem_usage": True,
            "local_files_only": local_only,
        }

        report("Tokenizer…", 0.45)
        self.tokenizer = CLIPTokenizer.from_pretrained(
            self.base_model, subfolder="tokenizer", local_files_only=local_only, **token_kw
        )

        report("Text encoder…", 0.55)
        self.text_encoder = CLIPTextModel.from_pretrained(
            self.base_model, subfolder="text_encoder", **load_kwargs
        )

        report("VAE…", 0.65)
        self.vae = AutoencoderKL.from_pretrained(self.base_model, subfolder="vae", **load_kwargs)

        report("UNet…", 0.75)
        self.unet = UNet2DConditionModel.from_pretrained(
            self.base_model, subfolder="unet", **load_kwargs
        )

        report("Scheduler…", 0.82)
        # Load DDIM directly (used for inference) — one less conversion step.
        self.noise_scheduler = DDIMScheduler.from_pretrained(
            self.base_model, subfolder="scheduler", local_files_only=local_only, **token_kw
        )

        report("Applying doodle LoRA + 8-ch conv…", 0.88)
        self.unet.requires_grad_(False)
        self.unet.register_to_config(in_channels=8)
        self.unet.conv_in = _wide_conv(self.unet.conv_in)
        lora = self.config["lora"]
        self.unet.add_adapter(
            LoraConfig(
                r=int(lora["rank"]),
                lora_alpha=int(lora["alpha"]),
                lora_dropout=float(lora.get("dropout", 0.0)),
                init_lora_weights="gaussian",
                target_modules=list(lora["target_modules"]),
            )
        )
        state = load_file(str(self.model_dir / "lora_peft.safetensors"), device="cpu")
        incompatible = set_peft_model_state_dict(self.unet, state, adapter_name="default")
        unexpected = getattr(incompatible, "unexpected_keys", None) if incompatible is not None else None
        if unexpected:
            raise RuntimeError(f"Unexpected LoRA keys: {unexpected}")
        conv = load_file(str(self.model_dir / "conv_in.safetensors"), device="cpu")
        with torch.no_grad():
            self.unet.conv_in.weight.copy_(conv["weight"])
            if self.unet.conv_in.bias is not None and "bias" in conv:
                self.unet.conv_in.bias.copy_(conv["bias"])

        # LoRA parameters can be created in fp32; cast them for inference.
        for parameter in self.unet.parameters():
            if parameter.requires_grad and parameter.dtype != self.dtype:
                parameter.data = parameter.data.to(dtype=self.dtype)

        report(f"Moving weights to {self.device}…", 0.94)
        self.unet.to(self.device).eval()
        self.vae.to(self.device).eval()
        self.text_encoder.to(self.device).eval()

        if self.device.type == "cuda":
            try:
                self.unet.to(memory_format=torch.channels_last)
            except Exception:
                pass
            # Faster attention kernels when available (PyTorch 2+).
            try:
                self.unet.set_attn_processor(
                    __import__("diffusers.models.attention_processor", fromlist=["AttnProcessor2_0"]).AttnProcessor2_0()
                )
            except Exception:
                pass

        # Freeze for inference speed / memory.
        for mod in (self.unet, self.vae, self.text_encoder):
            for p in mod.parameters():
                p.requires_grad_(False)

        report("Model ready", 1.0)

    def _autocast(self):
        if self.device.type == "cuda" and self.dtype in (torch.float16, torch.bfloat16):
            return torch.autocast("cuda", dtype=self.dtype)
        return nullcontext()

    def _make_scheduler(self, steps: int) -> DDIMScheduler:
        scheduler = DDIMScheduler.from_config(self.noise_scheduler.config)
        scheduler.set_timesteps(steps, device=self.device)
        return scheduler

    @torch.inference_mode()
    def _embeddings(self, prompt, negative_prompt):
        ids = self.tokenizer(
            [prompt, negative_prompt],
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(self.device)
        with self._autocast():
            embeddings = self.text_encoder(ids, return_dict=False)[0]
        return embeddings[0:1], embeddings[1:2]

    @torch.inference_mode()
    def _decode(self, latents):
        with self._autocast():
            image = self.vae.decode(latents / self.vae.config.scaling_factor, return_dict=False)[0]
        image = (image / 2 + 0.5).clamp(0, 1)
        array = (image[0].float().cpu().permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(array)

    @torch.inference_mode()
    def from_image(
        self,
        image,
        prompt=None,
        negative_prompt=None,
        steps=30,
        text_guidance_scale=7.0,
        image_guidance_scale=1.5,
        seed=42,
        **kwargs,
    ):
        # kwargs (e.g. style=) ignored — used by Lite engine for API parity
        prompt = prompt or self.config["default_image_prompt"]
        negative_prompt = negative_prompt or self.config["default_negative_prompt"]
        prepared = _fit_square(_open_rgb_on_white(image), self.resolution)
        tensor = _to_tensor(prepared).unsqueeze(0).to(self.device, dtype=self.dtype)
        with self._autocast():
            source = self.vae.encode(tensor).latent_dist.mode()
        positive, negative = self._embeddings(prompt, negative_prompt)
        scheduler = self._make_scheduler(steps)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        latents = (
            torch.randn(source.shape, generator=generator, device=self.device, dtype=self.dtype)
            * scheduler.init_noise_sigma
        )
        for timestep in scheduler.timesteps:
            scaled = scheduler.scale_model_input(latents, timestep)
            model_input = torch.cat(
                [
                    torch.cat([scaled, source], 1),
                    torch.cat([scaled, source], 1),
                    torch.cat([scaled, torch.zeros_like(source)], 1),
                ],
                0,
            )
            embeddings = torch.cat([positive, negative, negative], 0)
            with self._autocast():
                prediction = self.unet(model_input, timestep, embeddings, return_dict=False)[0]
            text_noise, image_noise, uncond_noise = prediction.chunk(3)
            prediction = (
                uncond_noise
                + text_guidance_scale * (text_noise - image_noise)
                + image_guidance_scale * (image_noise - uncond_noise)
            )
            latents = scheduler.step(prediction, timestep, latents, return_dict=False)[0]
        return self._decode(latents)

    @torch.inference_mode()
    def from_text(
        self, prompt, negative_prompt=None, steps=30, guidance_scale=7.0, seed=42, **kwargs
    ):
        negative_prompt = negative_prompt or self.config["default_negative_prompt"]
        positive, negative = self._embeddings(prompt, negative_prompt)
        scheduler = self._make_scheduler(steps)
        shape = (1, self.vae.config.latent_channels, self.resolution // 8, self.resolution // 8)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        latents = (
            torch.randn(shape, generator=generator, device=self.device, dtype=self.dtype)
            * scheduler.init_noise_sigma
        )
        zero = torch.zeros_like(latents)
        for timestep in scheduler.timesteps:
            scaled = scheduler.scale_model_input(latents, timestep)
            model_input = torch.cat(
                [torch.cat([scaled, zero], 1), torch.cat([scaled, zero], 1)], 0
            )
            with self._autocast():
                prediction = self.unet(
                    model_input, timestep, torch.cat([positive, negative], 0), return_dict=False
                )[0]
            text_noise, uncond_noise = prediction.chunk(2)
            prediction = uncond_noise + guidance_scale * (text_noise - uncond_noise)
            latents = scheduler.step(prediction, timestep, latents, return_dict=False)[0]
        return self._decode(latents)
