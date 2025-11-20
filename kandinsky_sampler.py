import torch
from tqdm import trange
from typing_extensions import override
from comfy_api.latest import io
import comfy.utils
import comfy.model_management
import server
from threading import Thread
import io as pyio
import time
import struct
from PIL import Image
import torch.nn.functional as F

from .src.kandinsky.magcache_utils import set_magcache_params, disable_magcache
from .src.kandinsky.models.utils import fast_sta_nabla
from .src.kandinsky.models.attention import set_sage_attention

serv = server.PromptServer.instance

@torch.no_grad()
def decode_latent2rgb_hunyuan(latents):
    rgb_factors = torch.tensor([
        [-0.0395, -0.0331,  0.0445], [ 0.0696,  0.0795,  0.0518],
        [ 0.0135, -0.0945, -0.0282], [ 0.0108, -0.0250, -0.0765],
        [-0.0209,  0.0032,  0.0224], [-0.0804, -0.0254, -0.0639],
        [-0.0991,  0.0271, -0.0669], [-0.0646, -0.0422, -0.0400],
        [-0.0696, -0.0595, -0.0894], [-0.0799, -0.0208, -0.0375],
        [ 0.1166,  0.1627,  0.0962], [ 0.1165,  0.0432,  0.0407],
        [-0.2315, -0.1920, -0.1355], [-0.0270,  0.0401, -0.0821],
        [-0.0616, -0.0997, -0.0727], [ 0.0249, -0.0469, -0.1703]
    ], device=latents.device, dtype=latents.dtype).transpose(0, 1)

    rgb_bias = torch.tensor([0.0259, -0.0192, -0.0761],
                            device=latents.device, dtype=latents.dtype)

    num_frames = latents.shape[2]
    rgb_frames = []

    for t in range(num_frames):
        frame = latents[0, :, t, :, :].permute(1, 2, 0)
        rgb = torch.nn.functional.linear(frame, rgb_factors, bias=rgb_bias)
        rgb_frames.append(rgb)

    rgb_video = torch.stack(rgb_frames, dim=0)

    rgb_min = rgb_video.min()
    rgb_max = rgb_video.max()
    if rgb_max > rgb_min:
        rgb_video = (rgb_video - rgb_min) / (rgb_max - rgb_min)
    else:
        rgb_video = torch.zeros_like(rgb_video)

    rgb_video = rgb_video.permute(0, 3, 1, 2)

    rgb_video = torch.nn.functional.interpolate(
        rgb_video,
        scale_factor=8,
        mode="bicubic",
        align_corners=False
    )

    return rgb_video


class VideoPreviewerWrapper:
    def __init__(self, rate=16):
        self.first_preview = True
        self.last_time = 0
        self.c_index = 0
        self.rate = rate

    def decode_latent_to_preview_image(self, x0):
        if x0.ndim == 5:
            x0 = x0.squeeze(0).permute(1, 0, 2, 3)

        num_images = x0.size(0)
        new_time = time.time()
        num_previews = int((new_time - self.last_time) * self.rate)
        self.last_time = self.last_time + num_previews / self.rate

        if num_previews > num_images:
            num_previews = num_images
        elif num_previews <= 0:
            return None

        if self.first_preview:
            self.first_preview = False
            serv.send_sync(
                "VHS_latentpreview",
                {"length": num_images, "rate": self.rate, "id": serv.last_node_id},
            )
            self.last_time = new_time + 1 / self.rate

        if self.c_index + num_previews > num_images:
            x0 = x0.roll(-self.c_index, 0)[:num_previews]
        else:
            x0 = x0[self.c_index : self.c_index + num_previews]

        Thread(
            target=self.process_previews,
            args=(x0, self.c_index, num_images),
        ).start()

        self.c_index = (self.c_index + num_previews) % num_images
        return None

    def process_previews(self, image_tensor, ind, leng):
        max_size = 256

        try:
            previews = []
            for frame_latent in image_tensor:
                frame_5d = frame_latent.unsqueeze(0).unsqueeze(2)
                rgb_frame = decode_latent2rgb_hunyuan(frame_5d)
                previews.append(rgb_frame.squeeze(0))

            image_tensor = torch.stack(previews, dim=0)
            image_tensor = image_tensor.permute(0, 2, 3, 1)
        except Exception as e:
            print(f"Preview decode error: {e}")
            return

        if image_tensor.size(1) > max_size or image_tensor.size(2) > max_size:
            image_tensor = image_tensor.permute(0, 3, 1, 2)
            if image_tensor.size(2) < image_tensor.size(3):
                height = (max_size * image_tensor.size(2)) // image_tensor.size(3)
                image_tensor = F.interpolate(image_tensor, (height, max_size), mode="bilinear")
            else:
                width = (max_size * image_tensor.size(3)) // image_tensor.size(2)
                image_tensor = F.interpolate(image_tensor, (max_size, width), mode="bilinear")
            image_tensor = image_tensor.permute(0, 2, 3, 1)  # (N, H, W, 3)

        previews_ubyte = (
            image_tensor.clamp(0, 1)
            .mul(0xFF)
            .to(device="cpu", dtype=torch.uint8)
        )

        for preview in previews_ubyte:
            img = Image.fromarray(preview.numpy())
            message = pyio.BytesIO()
            message.write((1).to_bytes(length=4, byteorder="big") * 2)
            message.write(ind.to_bytes(length=4, byteorder="big"))
            message.write(struct.pack("16p", serv.last_node_id.encode("ascii")))
            img.save(message, format="JPEG", quality=95, compress_level=1)
            serv.send_sync(server.BinaryEventTypes.PREVIEW_IMAGE, message.getvalue(), serv.client_id)
            ind = (ind + 1) % leng


@torch.no_grad()
def get_sparse_params(conf, batch_shape, device):
    F_cond, H_cond, W_cond, C_cond = batch_shape
    patch_size = conf.model.dit_params.patch_size

    T = F_cond // patch_size[0]
    H = H_cond // patch_size[1]
    W = W_cond // patch_size[2]

    if conf.model.attention.type == "nabla":
        sta_mask = fast_sta_nabla(T, H // 8, W // 8, conf.model.attention.wT,
                                  conf.model.attention.wH, conf.model.attention.wW, device=device)
        sparse_params = {
            "sta_mask": sta_mask.unsqueeze_(0).unsqueeze_(0),
            "attention_type": conf.model.attention.type,
            "to_fractal": True,
            "P": conf.model.attention.P,
            "wT": conf.model.attention.wT,
            "wW": conf.model.attention.wW,
            "wH": conf.model.attention.wH,
            "add_sta": conf.model.attention.add_sta,
            "visual_shape": (T, H, W),
            "method": getattr(conf.model.attention, "method", "topcdf"),
        }
    else:
        sparse_params = None

    return sparse_params

@torch.no_grad()
def get_velocity(
    dit,
    model_input,
    t,
    text_embeds,
    null_text_embeds,
    visual_rope_pos,
    text_rope_pos,
    null_text_rope_pos,
    guidance_weight,
    conf,
    sparse_params=None,
):
    pred_velocity = dit(
        model_input,
        text_embeds["text_embeds"],
        text_embeds["pooled_embed"],
        t * 1000,
        visual_rope_pos,
        text_rope_pos,
        scale_factor=conf.metrics.scale_factor,
        sparse_params=sparse_params,
        attention_mask=text_embeds["attention_mask"],
    )

    if abs(guidance_weight - 1.0) > 1e-6:
        uncond_pred_velocity = dit(
            model_input,
            null_text_embeds["text_embeds"],
            null_text_embeds["pooled_embed"],
            t * 1000,
            visual_rope_pos,
            null_text_rope_pos,
            scale_factor=conf.metrics.scale_factor,
            sparse_params=sparse_params,
            attention_mask=null_text_embeds["attention_mask"],
        )
        pred_velocity = uncond_pred_velocity + guidance_weight * (pred_velocity - uncond_pred_velocity)

    return pred_velocity

@torch.no_grad()
def generate(
    diffusion_model,
    device,
    shape,
    steps,
    text_embed,
    null_embed,
    visual_rope_pos,
    text_rope_pos,
    null_text_rope_pos,
    cfg,
    scheduler_scale,
    conf,
    seed,
    pbar,
    visual_cond=None,
    visual_cond_mask=None,
    video_previewer=None,
    preview_interval=None,
):

    g = torch.Generator(device=device)
    g.manual_seed(seed)

    model_dtype = next(diffusion_model.parameters()).dtype
    current_latent = torch.randn(shape, generator=g, device=device, dtype=torch.float32)

    if torch.isnan(current_latent).any() or torch.isinf(current_latent).any():
        current_latent = torch.randn(shape, device=device, dtype=torch.float32)

    sparse_params = get_sparse_params(conf, shape, device)

    timesteps = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    timesteps = scheduler_scale * timesteps / (1 + (scheduler_scale - 1) * timesteps)

    for i in range(steps):
        t_now = timesteps[i]
        t_next = timesteps[i+1]
        dt = t_next - t_now

        if diffusion_model.visual_cond:
            visual_cond_input = torch.zeros_like(current_latent)
            visual_cond_mask_input = torch.zeros(
                [*current_latent.shape[:-1], 1], dtype=current_latent.dtype, device=current_latent.device
            )
            if visual_cond is not None:
                visual_cond_typed = visual_cond.to(device=current_latent.device, dtype=current_latent.dtype)
                current_latent[:1] = visual_cond_typed[:1]
                visual_cond_input[:1] = visual_cond_typed[:1]
                visual_cond_mask_input[:1] = 1
            model_input = torch.cat([current_latent, visual_cond_input, visual_cond_mask_input], dim=-1)
        else:
            model_input = current_latent

        pred_velocity = get_velocity(
            diffusion_model,
            model_input,
            t_now.unsqueeze(0),
            text_embed,
            null_embed,
            visual_rope_pos,
            text_rope_pos,
            null_text_rope_pos,
            cfg,
            conf,
            sparse_params=sparse_params,
        )

        if torch.isnan(pred_velocity).any() or torch.isinf(pred_velocity).any():
            pred_velocity = torch.nan_to_num(pred_velocity, nan=0.0, posinf=0.0, neginf=0.0)

        current_latent = current_latent + dt * pred_velocity

        if torch.isnan(current_latent).any() or torch.isinf(current_latent).any():
            current_latent = torch.nan_to_num(current_latent, nan=0.0, posinf=0.0, neginf=0.0)

        if video_previewer is not None and preview_interval and preview_interval > 0:
            if (i + 1) % preview_interval == 0:
                try:
                    try:
                        t_scalar = float(t_now)
                    except Exception:
                        t_scalar = 0.0

                    x0_approx = current_latent - t_scalar * pred_velocity
                    x0_approx = torch.nan_to_num(x0_approx, nan=0.0, posinf=0.0, neginf=0.0)

                    preview_latent = x0_approx.permute(3, 0, 1, 2).unsqueeze(0)
                    video_previewer.decode_latent_to_preview_image(preview_latent)
                except Exception as e:
                    print(f"Video preview error at step {i + 1}: {e}")
                    video_previewer = None

        pbar.update(1)

    return current_latent

class KandinskySampler(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KandinskyV5_Sampler",
            display_name="Kandinsky 5 Sampler",
            category="Kandinsky",
            description="Performs the specific Flow Matching sampling loop for Kandinsky-5 models.",
            inputs=[
                io.Model.Input("model", tooltip="The Kandinsky 5 model patcher from the Kandinsky 5 Loader."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Int.Input("steps", default=50, min=1, max=200, tooltip="50, 16 for distilled version."),
                io.Float.Input("cfg", default=5.0, min=1.0, max=20.0, step=0.1, tooltip="1.0 for distilled and nocfg, 5.0 for others."),
                io.Float.Input("scheduler_scale", default=10.0, min=1.0, max=20.0, step=0.1, tooltip="10.0 for 5s, 5.0 for 10s."),
                io.Boolean.Input("use_sage_attention", default=False, tooltip="Enable SageAttention for faster inference with lower memory usage."),
                io.Int.Input("preview_interval", default=0, min=0, max=100, tooltip="Show preview every N steps. 0 = disabled. Recommended: 5-10 for 50 steps."),
                io.Conditioning.Input("positive", tooltip="Positive conditioning from Kandinsky 5 Text Encode."),
                io.Conditioning.Input("negative", tooltip="Negative conditioning from Kandinsky 5 Text Encode."),
                io.Latent.Input("latent_image", tooltip="Empty latent from Empty Kandinsky 5 Latent."),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    @torch.no_grad()
    def execute(cls, model, seed, steps, cfg, scheduler_scale, use_sage_attention, preview_interval, positive, negative, latent_image) -> io.NodeOutput:
        patcher = model
        set_sage_attention(use_sage_attention)

        comfy.model_management.load_model_gpu(patcher)
        k_handler = patcher.model
        diffusion_model = k_handler.diffusion_model
        conf = k_handler.conf
        device = patcher.load_device
        model_dtype = next(diffusion_model.parameters()).dtype

        use_magcache = conf.get('use_magcache', False)
        is_magcache_active = hasattr(diffusion_model, '_magcache_enabled') and diffusion_model._magcache_enabled

        if use_magcache:
            if hasattr(conf, "magcache"):
                threshold = conf.get('magcache_threshold', 0.12)

                set_magcache_params(diffusion_model, conf.magcache.mag_ratios, steps,
                                  cfg == 1.0, threshold=threshold,
                                  start_percent=0.2, end_percent=1.0)
            else:
                print("Warning: use_magcache is True but no magcache config found")
        elif is_magcache_active:
            disable_magcache(diffusion_model)

        latent = latent_image["samples"].to(device)
        B, C, F, H, W = latent.shape

        visual_cond = None
        visual_cond_mask = None
        if "visual_cond" in latent_image and "visual_cond_mask" in latent_image:
            visual_cond = latent_image["visual_cond"].to(device=device)
            visual_cond_mask = latent_image["visual_cond_mask"].to(device=device)

        pos_cond = positive[0][1].get("kandinsky_embeds")
        neg_cond = negative[0][1].get("kandinsky_embeds")

        for key in pos_cond:
            if key == "attention_mask":
                if pos_cond[key] is not None:
                    pos_cond[key] = pos_cond[key].to(device=device, dtype=torch.bool)
                if neg_cond[key] is not None:
                    neg_cond[key] = neg_cond[key].to(device=device, dtype=torch.bool)
            else:
                pos_cond[key] = pos_cond[key].to(device=device, dtype=model_dtype)
                neg_cond[key] = neg_cond[key].to(device=device, dtype=model_dtype)

        patch_size = conf.model.dit_params.patch_size
        visual_rope_pos = [
            torch.arange(F // patch_size[0], device=device),
            torch.arange(H // patch_size[1], device=device),
            torch.arange(W // patch_size[2], device=device)
        ]

        text_rope_pos = torch.arange(pos_cond["text_embeds"].shape[1], device=device)
        null_text_rope_pos = torch.arange(neg_cond["text_embeds"].shape[1], device=device)

        output_latents = []
        pbar = comfy.utils.ProgressBar(steps * B)

        video_previewer = None
        if preview_interval > 0:
            try:
                video_previewer = VideoPreviewerWrapper(rate=16)
            except Exception as e:
                print(f"Could not initialize video previewer: {e}")
                video_previewer = None

        autocast_dtype = torch.bfloat16

        with torch.autocast(device_type=device.type, dtype=autocast_dtype):
            for i in range(B):
                current_seed = seed + i

                batch_visual_cond = None
                batch_visual_cond_mask = None
                if visual_cond is not None and visual_cond_mask is not None:
                    batch_visual_cond = visual_cond[i].permute(1, 2, 3, 0)
                    batch_visual_cond_mask = visual_cond_mask[i]

                final_latent_unbatched = generate(
                    diffusion_model,
                    device,
                    (F, H, W, C),
                    steps,
                    pos_cond,
                    neg_cond,
                    visual_rope_pos,
                    text_rope_pos,
                    null_text_rope_pos,
                    cfg,
                    scheduler_scale,
                    conf,
                    current_seed,
                    pbar,
                    visual_cond=batch_visual_cond,
                    visual_cond_mask=batch_visual_cond_mask,
                    video_previewer=video_previewer,
                    preview_interval=preview_interval,
                )

                if batch_visual_cond is not None:
                    batch_visual_cond_typed = batch_visual_cond.to(device=final_latent_unbatched.device, dtype=final_latent_unbatched.dtype)
                    final_latent_unbatched[:1] = batch_visual_cond_typed

                output_latents.append(final_latent_unbatched.permute(3, 0, 1, 2))

        final_latents = torch.stack(output_latents, dim=0)

        if hasattr(diffusion_model, 'clear_loaded_blocks'):
            diffusion_model.clear_loaded_blocks()

        if torch.isnan(final_latents).any() or torch.isinf(final_latents).any():
            final_latents = torch.nan_to_num(final_latents, nan=0.0, posinf=0.0, neginf=0.0)

        return io.NodeOutput({"samples": final_latents.to(comfy.model_management.intermediate_device())})
