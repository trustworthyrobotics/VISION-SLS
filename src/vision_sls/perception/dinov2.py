"""DINOv2, https://github.com/facebookresearch/dinov2, Apache License 2.0, see THIRD_PARTY.md. Needs torch and torchvision."""

import functools
from collections.abc import Iterable
from typing import Any

import torch
from torchvision import transforms
from tqdm import tqdm

# mean and standard deviation of the colours of ImageNet, which DINOv2 was trained with
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# The code of DINOv2, at the version that the results were made with: the main branch changes
REPOSITORY = "facebookresearch/dinov2:b8931f7bf91576930313be2c6d6af376033b35f0"
SIZES = ("vitl14", "vitg14")  # those of the perception networks


def load_dino_v2_model(size: str = "vitg14") -> Any:
    """The pretrained network, for images of any size. Downloads it on first use."""
    if size not in SIZES:
        raise ValueError(f"unknown size of DINOv2 {size!r}, choose from {', '.join(SIZES)}")
    # skip_validation: PyTorch otherwise accepts only the last commit of a branch
    model = torch.hub.load(REPOSITORY, f"dinov2_{size}", skip_validation=True)
    model.eval()
    model.patch_embed.forward = functools.partial(patch_embed_forward, model.patch_embed)
    return model


def patch_embed_forward(patch_embed: Any, x: torch.Tensor) -> torch.Tensor:
    """Modified from dinov2.layers.PatchEmbed.forward to remove the assert on the patch size, for images of any size."""
    x = patch_embed.proj(x)  # B C H W
    height, width = x.shape[2:]
    x = patch_embed.norm(x.flatten(2).transpose(1, 2))  # B HW C
    if not patch_embed.flatten_embedding:
        x = x.reshape(-1, height, width, patch_embed.embed_dim)  # B H W C
    return x


def get_dino_v2_preprocess(
    resize_size: int = 256,
    interpolation: transforms.InterpolationMode = transforms.InterpolationMode.BICUBIC,
    crop_size: int = 224,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    center_crop: bool = False,
) -> transforms.Compose:
    """Modified from https://github.com/facebookresearch/dinov2/blob/main/dinov2/data/transforms.py#L78

    :param center_crop: resize to resize_size and keep the centre, instead of resizing to crop_size
    """
    if center_crop:
        resize = [transforms.Resize(resize_size, interpolation=interpolation), transforms.CenterCrop(crop_size)]
    else:
        resize = [transforms.Resize(crop_size, interpolation=interpolation)]
    return transforms.Compose([*resize, transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])


class FeatureExtractor:
    """From RGB images to the class tokens of DINOv2."""

    def __init__(self, size: str, device: str | torch.device):
        self.device = device
        self.preprocess, self.to_image = get_dino_v2_preprocess(), transforms.ToPILImage()
        self.network = load_dino_v2_model(size).to(device)

    def __call__(self, images: Iterable[torch.Tensor]) -> torch.Tensor:
        """:param images: [height, width, 3] each, uint8, processed as one batch
        :return: [n, features], on the CPU
        """
        batch = torch.stack([self.preprocess(self.to_image(image.permute(2, 0, 1))) for image in images])
        with torch.no_grad():
            return self.network.forward_features(batch.to(self.device))["x_norm_clstoken"].cpu()


def extract_dino_v2_features(images: torch.Tensor, device: str | torch.device, size: str = "vitg14",
                             batch_size: int = 32) -> torch.Tensor:
    """Class tokens [n, features] of the images [n, height, width, 3], in batches that fit in the memory."""
    extract = FeatureExtractor(size, device)
    return torch.cat([extract(batch) for batch in tqdm(images.split(batch_size), desc="DINOv2 features")])
