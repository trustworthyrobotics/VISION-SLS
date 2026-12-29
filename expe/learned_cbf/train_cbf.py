"""Train the network of the learned CBF on the images of generate_cbf_data.py: python expe/learned_cbf/train_cbf.py, see --help.

The images only differ around the car. So the convolutions run once on the background and, for each image, on the patch
that differs. That gives the same outputs and gradients as the full images (tests/test_cbf.py), about 5 times faster on an
M1: 200 images/s.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vision_sls.perception.distance import DistanceNetwork


def pick(images, image, rows, columns):
    """Pixels of images [k, c, h, w], at the rows [n, m] and columns [n, m] of image [n]: [n, c, m, m]."""
    if images.requires_grad:  # Apple GPUs need this: from a transposed gradient, PyTorch 2.0 gets those of a convolution wrong
        images.register_hook(lambda gradient: gradient.contiguous())
    _, channels, height, width = images.shape
    pixels = (image[:, None, None] * height + rows[:, :, None]) * width + columns[:, None, :]
    flat = images.transpose(0, 1).reshape(channels, -1)
    return flat.index_select(1, pixels.flatten()).view(channels, *pixels.shape).transpose(0, 1)  # fast on Apple GPUs


def convolve(layer, background, patches, corners):
    """A convolution of the images that are the background except for a patch each.

    :param corners: [n, 2], first row and column of each patch
    :return: the same for the result: background, patches and corners
    """
    kernel, stride, padding = layer.kernel_size[0], layer.stride[0], layer.padding[0]
    n, _, size, _ = patches.shape
    background = F.pad(background, [padding] * 4)
    corners = corners + padding
    result = F.conv2d(background, layer.weight, layer.bias, stride)
    # the outputs that see a pixel of the patch: as many for each image, and all inside the result
    reach = min((size + kernel - 2) // stride + 1, result.shape[-1])
    first = torch.div(corners - kernel + stride, stride, rounding_mode="floor").clamp(0, result.shape[-1] - reach)
    pixels = first[:, :, None] * stride + torch.arange((reach - 1) * stride + kernel, device=corners.device)  # their inputs
    inside = pixels - corners[:, :, None]
    known = (inside >= 0) & (inside < size)
    inside, image = inside.clamp(0, size - 1), torch.arange(n, device=corners.device)
    inputs = torch.where((known[:, 0, :, None] & known[:, 1, None, :])[:, None],
                         pick(patches, image, inside[:, 0], inside[:, 1]),
                         pick(background, 0 * image, pixels[:, 0], pixels[:, 1]))
    return result, F.conv2d(inputs, layer.weight, layer.bias, stride), first


def visible(background, patches, corners):
    """Where each image shows the background, 1 or 0: [n, h, w]."""
    lines = [torch.arange(size, device=corners.device) - corners[:, axis, None]
             for axis, size in enumerate(background.shape[2:])]
    rows, columns = ((line >= 0) & (line < patches.shape[-1]) for line in lines)
    return 1 - (rows[:, :, None] & columns[:, None, :]).to(background.dtype)


def normalise(layer, background, patches, corners):
    """Batch normalisation, with the mean and variance over all pixels of all images."""
    if layer.training:
        count = len(patches) * background.shape[2] * background.shape[3]
        times = visible(background, patches, corners).sum(0)  # that a pixel of the background is seen

        def mean_of(function):
            return ((function(background)[0] * times).sum((1, 2)) + function(patches).sum((0, 2, 3)))[:, None, None] / count

        mean = mean_of(lambda x: x)
        variance = mean_of(lambda x: (x - mean) ** 2)
        with torch.no_grad():
            for running, value in ((layer.running_mean, mean), (layer.running_var, variance * count / (count - 1))):
                running.mul_(1 - layer.momentum).add_(value.flatten(), alpha=layer.momentum)
            layer.num_batches_tracked += 1
    else:
        mean, variance = layer.running_mean[:, None, None], layer.running_var[:, None, None]
    scale, shift = layer.weight[:, None, None] / (variance + layer.eps).sqrt(), layer.bias[:, None, None]
    return (background - mean) * scale + shift, (patches - mean) * scale + shift


def forward(network, background, patches, corners):
    """network(images), from the background [1, 3, h, w], the patches [n, 3, m, m] and their corners [n, 2]."""
    for layer in network.features[:-1]:
        if isinstance(layer, nn.Conv2d):
            background, patches, corners = convolve(layer, background, patches, corners)
        elif isinstance(layer, nn.BatchNorm2d):
            background, patches = normalise(layer, background, patches, corners)
        else:
            background, patches = F.silu(background), F.silu(patches)
    shown = visible(background, patches, corners).flatten(1) @ background[0].flatten(1).T
    return network.head((shown + patches.sum((2, 3))) / (background.shape[2] * background.shape[3]))


def load(files):
    """Background, patches, corners and scaled distances. The patches stay in the memory of the computer, as bytes."""
    chunks = [np.load(file) for file in files]
    background, corners, distances = (chunks[0]["background"], *(np.concatenate([chunk[key] for chunk in chunks])
                                                                 for key in ("corners", "distances")))
    patches, start = np.empty((len(corners), *chunks[0]["patches"].shape[1:]), dtype=np.uint8), 0
    for file, chunk in zip(files, chunks, strict=True):
        if not np.array_equal(background, chunk["background"]):
            raise ValueError(f"{file} has another background: the images were not rendered on the same computer")
        stop = start + len(chunk["corners"])
        patches[start:stop], start = chunk["patches"], stop
        chunk.close()
    labels = DistanceNetwork.scale(distances).astype(np.float32)[:, None]
    return (torch.from_numpy(background).permute(2, 0, 1)[None].float(), torch.from_numpy(patches),
            torch.from_numpy(corners).long(), torch.from_numpy(labels))


def same_gradients(data, batch_size, device, tolerance=1e-2):
    """Whether the device computes the gradients of the CPU, for each layer. Apple GPUs sometimes don't, without an error,
    and it depends on the size of the batch."""
    background, patches, corners, _ = data
    patches, corners = patches[:batch_size].permute(0, 3, 1, 2).float(), corners[:batch_size]
    network, gradients = DistanceNetwork(), []
    network.head[3].eval()  # dropout draws other numbers on each device
    layers = [layer for layer in network.modules() if isinstance(layer, nn.Conv2d | nn.BatchNorm2d | nn.Linear)]
    for place in ("cpu", device):
        network.to(place).zero_grad()
        forward(network, background.to(place), patches.to(place), corners.to(place)).sum().backward()
        gradients.append([torch.cat([layer.weight.grad.flatten(), layer.bias.grad]).cpu() for layer in layers])
    return all((one - other).norm() <= tolerance * one.norm() for one, other in zip(*gradients, strict=True))


def run_epoch(network, data, batch_size, device, optimizer=None, accumulate=1):
    """Loss and mean absolute error [m], over one pass through the data in random order, or in order to evaluate."""
    background, patches, corners, labels = data
    background = background.to(device)
    network.train(optimizer is not None)
    order = torch.randperm(len(labels)) if optimizer else torch.arange(len(labels))
    batches, totals = order.split(batch_size), np.zeros(2)
    for i, batch in enumerate(batches):
        with torch.set_grad_enabled(optimizer is not None):
            outputs = forward(network, background, patches[batch].to(device).permute(0, 3, 1, 2).float(),
                              corners[batch].to(device))
            target = labels[batch].to(device)
            loss = F.smooth_l1_loss(outputs, target, beta=0.02)
        if optimizer:
            (loss / accumulate).backward()
            if (i + 1) % accumulate == 0 or i + 1 == len(batches):
                nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
        totals += len(batch) * np.array([loss.item(), (outputs.detach() - target).abs().mean().item()])
    low, high = DistanceNetwork.RANGE
    return totals / len(labels) * (1, high - low)


@torch.no_grad()
def settle(network, data, batch_size, device, batches=50):
    """Measure the means and variances of the batch normalisation again, with the final weights.

    The original leaves them as they are after the epoch. They lag behind the weights, and as all images share most of
    their pixels, the outputs are then all wrong by the same amount, up to metres, until the learning rate is nearly zero.
    """
    background, patches, corners, labels = data
    layers = [layer for layer in network.modules() if isinstance(layer, nn.BatchNorm2d)]
    momentum = [layer.momentum for layer in layers]
    network.train()
    for i, batch in enumerate(torch.randperm(len(labels))[: batches * batch_size].split(batch_size)):
        for layer in layers:
            layer.momentum = 1 / (i + 1)  # the mean of the batches
        forward(network, background.to(device), patches[batch].to(device).permute(0, 3, 1, 2).float(),
                corners[batch].to(device))
    for layer, value in zip(layers, momentum, strict=True):
        layer.momentum = value


def main():
    folder = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=folder / "data/images")
    parser.add_argument("--output", type=Path, default=folder / "checkpoints/distance.pt", help="the best network")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--accumulate", type=int, default=2, help="batches per step of the optimiser")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--validation", type=float, default=0.05, help="share of the files")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    files = np.array(sorted(args.data.glob("chunk_*.npz")))
    if len(files) < 2:
        parser.error(f"{args.data} needs at least two files of images: run generate_cbf_data.py first")
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    files = files[np.random.default_rng(args.seed).permutation(len(files))]
    held_out = max(1, round(len(files) * args.validation))
    validation, training = load(files[:held_out]), load(files[held_out:])
    if not same_gradients(training, args.batch_size, device):
        print(f"PyTorch {torch.__version__} computes wrong gradients on {device}: training on the CPU, which is slower")
        device = "cpu"
    print(f"{len(training[-1])} images to train and {len(validation[-1])} to validate, on {device}", flush=True)

    network = DistanceNetwork().to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    best = np.inf
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        _, error = run_epoch(network, training, args.batch_size, device, optimizer, args.accumulate)
        settle(network, training, args.batch_size, device)
        loss, error_validation = run_epoch(network, validation, args.batch_size, device)
        scheduler.step()
        print(f"epoch {epoch}: mean error {error:.4f} m, validation {error_validation:.4f} m", flush=True)
        if loss < best:
            best = loss
            torch.save({name: value.cpu() for name, value in network.state_dict().items()}, args.output)


if __name__ == "__main__":
    main()
