"""Networks that learn dynamics from images: an encoder and a decoder of the images, and dynamics of a latent state between them.

    z' = f(z) + g(z) u,  y = h(z),  image = decoder(y)

The images have pixels from 0 to 1. The layers have the names, shapes and order of the original code, so that its weights
load. No experiment of the paper uses these networks.
"""

from dataclasses import dataclass

import torch
from torch import nn

from vision_sls.perception.networks import Network, mlp
from vision_sls.training.polynomials import PolynomialNetwork, monomial_exponents


@dataclass(frozen=True)
class LatentSettings:
    z_dim: int  # latent state
    y_red_dim: int  # output of h, from which the image is decoded
    u_dim: int
    dt: float  # s
    f_degree: int = 1  # of the polynomials
    g_degree: int = 0
    h_degree: int = 1
    lim: float = 1000.0  # of the outputs of the polynomials
    sc: bool = False  # the first two latent states are (sin, cos) of the angle that moves with the third one
    enc_dim: int | None = None  # output of the encoder of two images, z_dim by default
    image_size: int | None = None  # pixels per side, None for that of the network
    convolutions: bool = True  # for the networks of two images; False for linear layers only, for any size
    layer_norm: bool = False  # after the convolutions of the encoder

    def __post_init__(self) -> None:
        if self.sc and (self.z_dim, self.u_dim) != (3, 1):
            raise ValueError("sc needs three latent states and one input")


# Images

def image_mlp(size: int, channels: int, latent: int, reduced: int, encoder: list[int], decoder: list[int],
              activation: str = "ReLU") -> tuple[nn.Module, nn.Module]:
    """Encoder and decoder of square images of size x size pixels, without convolutions.

    :param channels: number of images that the encoder sees at once; the decoder returns the pixels of one
    :param latent: size of the output of the encoder
    :param reduced: size of the input of the decoder
    :param encoder: sizes of its hidden layers, the same for decoder
    """
    pixels = size * size
    return (nn.Sequential(nn.Flatten(), *mlp([channels * pixels, *encoder, latent], activation)),
            mlp([reduced, *decoder, pixels], activation, last="Sigmoid"))


def image_convolutions(size: int, channels: int, latent: int, layer_norm: bool = False) -> nn.Module:
    """Encoder of images of 16, 24 or 48 pixels squared, with convolutions."""
    kernel, count = {16: (6, 1), 24: (6, 2), 48: (5, 2)}[size]
    layers: list[nn.Module] = []
    for i in range(count):
        size = (size - kernel) // 2 + 1
        layers.append(nn.Conv2d(channels if i == 0 else 4, 4, kernel, stride=2))
        if layer_norm:
            layers.append(nn.LayerNorm([4, size, size]))
        layers.append(nn.Mish())
    return nn.Sequential(*layers, nn.Flatten(), *mlp([4 * size * size, 128, latent], "Mish"))


def convolutional_autoencoder(outputs: int, reduced: int) -> tuple[nn.Module, nn.Module]:
    """Encoder and decoder of one image of 64 x 64 pixels."""
    encoder = nn.Sequential(nn.Conv2d(1, 4, 6, stride=2), nn.ReLU(), nn.Conv2d(4, 4, 6, stride=2), nn.ReLU(),
                            nn.Conv2d(4, 8, 6, stride=2), nn.ReLU(), nn.Flatten(), *mlp([128, 512, outputs], "ReLU", last="Tanh"))
    decoder = nn.Sequential(*mlp([reduced, 512, 128], "ReLU", last="ReLU"), nn.Unflatten(1, (8, 4, 4)),
                            nn.ConvTranspose2d(8, 4, 7, stride=2), nn.ReLU(), nn.ConvTranspose2d(4, 4, 6, stride=2), nn.ReLU(),
                            nn.ConvTranspose2d(4, 1, 6, stride=2), nn.Sigmoid())
    return encoder, decoder


def two_image_networks(settings: LatentSettings, latent: int) -> tuple[nn.Module, nn.Module]:
    """Encoder of two images and decoder of one, of 24 x 24 pixels by default."""
    size, reduced = settings.image_size or 24, settings.y_red_dim
    if not settings.convolutions:
        return image_mlp(size, 2, latent, reduced, [1024, 512], [1024, 1024])
    if size not in (16, 24, 48):
        raise ValueError(f"image_size {size} needs convolutions: false; with them, choose from 16, 24, 48")
    encoder = image_convolutions(size, 2, latent, settings.layer_norm)
    if size == 16:
        return encoder, nn.Sequential(*mlp([reduced, 1024, 1024, 256], "ReLU"), nn.Unflatten(1, (1, 16, 16)), nn.Sigmoid())
    if size == 48:
        return encoder, mlp([reduced, 144, 1024, 48 * 48], "Mish", last="Sigmoid")
    return encoder, nn.Sequential(
        *mlp([reduced, 144], last="Mish"), nn.Unflatten(1, (16, 3, 3)),
        nn.ConvTranspose2d(16, 16, 5, stride=3), nn.LayerNorm([16, 11, 11]), nn.Mish(),
        nn.ConvTranspose2d(16, 12, 3, stride=2), nn.LayerNorm([12, 23, 23]), nn.Mish(),
        nn.ConvTranspose2d(12, 1, 2, stride=1), nn.Flatten(), nn.Sigmoid(),
    )


class Reconstruct(Network):
    """Encoder and decoder of one image of 64 x 64 pixels, without dynamics."""

    def __init__(self, z_dim: int):
        super().__init__()
        self.encoder, self.decoder = convolutional_autoencoder(z_dim, z_dim)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """:return: the reconstructed images and their latent states"""
        z = self.encoder(images)
        return self.decoder(z), z


# Dynamics

class LatentDynamics(Network):
    """The base of the networks below, which define the encoder, the decoder, f, g and h."""

    encoder: nn.Module
    decoder: nn.Module
    f: nn.Module  # [n, z_dim]
    g: nn.Module  # [n, z_dim * u_dim]
    h: nn.Module  # [n, y_red_dim]
    normalized = False  # divide the output of h by the size of its coefficients

    def __init__(self, settings: LatentSettings):
        super().__init__()
        self.dt, self.u_dim = settings.dt, settings.u_dim

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)

    def decode(self, y: torch.Tensor) -> torch.Tensor:
        return self.decoder(y)

    def derivative(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """dz/dt [n, z_dim] of the states z [n, z_dim] with the inputs u [n, u_dim]."""
        return self.f(z) + (self.g(z).view(*z.shape, self.u_dim) @ u[:, :, None]).squeeze(-1)

    def output(self, z: torch.Tensor) -> torch.Tensor:
        """What the image is decoded from, [n, y_red_dim]."""
        if not self.normalized:
            return self.h(z)
        assert isinstance(self.h, PolynomialNetwork)
        return self.h(z) / self.h.coeffs.norm()

    def step(self, z: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """:return: the state one Euler step later, and its output"""
        following = z + self.dt * self.derivative(z, u)
        return following, self.output(following)

    def rollout(self, z: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """:param z: initial states, [n, z_dim]
        :param u: inputs, [n, steps, u_dim]; the last one is not used
        :return: the states [n, steps, z_dim] from the initial one on, and their outputs [n, steps, y_red_dim]
        """
        states, outputs = [z], [self.output(z)]
        for t in range(u.shape[1] - 1):
            following, output = self.step(states[-1], u[:, t])
            states.append(following)
            outputs.append(output)
        return torch.stack(states, dim=1), torch.stack(outputs, dim=1)

    def forward(self, images: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One step from the state that the images [n, channels, height, width] show. Needs an encoder that returns one."""
        return self.step(self.encoder(images), u)


def sinusoidal_derivative(model: LatentDynamics, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """The derivative with the input sin(2 pi t), for a solver of differential equations. t: [n], in s."""
    return model.derivative(z, torch.sin(2 * torch.pi * t)[:, None])


class PolynomialDynamics(LatentDynamics):
    """f, g and h are polynomials of the latent state."""

    def define_polynomials(self, s: LatentSettings) -> None:
        self.f = PolynomialNetwork(monomial_exponents(s.z_dim, s.f_degree), s.z_dim, s.lim)
        self.g = PolynomialNetwork(monomial_exponents(s.z_dim, s.g_degree), s.z_dim * s.u_dim, s.lim)
        self.h = PolynomialNetwork(monomial_exponents(s.z_dim, s.h_degree), s.y_red_dim, s.lim)


class ContrastiveModel(PolynomialDynamics):
    """From one image of 64 x 64 pixels, with convolutions; of another image_size, with linear layers."""

    def __init__(self, settings: LatentSettings):
        super().__init__(settings)
        reduced = settings.y_red_dim
        self.encoder, self.decoder = (image_mlp(settings.image_size, 1, reduced, reduced, [512], [512]) if settings.image_size
                                      else convolutional_autoencoder(reduced, reduced))
        self.define_polynomials(settings)


class ContrastiveModelKnown(PolynomialDynamics):
    """From one image of 24 x 24 pixels or another image_size, with linear layers. The coefficients of h have size 1."""

    normalized = True

    def __init__(self, settings: LatentSettings):
        super().__init__(settings)
        reduced = settings.y_red_dim
        if settings.image_size:
            self.encoder, self.decoder = image_mlp(settings.image_size, 1, reduced, reduced, [512, 512], [512, 512], "LeakyReLU")
        else:
            self.encoder = nn.Sequential(nn.Flatten(), *mlp([576, 1024, 512, reduced], "ELU"))
            self.decoder = nn.Sequential(nn.Linear(reduced, 512), nn.Linear(512, 1024), nn.ELU(), nn.ELU(),
                                         nn.Linear(1024, 576), nn.Sigmoid())
        self.define_polynomials(settings)


class ContrastiveModelKnownCT(PolynomialDynamics):
    """From two images, with three latent states. f has the terms z0, z1, z2, z0 z1, z0 z2 and z1 z2, whatever f_degree is."""

    normalized = True
    TERMS = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1))

    def __init__(self, settings: LatentSettings):
        super().__init__(settings)
        if settings.z_dim != 3:
            raise ValueError(f"z_dim must be 3, got {settings.z_dim}")
        self.encoder, self.decoder = two_image_networks(settings, settings.enc_dim or settings.z_dim)
        self.define_polynomials(settings)
        # with sc: z0' = z1 z2 and z1' = -z0 z2, which the input does not change
        rotation = torch.tensor([[0.0, 0, 0, 0, 0, 1], [0, 0, 0, 0, -1, 0]]) if settings.sc else None
        self.f = PolynomialNetwork(self.TERMS, settings.z_dim, settings.lim, fixed=rotation)
        if settings.sc and settings.g_degree == 0:
            self.g = PolynomialNetwork([], settings.z_dim * settings.u_dim, settings.lim, fixed=torch.zeros(2, 1))


class ContrastiveModelNN(LatentDynamics):
    """From two images. f, g and h are neural networks."""

    def __init__(self, settings: LatentSettings):
        super().__init__(settings)
        s = settings
        self.encoder, self.decoder = two_image_networks(s, s.z_dim)
        self.f = mlp([s.z_dim, 128, 128, s.z_dim], "ReLU")
        self.g = mlp([s.z_dim, 128, 128, s.z_dim * s.u_dim], "ReLU")
        self.h = mlp([s.z_dim, 128, 128, s.y_red_dim], "ReLU")


def constant_dynamics(states: int, inputs: int) -> tuple[nn.Parameter, nn.Parameter]:
    """Learned constants to start from, instead of f and g: a random matrix [states, states], and an input matrix [states, inputs]
    that acts on the last states only."""
    B = torch.cat([torch.zeros(states - inputs, inputs), 0.75 * torch.eye(inputs)]) if inputs < states else torch.eye(states)
    return nn.Parameter(torch.rand(states, states)), nn.Parameter(B)
