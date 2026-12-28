"""The layers of the perception networks, and the networks that learn latent dynamics from images."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vision_sls.perception.networks import ARCHITECTURES, Head, HeadSettings, MeasurementHead, mlp  # noqa: E402
from vision_sls.training import latent_models  # noqa: E402
from vision_sls.training.latent_models import LatentSettings  # noqa: E402
from vision_sls.training.losses import (  # noqa: E402
    contrastive_loss,
    reconstruction_loss,
    state_error,
    trajectory_error,
)
from vision_sls.training.polynomials import PolynomialNetwork, evaluate_monomials, monomial_exponents  # noqa: E402


def layers(network):
    return [type(layer).__name__ for layer in network.net], [layer.out_features for layer in network.net
                                                             if isinstance(layer, torch.nn.Linear)]


def test_layers_of_the_networks_can_be_chosen():
    sizes = {"z_dim": 6, "y_red_dim": 2, "x_dim": 3}
    chosen = MeasurementHead(HeadSettings(**sizes, hidden=[8, 4], activation="Mish", output_activation="Tanh"))
    assert layers(chosen) == (["Linear", "Mish", "Linear", "Mish", "Linear", "Tanh"], [8, 4, 2])
    default = MeasurementHead(HeadSettings(**sizes))
    assert layers(default)[1] == [512, 512, 512, 2]
    assert isinstance(default.net[1], torch.nn.GELU) and default.net[1].approximate == "tanh"
    with pytest.raises(ValueError, match="parking-lot"):
        MeasurementHead(HeadSettings(**sizes), "parking")
    with pytest.raises(ValueError, match="Mish"):
        mlp([1, 2, 3], "Mishh")


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_every_architecture(name):
    outputs = Head(5, 2, ARCHITECTURES[name])(torch.randn(3, 5))
    assert outputs.shape == (3, 2)
    if ARCHITECTURES[name].last == "Sigmoid":
        assert 0 < outputs.min() <= outputs.max() < 1


def test_measurement_matrix_has_rows_of_length_one():
    head = MeasurementHead(HeadSettings(z_dim=4, y_red_dim=3, x_dim=5, hidden=[2]))
    matrix = head.measurement_matrix()
    torch.testing.assert_close(matrix.norm(dim=1), torch.ones(3))
    torch.testing.assert_close(matrix * head.C.norm(dim=1, keepdim=True), head.C)


IMAGES = {"ContrastiveModel": (1, 64), "ContrastiveModelKnown": (1, 24), "ContrastiveModelKnownCT": (2, 24),
          "ContrastiveModelNN": (2, 24)}  # how many the encoder sees, and their size by default


@pytest.mark.parametrize("name, options", [
    *((name, {}) for name in IMAGES),
    ("ContrastiveModel", {"image_size": 16}), ("ContrastiveModelKnown", {"image_size": 64}),
    *(("ContrastiveModelKnownCT", {"image_size": size, "convolutions": False}) for size in (16, 24, 32)),
    *(("ContrastiveModelKnownCT", {"image_size": size, "layer_norm": norm}) for size in (16, 24, 48) for norm in (False, True)),
    ("ContrastiveModelNN", {"image_size": 32, "convolutions": False}),
])
def test_image_networks_of_every_size(name, options):
    count, size = IMAGES[name]
    size = options.get("image_size", size)
    network = getattr(latent_models, name)(LatentSettings(z_dim=3, y_red_dim=2, u_dim=1, dt=0.1, f_degree=2, **options))
    code = network.encode(torch.ones(4, count, size, size))
    assert code.shape == (4, 2 if count == 1 else 3)
    image = network.decode(torch.ones(4, 2))
    assert image.reshape(4, -1).shape == (4, size * size) and 0 <= image.min() <= image.max() <= 1


def test_images_are_reconstructed_at_their_size():
    images, z = latent_models.Reconstruct(3)(torch.rand(2, 1, 64, 64))
    assert images.shape == (2, 1, 64, 64) and z.shape == (2, 3)


def test_size_without_convolutions_is_an_error():
    with pytest.raises(ValueError, match="convolutions"):
        latent_models.ContrastiveModelNN(LatentSettings(z_dim=3, y_red_dim=2, u_dim=1, dt=0.1, image_size=32))


@pytest.mark.parametrize("name", ["ContrastiveModel", "ContrastiveModelKnown", "ContrastiveModelKnownCT", "ContrastiveModelNN"])
def test_rollout_is_the_steps_one_after_the_other(name):
    model = getattr(latent_models, name)(LatentSettings(z_dim=3, y_red_dim=2, u_dim=2, dt=0.1, g_degree=1))
    z, u = torch.randn(4, 3), torch.randn(4, 5, 2)
    states, outputs = model.rollout(z, u)
    assert states.shape == (4, 5, 3) and outputs.shape == (4, 5, 2)
    for t in range(4):
        following, output = model.step(states[:, t], u[:, t])
        torch.testing.assert_close(states[:, t + 1], following)
        torch.testing.assert_close(outputs[:, t + 1], output)
    torch.testing.assert_close((states[:, 1] - z) / 0.1, model.derivative(z, u[:, 0]), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("name", ["ContrastiveModelKnownCT", "ContrastiveModelNN"])
def test_a_step_from_the_images(name):
    model = getattr(latent_models, name)(LatentSettings(z_dim=3, y_red_dim=2, u_dim=1, dt=0.1))
    images, u = torch.rand(4, 2, 24, 24), torch.randn(4, 1)
    for found, expected in zip(model(images, u), model.step(model.encode(images), u), strict=True):
        torch.testing.assert_close(found, expected)


def test_first_two_latent_states_turn_with_the_third():
    """(sin, cos) of an angle with the speed z2: (sin' = z2 cos, cos' = -z2 sin), whatever is learned and whatever the input."""
    model = latent_models.ContrastiveModelKnownCT(LatentSettings(z_dim=3, y_red_dim=2, u_dim=1, dt=0.1, sc=True))
    z = torch.tensor([[0.6, 0.8, 0.5]])
    torch.testing.assert_close(model.derivative(z, torch.tensor([[3.0]]))[0, :2], torch.tensor([0.4, -0.3]))
    t = torch.tensor([0.25])  # sin(2 pi t) = 1
    torch.testing.assert_close(latent_models.sinusoidal_derivative(model, t, z), model.derivative(z, torch.ones(1, 1)))


def test_constant_dynamics_act_on_the_last_states():
    A, B = latent_models.constant_dynamics(4, 2)
    assert A.shape == (4, 4) and B.shape == (4, 2)
    np.testing.assert_array_equal(B.detach().numpy(), [[0, 0], [0, 0], [0.75, 0], [0, 0.75]])
    np.testing.assert_array_equal(latent_models.constant_dynamics(2, 2)[1].detach().numpy(), np.eye(2))


@pytest.mark.parametrize("degree, terms", [(0, []), (1, ["a", "b"]), (3, ["a", "b", "a*a", "a*b", "b*b", "a*a*a", "a*a*b", "a*b*b", "b*b*b"])])
def test_monomials_of_the_polynomial_networks(degree, terms):
    """Their order is that of the learned coefficients."""
    exponents = monomial_exponents(2, degree)
    assert ["*".join("a" * i + "b" * j) for i, j in exponents] == terms
    x = torch.randn(5, 2)
    network = PolynomialNetwork(exponents, 3)
    expected = [x[:, 0] ** i * x[:, 1] ** j for i, j in exponents] or [torch.ones(5)]
    torch.testing.assert_close(network(x), (network.coeffs @ torch.stack(expected)).T)
    if exponents:
        torch.testing.assert_close(evaluate_monomials(x, exponents), torch.stack(expected))


def test_polynomials_are_limited_and_can_have_known_coefficients():
    network = PolynomialNetwork(monomial_exponents(2, 1), 3, limit=4.0, fixed=torch.tensor([[1.0, 2.0]]))
    assert list(network.state_dict()) == ["coeffs"], "the known ones are not saved"
    with torch.no_grad():
        network.coeffs[:] = 100.0  # counts as 10
    values = network(torch.tensor([[[0.1, 0.2]], [[3.0, 3.0]]]))
    torch.testing.assert_close(values, torch.tensor([[[0.5, 3.0, 3.0]], [[4.0, 4.0, 4.0]]]))


def test_weights_of_the_reconstruction_loss():
    image, prediction = torch.tensor([[0.0, 1.0]]), torch.tensor([[0.5, 0.5]])
    assert reconstruction_loss(prediction, image).item() == pytest.approx(np.log(2))
    assert reconstruction_loss(prediction, image, background=0.1).item() == pytest.approx(np.log(2) * 1.1 / 2)


def test_contrastive_loss_prefers_the_state_that_follows():
    z, z_next = torch.eye(4), 3 * torch.eye(4)
    right = contrastive_loss(z, z_next, z_next)
    assert right < contrastive_loss(z, z_next, z_next.roll(1, dims=0))
    # by hand for two states: distances 1 to the other state and 4 to the next one
    two, following, predicted = torch.tensor([[0.0], [1.0]]), torch.tensor([[2.0], [2.0]]), torch.tensor([[0.0], [0.0]])
    expected = (np.log(1 + np.exp(-1 + 4)) + np.log(1 + np.exp(0 + 4))) / 2
    assert contrastive_loss(two, following, predicted).item() == pytest.approx(expected)


def test_uniformity_prefers_states_that_are_apart():
    z = torch.eye(4)

    def extra(predicted):
        return (contrastive_loss(z, predicted, predicted, uniformity=True) - contrastive_loss(z, predicted, predicted)).item()
    assert extra(3 * z) < extra(0.1 * z) < 0


def test_errors_of_states_and_trajectories():
    states = torch.zeros(2, 4, 2)
    predicted = states + torch.tensor([3.0, 4.0])
    assert state_error(predicted[0], states[0]).item() == pytest.approx(5)
    assert trajectory_error(predicted, states).item() == pytest.approx(10)  # four errors of 5
