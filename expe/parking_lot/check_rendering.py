"""Does this computer render the parking lot as in the original images, which the perception network needs?

Renders 64 calibration states, half of them with the car under the roof, and compares the measurement errors of the
trained network with those on the stored features of the original images.
"""

import numpy as np
import torch
from replay_errors import DATA, calibration, errors

from vision_sls.experiments.scenarios import PARKING_OFFSET, parking_camera, parking_lot
from vision_sls.perception.bounds import UnicycleNoiseBound
from vision_sls.perception.dino import DinoPerception


def report(name: str, error: np.ndarray, bound: np.ndarray) -> None:
    largest = np.abs(error).max(axis=1)
    print(f"{name}: median error {np.median(largest):.3f}, {100 * np.mean(largest <= bound):.0f}% within the bound")


def main() -> None:
    C = np.asarray(parking_lot().model.C)
    states, features = calibration()
    x, y = states[:, 0], states[:, 1]
    roof = (np.abs(x + 1.25) < 0.8) & (np.abs(y) < 0.55)  # of 2 m x 1.5 m: the whole car is under it
    places = {"car under the roof": roof, "car in the open": np.abs(y) > 1.15}
    camera = parking_camera(DATA.parent)
    dino = DinoPerception.parking_lot(DATA.parent, C, PARKING_OFFSET)
    generator = np.random.default_rng(0)
    for place, mask in places.items():
        chosen = generator.choice(np.flatnonzero(mask), 32, replace=False)
        bound = UnicycleNoiseBound()(states[chosen].T)
        report(f"{place}, original images", errors(features[chosen], states[chosen], C), bound)
        images = np.array([camera(state) for state in states[chosen]])
        rendered = torch.cat([dino.features(torch.from_numpy(batch).to(dino.device)) for batch in np.split(images, 4)])
        report(f"{place}, rendered here", errors(rendered, states[chosen], C), bound)
    camera.close()


if __name__ == "__main__":
    main()
