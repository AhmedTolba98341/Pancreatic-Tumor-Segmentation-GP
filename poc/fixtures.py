from pathlib import Path

import nibabel as nib
import numpy as np


def ball(shape, spacing, centre, radii):
    grid = np.ogrid[tuple(slice(0, n) for n in shape)]
    return sum(((g * s - c) / r) ** 2 for g, s, c, r in zip(grid, spacing, centre, radii)) <= 1


def make_case(folder, name, seed, lesions=1, shape=(256, 256, 60), spacing=(1.4, 1.4, 3.0), affine=None):
    """Simple shapes with known positions. This is not a CT of a person."""
    rng = np.random.default_rng(seed)
    size = np.array(shape) * spacing
    middle = size / 2
    ct = np.full(shape, -1000, np.float32)
    anatomy, lesion = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)

    def put(centre, radii, hu, label=0):
        where = ball(shape, spacing, middle + centre, radii)
        ct[where] = hu
        if label:
            anatomy[where] = label

    put((0, 0, 0), (150, 110, 500), 40)
    put((-55, 5, 10), (60, 70, 60), 110, 14)
    put((0, 45, 0), (12, 12, 500), 170, 3)
    put((0, 75, 0), (20, 20, 500), 320)
    put((-32, 0, -8), (22, 16, 18), 95, 19)
    put((0, -4, 0), (24, 12, 12), 95, 18)
    put((36, 0, 6), (26, 12, 12), 95, 20)
    places = [((-32, 0, -8), 19), ((36, 0, 6), 20)]
    for centre, _ in places[:lesions]:
        where = ball(shape, spacing, middle + centre, (9 + rng.uniform(0, 3), 8, 9))
        ct[where] = 55
        lesion[where] = 1
    ct += rng.normal(0, 8, shape)
    affine = np.diag([-spacing[0], -spacing[1], spacing[2], 1.0]) if affine is None else affine
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f'{name}_{part}.nii.gz' for part in ('ct', 'lesion', 'anatomy')]
    for path, data in zip(paths, (ct.round().astype(np.int16), lesion, anatomy)):
        nib.save(nib.Nifti1Image(data, affine), path)
    return paths
