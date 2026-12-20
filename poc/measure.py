import numpy as np
from scipy.ndimage import binary_erosion, find_objects
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist

from poc.geometry import slice_axis, spacing

REGIONS = {18: 'body', 19: 'head', 20: 'tail'}


def box(mask):
    found = find_objects(mask.astype(np.uint8))
    return found[0] if found else None


def longest(points):
    if len(points) < 2:
        return 0.0
    if len(points) > 50:
        try:
            points = points[ConvexHull(points - points.mean(0)).vertices]
        except QhullError:
            pass
    return float(pdist(points).max())


def diameter(mask, affine):
    """Longest distance between boundary voxel centres in one native axial slice, in mm."""
    where = box(mask)
    if where is None:
        return 0.0, None
    axis, scale = slice_axis(affine), spacing(affine)
    plane = [i for i in range(3) if i != axis]
    part = np.moveaxis(mask[where] > 0, axis, 0)
    best, best_slice = -1.0, None
    for i, lesion in enumerate(part):
        if not lesion.any():
            continue
        edge = lesion & ~binary_erosion(lesion)
        size = longest(np.argwhere(edge) * scale[plane])
        if size > best:
            best, best_slice = size, i + where[axis].start
    return best, best_slice


def volume_cm3(mask, affine):
    return float(np.count_nonzero(mask) * np.prod(spacing(affine)) / 1000)


def region(mask, anatomy):
    if anatomy is None:
        return None
    where = box(mask)
    if where is None:
        return None
    values = np.asarray(anatomy[where])[mask[where] > 0]
    counts = {name: int((values == label).sum()) for label, name in REGIONS.items()}
    name = max(counts, key=counts.get)
    return name if counts[name] else None


def measure(mask, affine, anatomy=None):
    size, where = diameter(mask, affine)
    return dict(diameter_mm=round(size, 2), diameter_slice=where,
                volume_cm3=round(volume_cm3(mask, affine), 4), region=region(mask, anatomy))
