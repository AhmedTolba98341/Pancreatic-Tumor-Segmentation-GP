import numpy as np
import nibabel as nib
from nibabel.orientations import axcodes2ornt, inv_ornt_aff, io_orientation, ornt_transform

VIEW = ('L', 'P', 'I')
MAX_SPACING = 5.0


def spacing(affine):
    return np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)


def axis_codes(affine):
    return ''.join(nib.aff2axcodes(np.asarray(affine)))


def slice_axis(affine):
    """Voxel axis that runs closest to head-feet. Its slices are the native axial slices."""
    return int(np.where(io_orientation(np.asarray(affine))[:, 0] == 2)[0][0])


def is_oblique(affine):
    directions = np.abs(np.asarray(affine)[:3, :3] / spacing(affine))
    return bool(directions.max(axis=0).min() < 0.9999)


def view_transform(affine):
    return ornt_transform(io_orientation(np.asarray(affine)), axcodes2ornt(VIEW))


def to_view(volume, affine):
    """Reorder and flip axes for display. No resampling and no copy, so edits reach the volume."""
    turn = view_transform(affine)
    out = volume.transpose(np.argsort(turn[:, 0]).astype(int))
    for axis in range(3):
        source = int(np.where(turn[:, 0] == axis)[0][0])
        if turn[source, 1] < 0:
            out = np.flip(out, axis)
    return out


def view_affine(affine, shape):
    return np.asarray(affine) @ inv_ornt_aff(view_transform(affine), shape)


def check_ct(image):
    """Return (level, reason) for the first failed check, or None."""
    affine = image.affine
    if len(image.shape) != 3 or min(image.shape) < 8:
        return 1, 'The file is not a 3D volume.'
    if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-6:
        return 1, 'The spacing or orientation is missing or invalid.'
    if io_orientation(affine)[:, 0].tolist().count(2) != 1:
        return 1, 'The axial direction cannot be found.'
    directions = affine[:3, :3] / spacing(affine)
    if np.abs(directions.T @ directions - np.eye(3)).max() > 1e-2:
        return 2, 'The slices are tilted or sheared (gantry tilt).'
    if spacing(affine)[slice_axis(affine)] > MAX_SPACING + 1e-3:
        return 2, 'The slice spacing is above 5 mm.'
    return None


def check_hu(volume):
    if not np.isfinite(volume).all():
        return 'The volume has invalid values.'
    if volume.min() > -200 or volume.max() < 100 or volume.min() < -32768 or volume.max() > 32767:
        return 'The values do not look like CT Hounsfield units.'
    return None


def check_mask(mask_image, shape, affine):
    if mask_image.shape != tuple(shape):
        return f'The mask shape {mask_image.shape} differs from the CT shape {tuple(shape)}.'
    corners = np.array(np.meshgrid(*[[0, n - 1] for n in shape])).reshape(3, -1)
    corners = np.vstack([corners, np.ones(8)])
    shift = np.linalg.norm(((mask_image.affine - affine) @ corners)[:3], axis=0).max()
    if not shift < 0.1:
        return f'The mask is up to {shift:.1f} mm away from the CT.'
    return None
