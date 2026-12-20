import io
import re
import zipfile
from pathlib import PurePosixPath

import numpy as np
import pydicom

from poc.geometry import MAX_SPACING

MAX_FILES, MAX_BYTES, MAX_RATIO = 3000, 2_000_000_000, 200
NEEDED = ['PixelSpacing', 'ImageOrientationPatient', 'ImagePositionPatient', 'Rows', 'Columns', 'SeriesInstanceUID']
PHASES = [('non-contrast', r'non.?contrast|without|native|unenhanced'), ('delayed', r'delay'),
          ('arterial', r'arter'), ('portal-venous', r'portal|venous')]


def check_zip(archive):
    files = [item for item in archive.infolist() if not item.is_dir()]
    if not files or len(files) > MAX_FILES:
        raise ValueError(f'The archive must hold 1 to {MAX_FILES} files.')
    for item in files:
        path = PurePosixPath(item.filename.replace('\\', '/'))
        if path.is_absolute() or '..' in path.parts or ':' in item.filename:
            raise ValueError('The archive has an unsafe file path.')
        if item.file_size > MAX_RATIO * max(item.compress_size, 1):
            raise ValueError('The archive expands too much (possible zip bomb).')
    if sum(item.file_size for item in files) > MAX_BYTES:
        raise ValueError('The archive is too large when unpacked.')
    return files


def read_slices(path):
    slices = []
    try:
        with zipfile.ZipFile(path) as archive:
            for item in check_zip(archive):
                slices.append(pydicom.dcmread(io.BytesIO(archive.read(item))))
    except (zipfile.BadZipFile, pydicom.errors.InvalidDicomError, RuntimeError, EOFError) as error:
        raise ValueError('The archive has a file that is not valid DICOM.') from error
    return slices


def find_phase(text):
    for phase, pattern in PHASES:
        if re.search(pattern, text, re.I):
            return phase
    return 'unknown'


def find_age(value):
    found = re.fullmatch(r'(\d{3})([YMWD])', str(value or ''))
    return None if not found else int(found[1]) if found[2] == 'Y' else 0


def read_dicom(path):
    """Read one CT series. Only the fields returned here are kept, so names, IDs and dates are dropped."""
    slices = read_slices(path)
    first = slices[0]
    for item in slices:
        if any(item.get(tag) in (None, '') for tag in NEEDED):
            raise ValueError('A slice has no spacing, orientation or position.')
        if str(item.get('BurnedInAnnotation', 'NO')).upper() == 'YES':
            raise ValueError('The images may contain burned-in patient text.')
        if 'SECONDARY' in [str(part).upper() for part in item.get('ImageType', [])]:
            raise ValueError('Secondary-capture images are not accepted.')
    if len({item.SeriesInstanceUID for item in slices}) > 1:
        raise ValueError('Upload one series at a time.')
    if len({(item.Rows, item.Columns, *map(float, item.PixelSpacing), *np.round(item.ImageOrientationPatient, 3))
            for item in slices}) > 1:
        raise ValueError('The slices have different sizes or directions.')

    info = dict(age=find_age(first.get('PatientAge')), sex=first.get('PatientSex') or None,
                phase=find_phase(f"{first.get('SeriesDescription', '')} {first.get('ContrastBolusAgent', '')}"),
                thickness=float(first.get('SliceThickness') or 0) or None)
    if first.get('Modality') != 'CT':
        return None, None, info, 'The series is not CT.'
    row, column = np.array(first.ImageOrientationPatient, float).reshape(2, 3)
    normal = np.cross(row, column)
    slices.sort(key=lambda item: float(np.dot(normal, np.array(item.ImagePositionPatient, float))))
    places = np.array([item.ImagePositionPatient for item in slices], float)
    if len(slices) < 8:
        return None, None, info, 'The series has fewer than 8 slices.'
    steps = np.diff(places @ normal)
    if steps.min() <= 0 or steps.max() - steps.min() > 0.1 * steps.mean():
        return None, None, info, 'The slice spacing varies by more than 10%.'
    step = (places[-1] - places[0]) / (len(slices) - 1)
    if np.linalg.norm(step - normal * np.dot(step, normal)) > 0.02 * np.linalg.norm(step):
        return None, None, info, 'The scan has a gantry tilt.'
    if max(steps.mean(), info['thickness'] or 0) > MAX_SPACING + 1e-3:
        return None, None, info, 'The slices are thicker than 5 mm.'

    volume = np.empty((first.Columns, first.Rows, len(slices)), np.int16, order='F')
    for i, item in enumerate(slices):
        values = item.pixel_array * float(item.get('RescaleSlope', 1)) + float(item.get('RescaleIntercept', 0))
        volume[:, :, i] = np.clip(np.round(values), -32768, 32767).T
    down, across = map(float, first.PixelSpacing)
    affine = np.eye(4)
    affine[:3, :3] = np.column_stack([row * across, column * down, step])
    affine[:3, 3] = places[0]
    return volume, np.diag([-1, -1, 1, 1]) @ affine, info, None
