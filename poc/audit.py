import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import label as components

from poc.geometry import axis_codes, check_ct, check_hu, check_mask, is_oblique, slice_axis, spacing
from poc.measure import REGIONS

LABELS = {r['original_id']: r['original_label'] for r in
          json.loads((Path(__file__).parent / 'labels.json').read_text())['labels']}
LESION_NAMES = ['pancreatic_lesion', 'pancreatic_tumor']
FIELDS = ['case_id', 'verdict', 'reasons', 'shape', 'axes', 'oblique', 'spacing_mm', 'slice_spacing_mm', 'phase_metadata',
          'aorta_hu', 'liver_hu', 'tumour_metadata', 'pancreas_cm3', 'lesion_cm3', 'lesions', 'lesion_in_regions',
          'ct_hash']


def read_metadata(path):
    import openpyxl
    rows = openpyxl.load_workbook(path, read_only=True).active.iter_rows(values_only=True)
    names = next(rows)
    return {row[0]: dict(zip(names, row)) for row in rows}


def find_mask(folder, names):
    return next((folder / f'{n}.nii.gz' for n in names if (folder / f'{n}.nii.gz').exists()), None)


def read_masks(folder, shape, affine, problems):
    masks = {}
    for number, name in LABELS.items():
        path = find_mask(folder, LESION_NAMES if number == 28 else [name])
        if not path:
            problems.append(f'missing mask: {name}')
            continue
        try:
            image = nib.load(path)
            wrong = check_mask(image, shape, affine)
            masks[number] = None if wrong else np.asanyarray(image.dataobj) > 0
        except Exception:
            wrong = 'the file cannot be read'
        if wrong:
            problems.append(wrong)
    return {k: v for k, v in masks.items() if v is not None}


def mean_hu(ct, mask):
    return round(float(ct[mask].mean()), 1) if mask is not None and mask.any() else None


def is_mirrored(masks, affine):
    """The liver should be further to the patient's right than the spleen."""
    if not all(n in masks and masks[n].any() for n in (14, 24)):
        return False
    liver, spleen = [(affine @ [*np.argwhere(masks[n]).mean(0), 1])[0] for n in (14, 24)]
    return bool(liver < spleen)


def audit_case(case_id, ct_path, mask_folder, info):
    """Exclude only broken or wrong-body-part cases. Flag anything that is unusual but usable."""
    row, stop, flags = dict(case_id=case_id), [], []
    try:
        image = nib.load(ct_path)
        ct = np.asanyarray(image.dataobj)
    except Exception:
        return dict(row, verdict='excluded', reasons='the CT cannot be read'), None
    affine, step = image.affine, spacing(image.affine)
    problem = check_ct(image)
    if problem or check_hu(ct):
        stop.append(problem[1] if problem else check_hu(ct))
    row.update(shape='x'.join(map(str, ct.shape)), axes=axis_codes(affine), oblique=is_oblique(affine),
               spacing_mm='x'.join(f'{s:.3f}' for s in step), phase_metadata=info.get('ct phase'),
               slice_spacing_mm=round(float(step[slice_axis(affine)]), 3), tumour_metadata=info.get('tumor?'),
               ct_hash=hashlib.sha256(ct.tobytes()).hexdigest()[:16])
    masks = read_masks(mask_folder, ct.shape, affine, stop)
    voxel = float(np.prod(step)) / 1000
    lesion = masks.get(28, np.zeros(ct.shape, bool))
    regions = np.zeros(ct.shape, bool)
    for number in REGIONS:
        if number in masks:
            regions |= masks[number]
    row.update(pancreas_cm3=round(masks[17].sum() * voxel, 2) if 17 in masks else None,
               lesion_cm3=round(lesion.sum() * voxel, 3), lesions=components(lesion, np.ones((3, 3, 3)))[1],
               aorta_hu=mean_hu(ct, masks.get(3)), liver_hu=mean_hu(ct, masks.get(14)))
    if 17 in masks and not masks[17].any():
        stop.append('the pancreas mask is empty (possibly not an abdominal scan)')
    if row['liver_hu'] is not None and not -20 < row['liver_hu'] < 250:
        stop.append('the liver mask does not lie on liver tissue, so CT and masks may not match')
    if is_mirrored(masks, affine):
        stop.append('the liver is on the left side: the scan looks mirrored (or rarely, situs inversus)')
    if info.get('tumor?') == 1 and not lesion.any():
        flags.append('metadata says tumour but the lesion mask is empty; not proof of a healthy patient')
    if info.get('tumor?') == 0 and lesion.any():
        flags.append('metadata says no tumour but a lesion is drawn')
    if lesion.any():
        row['lesion_in_regions'] = round(float((lesion & regions).sum() / lesion.sum()), 3)
        if not (lesion & regions).any():
            flags.append('the lesion does not touch head, body or tail')
    if info.get('ct phase') == 'Non-contrast' and (row['aorta_hu'] or 0) > 100:
        flags.append('metadata says non-contrast but the aorta is bright; phase not verified')
    row['verdict'] = 'excluded' if stop else 'flagged' if flags else 'valid'
    row['reasons'] = '; '.join(dict.fromkeys(stop + flags))
    anatomy = np.zeros(ct.shape, np.uint8, order='F')
    for number in [n for n in LABELS if n not in (17, 28, *REGIONS)] + list(REGIONS):
        if number in masks:
            anatomy[masks[number]] = number
    return row, dict(anatomy=anatomy, lesion=lesion.astype(np.uint8), affine=affine)


def write_rows(path, rows):
    with open(path, 'w', newline='') as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def audit_folder(data, out, label_folder='LabelTr'):
    """Audit PanTS training cases. The locked test folders (ImageTe, LabelTe) are never read."""
    data, out = Path(data), Path(out)
    metadata = read_metadata(data / 'metadata.xlsx') if (data / 'metadata.xlsx').exists() else {}
    (data / 'prepared').mkdir(exist_ok=True)
    rows, hashes = [], {}
    for folder in sorted((data / 'ImageTr').iterdir()):
        row, made = audit_case(folder.name, folder / 'ct.nii.gz', data / label_folder / folder.name / 'segmentations',
                               metadata.get(folder.name, {}))
        if row['verdict'] != 'excluded' and (twin := hashes.setdefault(row['ct_hash'], folder.name)) != folder.name:
            row.update(verdict='excluded', reasons=f"{row['reasons']}; same voxels as {twin}".strip('; '))
        if made and row['verdict'] != 'excluded':
            for name in ('anatomy', 'lesion'):
                nib.save(nib.Nifti1Image(made[name], made['affine']), data / 'prepared' / f'{folder.name}_{name}.nii.gz')
        print(row['case_id'], row['verdict'], row['reasons'], flush=True)
        rows.append(row)
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / 'dataset_audit.csv', rows)
    return rows, metadata
