from datetime import timedelta

import nibabel as nib
import numpy as np
from fastapi import HTTPException
from scipy.ndimage import label as components
from sqlalchemy import func, insert, select, update

from database.tables import (case_reviews, cases, eligibility_checks, findings, image_series, mask_versions,
                             measurements, now, reports, review_decisions)
from poc.auth import approval_type
from poc.dicom import read_dicom
from poc.geometry import check_ct, check_hu, check_mask, spacing, slice_axis, to_view
from poc.measure import measure
from poc.store import DATA, lock, log, open_array, open_mask, save_array, save_mask

SOURCES = ['Ground truth', 'Synthetic']
KEEP_DAYS = 30
CAUTION = 'Outside validated conditions – interpret with caution'


def read_nifti(path, what):
    try:
        image = nib.load(path)
        return image, np.asanyarray(image.dataobj)
    except Exception as error:
        raise ValueError(f'The {what} file is not a readable NIfTI file.') from error


def read_ct(path, kind):
    """Return volume, affine, info, reason. A reason means 'Not suitable'. A bad file raises ValueError."""
    if kind == 'zip':
        return read_dicom(path)
    image, volume = read_nifti(path, 'CT')
    problem = check_ct(image)
    if problem and problem[0] == 1:
        raise ValueError(problem[1])
    reason = problem[1] if problem else check_hu(volume)
    info = dict(age=None, sex=None, phase='unknown', thickness=None)
    if reason:
        return None, None, info, reason
    return np.round(volume).astype(np.int16), image.affine, info, None


def read_mask(path, what, shape, affine):
    image, values = read_nifti(path, what)
    problem = check_mask(image, shape, affine)
    if problem:
        raise ValueError(problem)
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 28 or (values != np.round(values)).any():
        raise ValueError(f'The {what} file has unexpected label values.')
    return values.astype(np.uint8)


def create_case(db, user_id, ct_path, kind, lesion_path=None, anatomy_path=None, source=None, data_label='Uploaded CT',
                **known):
    """Validate everything first, then store the case, its masks and first measurements."""
    if (lesion_path or anatomy_path) and source not in SOURCES:
        raise ValueError('Say where the masks come from: ' + ' or '.join(SOURCES) + '.')
    volume, affine, info, reason = read_ct(ct_path, kind)
    info.update({k: v for k, v in known.items() if k in info and v is not None})
    values = dict(uploaded_by=user_id, data_label=data_label, age=info['age'], sex=info['sex'],
                  source_case_id=known.get('source_case_id'), data_pool=known.get('data_pool', 'external'),
                  delete_after=now() + timedelta(days=KEEP_DAYS))
    if reason:
        case_id = db.execute(insert(cases).values(status='Not suitable', flag='Not suitable', status_reason=reason,
                                                  **values)).inserted_primary_key[0]
        db.execute(insert(eligibility_checks), [dict(case_id=case_id, level=1, passed=True, reason=None),
                                                dict(case_id=case_id, level=2, passed=False, reason=reason)])
        log(db, user_id, 'upload', 'case', case_id, 'Not suitable')
        return case_id

    lesion = read_mask(lesion_path, 'lesion mask', volume.shape, affine) if lesion_path else None
    anatomy = read_mask(anatomy_path, 'anatomy mask', volume.shape, affine) if anatomy_path else None
    case_id = db.execute(insert(cases).values(status='Ready', **values)).inserted_primary_key[0]
    db.execute(insert(eligibility_checks), [dict(case_id=case_id, level=i, passed=True, reason=None) for i in (1, 2)])
    file_path, sha256 = save_array(volume)
    db.execute(insert(image_series).values(
        case_id=case_id, file_path=file_path, sha256=sha256, shape=list(volume.shape), affine=affine.tolist(),
        anatomy_path=save_array(anatomy)[0] if anatomy is not None else None, phase=info['phase'],
        slice_thickness_mm=info['thickness'] or float(spacing(affine)[slice_axis(affine)])))
    if lesion is not None:
        parts, count = components(lesion > 0, structure=np.ones((3, 3, 3)))
        for i in range(1, count + 1):
            add_finding(db, None, case_id, parts == i, source, affine, anatomy)
    log(db, user_id, 'upload', 'case', case_id, f'masks: {source}' if source else 'no masks')
    return case_id


def add_version(db, user_id, finding_id, mask, source, version, parent_id, affine, anatomy):
    file_path, sha256 = save_mask(mask)
    mask_id = db.execute(insert(mask_versions).values(
        finding_id=finding_id, parent_id=parent_id, created_by=user_id, source=source, version=version,
        file_path=file_path, sha256=sha256)).inserted_primary_key[0]
    db.execute(insert(measurements).values(mask_version_id=mask_id, **measure(mask, affine, anatomy)))
    return mask_id


def add_finding(db, user_id, case_id, mask, source, affine, anatomy):
    finding_id = db.execute(insert(findings).values(case_id=case_id, origin=source)).inserted_primary_key[0]
    add_version(db, user_id, finding_id, mask, source, 1, None, affine, anatomy)
    return finding_id


def get_case(db, case_id):
    row = db.execute(select(cases).where(cases.c.id == case_id)).first()
    if not row:
        raise HTTPException(404, 'Case not found.')
    return row


def get_series(db, case_id):
    row = db.execute(select(image_series).where(image_series.c.case_id == case_id)).first()
    if not row:
        raise HTTPException(409, 'This case has no images.')
    return row


def anatomy_of(series):
    return open_array(series.anatomy_path) if series.anatomy_path else None


def versions_of(db, finding_id):
    return db.execute(select(mask_versions, measurements.c.diameter_mm, measurements.c.diameter_slice,
                             measurements.c.volume_cm3, measurements.c.region).join(measurements)
                      .where(mask_versions.c.finding_id == finding_id).order_by(mask_versions.c.version)).all()


def list_findings(db, case_id):
    rows = db.execute(select(findings, review_decisions.c.approval_type).outerjoin(review_decisions)
                      .where(findings.c.case_id == case_id).order_by(findings.c.id)).all()
    return [(row, versions_of(db, row.id)) for row in rows]


def open_finding(db, finding_id):
    row = db.execute(select(findings).where(findings.c.id == finding_id)).first()
    if not row:
        raise HTTPException(404, 'Finding not found.')
    if row.status != 'unreviewed':
        raise HTTPException(409, 'This finding is locked because it was already reviewed.')
    return row


def apply_slices(mask, affine, slices):
    """Write edited axial view slices into a copy. to_view returns a view, so the native grid is kept."""
    edited = mask.copy()
    view = to_view(edited, affine)
    for index, bits in slices.items():
        if not 0 <= index < view.shape[2] or len(bits) != (view[:, :, index].size + 7) // 8:
            raise HTTPException(422, 'The edited slice does not fit this scan.')
        view[:, :, index] = np.unpackbits(np.frombuffer(bits, np.uint8), count=view[:, :, index].size).reshape(
            view.shape[1], view.shape[0]).T
    return edited


def save_edit(db, user, finding_id, base_version, slices):
    lock(db)
    finding = open_finding(db, finding_id)
    series = get_series(db, finding.case_id)
    last = versions_of(db, finding_id)[-1]
    if last.version != base_version:
        raise HTTPException(409, f'Version {last.version} was saved after you opened this mask. Reload first.')
    affine, shape = np.array(series.affine), tuple(series.shape)
    mask = apply_slices(open_mask(last.file_path, shape), affine, slices)
    if not mask.any():
        raise HTTPException(422, 'The mask is empty. Reject the finding instead.')
    add_version(db, user.id, finding_id, mask, 'Manual edit', last.version + 1, last.id, affine, anatomy_of(series))
    db.execute(update(cases).where(cases.c.id == finding.case_id).values(status='In review'))
    log(db, user.id, 'edit_mask', 'finding', finding_id, f'version {last.version + 1}')


def draw_finding(db, user, case_id, slices):
    lock(db)
    get_case(db, case_id)
    series = get_series(db, case_id)
    affine = np.array(series.affine)
    mask = apply_slices(np.zeros(series.shape, np.uint8, order='F'), affine, slices)
    if not mask.any():
        raise HTTPException(422, 'Draw the lesion first.')
    finding_id = add_finding(db, user.id, case_id, mask, 'Manual drawing', affine, anatomy_of(series))
    db.execute(update(cases).where(cases.c.id == case_id).values(status='In review'))
    log(db, user.id, 'draw_finding', 'finding', finding_id)
    return finding_id


def decide(db, user, finding_id, decision, version):
    lock(db)
    finding = open_finding(db, finding_id)
    last = versions_of(db, finding_id)[-1]
    if last.version != version:
        raise HTTPException(409, f'Version {last.version} was saved after you opened this mask. Reload first.')
    db.execute(insert(review_decisions).values(finding_id=finding_id, mask_version_id=last.id, user_id=user.id,
                                               decision=decision, approval_type=approval_type(user)))
    db.execute(update(findings).where(findings.c.id == finding_id).values(status=decision))
    log(db, user.id, decision, 'finding', finding_id, f'version {version}')
    refresh_status(db, finding.case_id)


def confirm_no_lesion(db, user, case_id):
    lock(db)
    if get_case(db, case_id).status == 'Not suitable':
        raise HTTPException(409, 'This scan is not suitable for review here.')
    if db.scalar(select(func.count()).select_from(findings).where(findings.c.case_id == case_id)):
        raise HTTPException(409, 'This case has findings. Approve or reject each one.')
    if db.execute(select(case_reviews).where(case_reviews.c.case_id == case_id)).first():
        raise HTTPException(409, 'This review is already recorded.')
    db.execute(insert(case_reviews).values(case_id=case_id, user_id=user.id, outcome='no_lesion_found_on_review',
                                           approval_type=approval_type(user)))
    log(db, user.id, 'confirm_no_lesion', 'case', case_id)
    refresh_status(db, case_id)


def report_blockers(db, case_id):
    """Reasons that stop a report. An empty list means every finding, or the empty case, was reviewed."""
    case = get_case(db, case_id)
    if case.status == 'Not suitable':
        return ['The scan is not suitable.']
    rows = list_findings(db, case_id)
    open_rows = [f'Finding {row.id} is not reviewed.' for row, _ in rows if row.status == 'unreviewed']
    if not rows and not db.execute(select(case_reviews).where(case_reviews.c.case_id == case_id)).first():
        return ['No lesion is marked. A radiologist must confirm the review first.']
    return open_rows


def refresh_status(db, case_id):
    status = 'In review' if report_blockers(db, case_id) else 'Reviewed'
    db.execute(update(cases).where(cases.c.id == case_id).values(status=status))


def confirm_phase(db, user, case_id, phase):
    series = get_series(db, case_id)
    db.execute(update(image_series).where(image_series.c.id == series.id).values(phase=phase,
                                                                                  phase_confirmed_by=user.id))
    log(db, user.id, 'confirm_phase', 'case', case_id, phase)


def warnings(case, phase):
    found = []
    if case.age is None:
        found.append('age is missing')
    elif case.age < 18:
        found.append('age is under 18')
    if phase in ('delayed', 'unknown'):
        found.append(f'contrast phase is {phase}')
    return f'{CAUTION}: {", ".join(found)}.' if found else None


def delete_expired(db, when):
    """Delete image, mask and report files past the limit. Records and audit rows stay."""
    expired = [row.id for row in db.execute(select(cases).where(cases.c.delete_after < when))]
    for case_id in expired:
        series = db.execute(select(image_series).where(image_series.c.case_id == case_id)).first()
        names = [series.file_path, series.anatomy_path] if series else []
        names += [v.file_path for _, versions in list_findings(db, case_id) for v in versions]
        names += [r.file_path for r in db.execute(select(reports).where(reports.c.case_id == case_id))]
        for name in filter(None, names):
            (DATA / 'files' / name).unlink(missing_ok=True)
        db.execute(update(cases).where(cases.c.id == case_id).values(status='Expired', delete_after=None))
        log(db, None, 'delete_expired', 'case', case_id)
    return expired
