import io
import uuid

import numpy as np
from fastapi import HTTPException
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as Picture
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table
from scipy.ndimage import binary_erosion
from sqlalchemy import insert, select

from database.tables import case_reviews, now, report_items, reports, review_decisions
from poc.cases import get_case, get_series, list_findings, report_blockers, warnings
from poc.geometry import axis_codes, is_oblique, slice_axis, spacing, to_view, view_affine
from poc.store import DATA, file_hash, lock, log, open_array, open_mask

BANNER = 'Research prototype – not for clinical use'


def key_image(series, version):
    affine, shape = np.array(series.affine), tuple(series.shape)
    axis = slice_axis(affine)
    place = [slice(None)] * 3
    place[axis] = slice(version.diameter_slice, version.diameter_slice + 1)
    marker = np.zeros([1 if i == axis else n for i, n in enumerate(shape)], np.uint8)
    marker[:] = open_mask(version.file_path, shape)[tuple(place)]
    ct = to_view(np.asarray(open_array(series.file_path)[tuple(place)], float), affine)[:, :, 0].T
    lesion = to_view(marker, affine)[:, :, 0].T > 0
    grey = (np.clip((ct + 110) / 350, 0, 1) * 255).astype(np.uint8)
    picture = np.stack([grey] * 3, -1)
    picture[lesion & ~binary_erosion(lesion)] = (230, 159, 0)
    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, 'PNG')
    buffer.seek(0)
    step = spacing(view_affine(affine, shape))
    size = [ct.shape[1] * step[0], ct.shape[0] * step[1]]
    width = min(95, 80 * size[0] / size[1])
    return Picture(buffer, width * mm, width * size[1] / size[0] * mm)


def grid(rows, widths):
    body = getSampleStyleSheet()['BodyText']
    table = Table([[Paragraph(str(c), body) for c in row] for row in rows], colWidths=[w * mm for w in widths])
    table.setStyle([('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#9aa5b1')),
                    ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#eef3f8')), ('VALIGN', (0, 0), (-1, -1), 'TOP')])
    return table


def add_banner(page, _):
    page.setFont('Helvetica-Bold', 9)
    page.setFillColor(colors.HexColor('#8a4b08'))
    page.drawCentredString(A4[0] / 2, A4[1] - 10 * mm, BANNER)
    page.drawCentredString(A4[0] / 2, 8 * mm, BANNER)


def create_report(db, user, case_id):
    lock(db)
    blockers = report_blockers(db, case_id)
    if blockers:
        raise HTTPException(409, blockers)
    case, series = get_case(db, case_id), get_series(db, case_id)
    rows = list_findings(db, case_id)
    approved = [(row, versions) for row, versions in rows if row.status == 'approved']
    review = db.execute(select(case_reviews).where(case_reviews.c.case_id == case_id)).first() if not rows else None
    style = getSampleStyleSheet()
    affine = np.array(series.affine)
    plane = 'native slice plane of an oblique scan' if is_oblique(affine) else 'native axial slices'
    story = [Paragraph(f'PancreasAI report: case {case_id}', style['Title']),
             Paragraph(BANNER, style['Heading4']),
             grid([['Data', case.data_label], ['Created', f'{now():%Y-%m-%d %H:%M} UTC'],
                   ['Scan', f'{" x ".join(map(str, series.shape))} voxels, '
                            f'{" x ".join(f"{s:.2f}" for s in spacing(affine))} mm, axes {axis_codes(affine)}'],
                   ['Contrast phase', series.phase + (' (confirmed by a reviewer)' if series.phase_confirmed_by else
                                                      ' (from metadata, not verified)')],
                   ['Warning', warnings(case, series.phase) or 'None'],
                   ['Model 3 status', case.model3_status],
                   ['Model versions', 'None. No PancreasAI model was run on this case.'],
                   ['Measured on', f'Original CT grid, {plane}']], [38, 132]), Spacer(1, 5 * mm)]
    for row, versions in approved:
        used = next(v for v in versions if v.id == db.scalar(select(review_decisions.c.mask_version_id).where(
            review_decisions.c.finding_id == row.id)))
        origin = versions[0].source + (f', then edited by a reviewer (version {used.version})' if used.version > 1 else '')
        story.append(KeepTogether([Paragraph(f'Approved finding {row.id}', style['Heading2']), grid([
            ['Region', used.region or 'Not determined: no overlap with head, body or tail'],
            ['Largest axial diameter', f'{used.diameter_mm:.1f} mm'], ['Volume', f'{used.volume_cm3:.2f} cm³'],
            ['Mask source', origin], ['Approval', row.approval_type]], [45, 125]), Spacer(1, 3 * mm),
            key_image(series, used), Spacer(1, 5 * mm)]))
    if not approved:
        if review:
            words = f'No lesion was marked. A reviewer looked at the scan and recorded no lesion. {review.approval_type}.'
        else:
            words = 'Every marked finding was rejected on review, so no finding is reported.'
        story.append(Paragraph(words + ' This does not mean that the scan is normal or that the patient has no cancer.',
                               style['BodyText']))
    name = f'{uuid.uuid4().hex}.pdf'
    SimpleDocTemplate(str(DATA / 'files' / name), pagesize=A4, title=f'PancreasAI case {case_id}', topMargin=18 * mm,
                      bottomMargin=16 * mm).build(story, onFirstPage=add_banner, onLaterPages=add_banner)
    report_id = db.execute(insert(reports).values(
        case_id=case_id, created_by=user.id, case_review_id=review.id if review else None, file_path=name,
        sha256=file_hash(DATA / 'files' / name), model3_status=case.model3_status)).inserted_primary_key[0]
    for row, _ in approved:
        decision = db.scalar(select(review_decisions.c.id).where(review_decisions.c.finding_id == row.id))
        db.execute(insert(report_items).values(report_id=report_id, decision_id=decision))
    log(db, user.id, 'create_report', 'report', report_id)
    return report_id
