import base64
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Literal
from uuid import uuid4

import numpy as np
from fastapi import Body, Cookie, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError

from database.tables import audit_logs, case_reviews, cases, findings, reports, user_sessions, users
from poc import auth
from poc import cases as work
from poc.geometry import axis_codes, is_oblique, spacing, to_view, view_affine
from poc.measure import box
from poc.report import BANNER, create_report
from poc.store import DATA, log, open_array, open_database, open_mask

MAX_UPLOAD = 1_000_000_000
PLANES = {'axial': 2, 'coronal': 1, 'sagittal': 0}
READERS, REVIEWER, ADMIN = ('radiologist', 'surgeon'), ('radiologist',), ('administrator',)
engine = open_database()
app = FastAPI(title='PancreasAI proof of concept', docs_url=None, redoc_url=None, openapi_url=None)


def database():
    with engine.begin() as db:
        yield db


def allow(*roles):
    def check(request: Request, session: str | None = Cookie(None)):
        with engine.begin() as db:
            try:
                user = auth.current_user(db, session)
                failed = None
            except HTTPException as error:
                failed = error
            if not failed and roles and user.role not in roles:
                log(db, user.id, 'access_denied', detail=f'{request.method} {request.url.path}')
                failed = HTTPException(403, 'Your role cannot do this.')
        if failed:
            raise failed
        return user
    return Depends(check)


@app.middleware('http')
async def safe_headers(request, call_next):
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['Content-Security-Policy'] = "default-src 'self'; style-src 'self' 'unsafe-inline'"
    if request.url.path.startswith('/api'):
        response.headers['Cache-Control'] = 'no-store'
    return response


@app.exception_handler(IntegrityError)
def conflict(request, error):
    return JSONResponse({'detail': 'Someone else changed this first. Reload and try again.'}, 409)


@app.post('/api/login')
def login(response: Response, username: str = Body(), password: str = Body()):
    with engine.begin() as db:
        token = auth.login(db, username, password)
    if not token:
        raise HTTPException(401, 'Wrong username or password, or the account is locked for 15 minutes.')
    response.set_cookie('session', token, httponly=True, secure=True, samesite='strict')
    return {'ok': True}


@app.post('/api/logout')
def logout(response: Response, user=allow(), db=Depends(database, scope='function')):
    db.execute(delete(user_sessions).where(user_sessions.c.id == user.session_id))
    log(db, user.id, 'logout')
    response.delete_cookie('session')
    return {'ok': True}


@app.get('/api/me')
def me(user=allow()):
    return {'username': user.username, 'role': user.role, 'approval_type': auth.approval_type(user), 'banner': BANNER}


@app.put('/api/users/{user_id}/verified')
def verify_user(user_id: int, verified: bool = Body(embed=True), user=allow(*ADMIN), db=Depends(database, scope='function')):
    changed = db.execute(update(users).where(users.c.id == user_id).values(verified_clinical=verified)).rowcount
    if not changed:
        raise HTTPException(404, 'User not found.')
    log(db, user.id, 'set_verified', 'user', user_id, str(verified))
    return {'ok': True}


@app.get('/api/audit')
def audit(user=allow(*ADMIN), db=Depends(database, scope='function')):
    rows = db.execute(select(audit_logs, users.c.username).outerjoin(users).order_by(audit_logs.c.id.desc()).limit(200))
    return [dict(row._mapping) for row in rows]


@app.get('/api/cases')
def worklist(user=allow(*READERS), db=Depends(database, scope='function')):
    rows = db.execute(select(cases).order_by(cases.c.created_at, cases.c.id)).all()
    return [dict(id=r.id, source_case_id=r.source_case_id, data_label=r.data_label, status=r.status,
                 flag=r.flag, reason=r.status_reason, created_at=r.created_at) for r in rows]


def save_upload(upload, folder, kinds):
    name = (upload.filename or '').lower()
    kind = next((k for k in kinds if name.endswith(k)), None)
    if not kind:
        raise HTTPException(422, f'Use one of these file types: {", ".join(kinds)}.')
    path, size = Path(folder) / (uuid4().hex + kind), 0
    with open(path, 'wb') as out:
        while part := upload.file.read(1 << 22):
            size += len(part)
            if size > MAX_UPLOAD:
                raise HTTPException(413, 'The file is larger than 1 GB.')
            out.write(part)
    return path, kind.strip('.')


@app.post('/api/cases')
def upload_case(ct: UploadFile = File(), lesion: UploadFile | None = File(None), anatomy: UploadFile | None = File(None),
                source: str | None = Form(None), user=allow(*REVIEWER)):
    folder = tempfile.mkdtemp()
    try:
        path, kind = save_upload(ct, folder, ['.nii.gz', '.nii', '.zip'])
        masks = [save_upload(m, folder, ['.nii.gz', '.nii'])[0] if m and m.filename else None for m in (lesion, anatomy)]
        with engine.begin() as db:
            case_id = work.create_case(db, user.id, path, kind, *masks, source)
            return {'id': case_id, 'status': work.get_case(db, case_id).status}
    except ValueError as error:
        with engine.begin() as db:
            log(db, user.id, 'upload_rejected', detail=str(error))
        raise HTTPException(422, f'{error} Check the file and upload it again.') from error
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def describe(row, versions):
    if row.status == 'unreviewed':
        state = f'{versions[0].source} mask – not reviewed'
    else:
        state = f'{row.status.capitalize()} – {row.approval_type}'
    return dict(id=row.id, origin=row.origin, status=row.status, state=state, versions=[dict(
        version=v.version, source=v.source, created_at=v.created_at, sha256=v.sha256, diameter_mm=v.diameter_mm,
        volume_cm3=v.volume_cm3, region=v.region) for v in versions])


@app.get('/api/cases/{case_id}')
def open_case(case_id: int, user=allow(*READERS), db=Depends(database, scope='function')):
    case = work.get_case(db, case_id)
    log(db, user.id, 'view_case', 'case', case_id)
    out = dict(id=case.id, status=case.status, reason=case.status_reason, data_label=case.data_label,
               source_case_id=case.source_case_id, model3_status=case.model3_status, images=False, findings=[],
               blockers=work.report_blockers(db, case_id))
    if case.status in ('Not suitable', 'Expired'):
        return out
    series = work.get_series(db, case_id)
    affine = np.array(series.affine)
    view = to_view(np.empty(series.shape, np.bool_), affine)
    review = db.execute(select(case_reviews).where(case_reviews.c.case_id == case_id)).first()
    found = work.list_findings(db, case_id)
    out.update(images=True, shape=view.shape, spacing=spacing(view_affine(affine, series.shape)).tolist(),
               axes=axis_codes(affine), oblique=is_oblique(affine), phase=series.phase,
               phase_confirmed=bool(series.phase_confirmed_by), warning=work.warnings(case, series.phase),
               anatomy=bool(series.anatomy_path), findings=[describe(*f) for f in found],
               review=review.approval_type if review else None,
               reports=[r.id for r in db.execute(select(reports).where(reports.c.case_id == case_id))])
    return out


@lru_cache(maxsize=4)
def lesion_map(files, shape):
    out = np.zeros(shape, np.uint8, order='F')
    for i, name in enumerate(files, 1):
        out[open_mask(name, shape) > 0] = i
    return out


@app.get('/api/cases/{case_id}/slice/{plane}/{index}')
def get_slice(case_id: int, plane: Literal['axial', 'coronal', 'sagittal'], index: int, user=allow(*READERS),
              db=Depends(database, scope='function')):
    series = work.get_series(db, case_id)
    affine, shape, axis = np.array(series.affine), tuple(series.shape), PLANES[plane]
    files = tuple(versions[-1].file_path for _, versions in work.list_findings(db, case_id))
    anatomy = work.anatomy_of(series)
    layers = [open_array(series.file_path), anatomy, lesion_map(files, shape) if files else None]
    size = to_view(layers[0], affine).shape[axis]
    if not 0 <= index < size:
        raise HTTPException(404, 'Slice not found.')
    place = tuple(index if i == axis else slice(None) for i in range(3))
    cut = [None if layer is None else to_view(layer, affine)[place].T for layer in layers]
    cut = [np.zeros(cut[0].shape, np.uint8) if part is None else part for part in cut]
    return Response(b''.join(np.ascontiguousarray(part).tobytes() for part in cut), media_type='application/octet-stream')


def unpack(slices):
    try:
        return {int(k): base64.b64decode(v, validate=True) for k, v in slices.items()}
    except ValueError as error:
        raise HTTPException(422, 'The edited slices cannot be read.') from error


@app.post('/api/cases/{case_id}/findings')
def draw(case_id: int, slices: dict[str, str] = Body(embed=True), user=allow(*REVIEWER), db=Depends(database, scope='function')):
    return {'id': work.draw_finding(db, user, case_id, unpack(slices))}


@app.get('/api/findings/{finding_id}/centre')
def centre(finding_id: int, user=allow(*READERS), db=Depends(database, scope='function')):
    """View position of the finding, on the axial slice where it is largest."""
    case_id = db.scalar(select(findings.c.case_id).where(findings.c.id == finding_id))
    if not case_id:
        raise HTTPException(404, 'Finding not found.')
    series = work.get_series(db, case_id)
    mask = open_mask(work.versions_of(db, finding_id)[-1].file_path, tuple(series.shape))
    view = to_view(mask, np.array(series.affine))
    small = box(view)
    best = int(np.count_nonzero(view[small], axis=(0, 1)).argmax()) + small[2].start
    x, y = np.argwhere(view[:, :, best]).mean(0)
    return [int(x), int(y), best]


@app.put('/api/findings/{finding_id}/mask')
def edit(finding_id: int, base_version: int = Body(), slices: dict[str, str] = Body(), user=allow(*REVIEWER),
         db=Depends(database, scope='function')):
    work.save_edit(db, user, finding_id, base_version, unpack(slices))
    return {'ok': True}


@app.post('/api/findings/{finding_id}/decision')
def decide(finding_id: int, decision: Literal['approved', 'rejected'] = Body(), version: int = Body(),
           user=allow(*REVIEWER), db=Depends(database, scope='function')):
    work.decide(db, user, finding_id, decision, version)
    return {'ok': True}


@app.post('/api/cases/{case_id}/review')
def confirm_no_lesion(case_id: int, user=allow(*REVIEWER), db=Depends(database, scope='function')):
    work.confirm_no_lesion(db, user, case_id)
    return {'ok': True}


@app.put('/api/cases/{case_id}/phase')
def confirm_phase(case_id: int, phase: Literal['non-contrast', 'arterial', 'portal-venous', 'delayed'] = Body(embed=True),
                  user=allow(*REVIEWER), db=Depends(database, scope='function')):
    work.confirm_phase(db, user, case_id, phase)
    return {'ok': True}


@app.post('/api/cases/{case_id}/report')
def make_report(case_id: int, user=allow(*REVIEWER), db=Depends(database, scope='function')):
    return {'id': create_report(db, user, case_id)}


@app.get('/api/reports/{report_id}')
def get_report(report_id: int, user=allow(*READERS), db=Depends(database, scope='function')):
    row = db.execute(select(reports).where(reports.c.id == report_id)).first()
    if not row or not (DATA / 'files' / row.file_path).exists():
        raise HTTPException(404, 'Report not found.')
    log(db, user.id, 'download_report', 'report', report_id)
    return FileResponse(DATA / 'files' / row.file_path, media_type='application/pdf',
                        filename=f'PancreasAI_case_{row.case_id}.pdf', content_disposition_type='inline')


app.mount('/', StaticFiles(directory=Path(__file__).parent / 'static', html=True))
