const $ = id => document.getElementById(id)
const PLANES = ['axial', 'coronal', 'sagittal']
const AXES = { axial: [0, 1, 2], coronal: [0, 2, 1], sagittal: [1, 2, 0] }
const COLOURS = { 19: [86, 180, 233], 18: [0, 158, 115], 20: [204, 121, 167], other: [150, 160, 175] }
const LESION = [230, 159, 0]
let user, current, active, tool = 'move', edits = {}, drawing = false, slices = {}, position = {}, painting = false

function say(text, good = false) {
  $('message').textContent = text
  $('message').className = good ? 'good' : ''
  $('message').hidden = !text
}

async function call(path, method = 'GET', body) {
  const form = body instanceof FormData
  const reply = await fetch('/api' + path, {
    method, body: form ? body : body && JSON.stringify(body),
    headers: body && !form ? { 'Content-Type': 'application/json' } : {}
  })
  if (reply.ok) return reply
  const detail = (await reply.json().catch(() => ({}))).detail
  if (reply.status === 401 && user) location.reload()
  throw Error(Array.isArray(detail) ? detail.map(d => d.msg || d).join(' ') : detail || 'The request failed.')
}

const get = async (path, method, body) => (await call(path, method, body)).json()
const on = (id, event, action) => $(id).addEventListener(event, async e => {
  try { say(''); await action(e) } catch (error) { say(error.message) }
})

function cell(row, text) { row.insertCell().textContent = text ?? ''; return row.lastChild }
function show(page) { for (const p of ['login', 'list', 'audit', 'case']) $(p + '-page').hidden = p !== page }

async function start() {
  user = await get('/me').catch(() => null)
  $('top').hidden = !user
  if (!user) return show('login')
  $('who').textContent = `${user.username} (${user.role})`
  if (user.role === 'administrator') return showAudit()
  if (user.role === 'oncologist') { show(''); return say('Your role cannot open CT cases.') }
  await showList()
}

async function showList() {
  const rows = await get('/cases')
  const body = $('worklist').tBodies[0]
  body.replaceChildren()
  for (const r of rows) {
    const row = body.insertRow()
    for (const text of [r.id, r.data_label, r.source_case_id, r.status, r.reason]) cell(row, text)
    const button = document.createElement('button')
    button.textContent = 'Open'
    button.onclick = () => openCase(r.id).catch(e => say(e.message))
    row.insertCell().append(button)
  }
  $('upload-form').hidden = user.role !== 'radiologist'
  show('list')
}

async function showAudit() {
  const body = $('audit').tBodies[0]
  body.replaceChildren()
  for (const r of await get('/audit')) {
    const row = body.insertRow()
    const object = r.object_type ? `${r.object_type} ${r.object_id}` : ''
    for (const text of [r.created_at.slice(0, 19).replace('T', ' '), r.username, r.action, object, r.detail]) cell(row, text)
  }
  show('audit')
}

async function openCase(id) {
  current = await get('/cases/' + id)
  edits = {}; drawing = false; slices = {}
  active = current.findings[0]?.id
  $('case-title').textContent = `Case ${current.id}`
  const sources = [...new Set(current.findings.map(f => f.versions[0].source))].join(', ')
  $('provenance').textContent = `${current.data_label}${sources ? ' | Masks: ' + sources : ''} | No model output`
  $('warning').textContent = current.warning || ''
  $('warning').hidden = !current.warning
  $('viewer').hidden = !current.images
  show('case')
  if (!current.images) return say(current.reason || 'The image files were deleted after 30 days.')
  position = Object.fromEntries(PLANES.map(p => [p, current.shape[AXES[p][2]] >> 1]))
  makePlanes()
  setTool('move')
  panel()
  await Promise.all(PLANES.map(load))
}

async function refresh() {
  current = await get('/cases/' + current.id)
  edits = {}; drawing = false; slices = {}
  panel()
  await Promise.all(PLANES.map(load))
}

function makePlanes() {
  $('planes').replaceChildren(...PLANES.map(plane => {
    const [a, b, c] = AXES[plane]
    const box = document.createElement('div')
    box.className = 'plane'
    box.innerHTML = `<div class="bar"><b>${plane}</b><input type="range" id="slider-${plane}" min="0" max="${current.shape[c] - 1}" aria-label="${plane} slice"><span id="number-${plane}"></span></div><div class="box"><canvas id="${plane}" width="${current.shape[a]}" height="${current.shape[b]}"></canvas></div>`
    const canvas = box.querySelector('canvas')
    const wide = current.shape[a] * current.spacing[a], high = current.shape[b] * current.spacing[b]
    const scale = Math.min((plane === 'axial' ? 560 : 440) / wide, (plane === 'axial' ? 620 : 330) / high)
    canvas.style.width = wide * scale + 'px'
    canvas.style.height = high * scale + 'px'
    canvas.onwheel = e => { e.preventDefault(); move(plane, position[plane] + Math.sign(e.deltaY)) }
    canvas.onpointerdown = e => press(e, plane)
    canvas.onpointermove = e => { if (painting && plane === 'axial') paint(e) }
    box.querySelector('input').oninput = e => move(plane, +e.target.value)
    return box
  }))
}
onpointerup = () => { painting = false }

function move(plane, index) {
  position[plane] = Math.max(0, Math.min(current.shape[AXES[plane][2]] - 1, index))
  return load(plane)
}

async function load(plane) {
  const index = position[plane], id = current.id
  $('slider-' + plane).value = index
  $('number-' + plane).textContent = `${index + 1} / ${current.shape[AXES[plane][2]]}`
  const raw = await (await call(`/cases/${id}/slice/${plane}/${index}`)).arrayBuffer()
  if (index !== position[plane] || id !== current.id) return
  const size = raw.byteLength / 4
  slices[plane] = { index, ct: new Int16Array(raw, 0, size), anatomy: new Uint8Array(raw, 2 * size, size), lesion: new Uint8Array(raw, 3 * size, size) }
  draw(plane)
}

function draw(plane) {
  const s = slices[plane]
  if (!s) return
  const canvas = $(plane), context = canvas.getContext('2d'), image = context.createImageData(canvas.width, canvas.height)
  const low = $('level').value - $('width').value / 2, scale = 255 / $('width').value, mix = $('opacity').value / 100
  const anatomy = $('show-anatomy').checked, lesions = $('show-lesion').checked
  const edit = plane === 'axial' && edits[s.index], number = order()
  for (let i = 0, p = 0; i < s.ct.length; i++, p += 4) {
    const grey = (s.ct[i] - low) * scale
    const label = s.lesion[i], marked = edit ? edit[i] || (label && label !== number) : label
    const colour = lesions && marked ? LESION : anatomy && s.anatomy[i] ? COLOURS[s.anatomy[i]] || COLOURS.other : null
    const part = colour ? (colour === COLOURS.other ? mix / 2 : mix) : 0
    for (let c = 0; c < 3; c++) image.data[p + c] = colour ? grey * (1 - part) + colour[c] * part : grey
    image.data[p + 3] = 255
  }
  context.putImageData(image, 0, 0)
  canvas.dataset.drawn = `${current.id}:${s.index}`
}

const order = () => drawing ? 0 : current.findings.findIndex(f => f.id === active) + 1
const redraw = () => PLANES.forEach(draw)

function place(e, plane) {
  const canvas = $(plane), r = canvas.getBoundingClientRect()
  return [Math.floor((e.clientX - r.left) / r.width * canvas.width), Math.floor((e.clientY - r.top) / r.height * canvas.height)]
}

function press(e, plane) {
  if (tool !== 'move' && plane === 'axial') { painting = true; return paint(e) }
  const at = place(e, plane), [a, b] = AXES[plane]
  for (const other of PLANES) if (other !== plane) move(other, at[AXES[other][2] === a ? 0 : 1])
}

function paint(e) {
  const s = slices.axial, number = order()
  if (!s || s.index !== position.axial) return
  if (!edits[s.index]) edits[s.index] = Uint8Array.from(s.lesion, v => number && v === number ? 1 : 0)
  const mask = edits[s.index], [x, y] = place(e, 'axial'), width = $('axial').width, height = $('axial').height, r = +$('brush').value
  for (let j = Math.max(0, y - r); j <= Math.min(height - 1, y + r); j++)
    for (let i = Math.max(0, x - r); i <= Math.min(width - 1, x + r); i++)
      if ((i - x) ** 2 + (j - y) ** 2 < r * r) mask[j * width + i] = tool === 'brush' ? 1 : 0
  $('save').disabled = $('cancel').disabled = false
  draw('axial')
}

function packed() {
  return Object.fromEntries(Object.entries(edits).map(([index, mask]) => {
    const bytes = new Uint8Array(Math.ceil(mask.length / 8))
    mask.forEach((v, i) => { if (v) bytes[i >> 3] |= 128 >> (i & 7) })
    let text = ''
    for (let i = 0; i < bytes.length; i += 8192) text += String.fromCharCode(...bytes.subarray(i, i + 8192))
    return [index, btoa(text)]
  }))
}

function setTool(name) {
  tool = name
  for (const t of ['move', 'brush', 'erase']) $('tool-' + t).setAttribute('aria-pressed', t === name)
}

function button(text, action, off = false) {
  const b = document.createElement('button')
  b.textContent = text
  b.disabled = off
  b.onclick = async () => { try { say(''); await action() } catch (error) { say(error.message) } }
  return b
}

function panel() {
  const reviewer = user.role === 'radiologist', finding = current.findings.find(f => f.id === active)
  $('legend').innerHTML = [['Head', 19], ['Body', 18], ['Tail', 20], ['Other anatomy', 'other']].map(([n, c]) =>
    `<span><i style="background:rgb(${COLOURS[c]})"></i>${n}</span>`).join('') + `<span><i style="background:rgb(${LESION})"></i>Lesion</span>`
  $('findings').replaceChildren(...current.findings.map(f => {
    const box = document.createElement('div'), last = f.versions.at(-1)
    box.className = 'finding' + (f.id === active ? ' active' : '')
    box.dataset.id = f.id
    const title = document.createElement('b'), state = document.createElement('div')
    title.textContent = `Finding ${f.id}`
    state.textContent = f.state
    const table = document.createElement('table')
    const head = table.insertRow()
    for (const t of ['Version', 'Source', 'Diameter', 'Volume', 'Region']) cell(head, t)
    for (const v of f.versions) {
      const row = table.insertRow()
      for (const t of [v.version, v.source, v.diameter_mm.toFixed(1) + ' mm', v.volume_cm3.toFixed(2) + ' cm³', v.region || 'not determined']) cell(row, t)
    }
    const row = document.createElement('div')
    row.className = 'row'
    row.append(button('Go to', () => goTo(f)))
    if (reviewer && f.status === 'unreviewed')
      for (const [text, decision] of [['Approve', 'approved'], ['Reject', 'rejected']])
        row.append(button(text, async () => { await get(`/findings/${f.id}/decision`, 'POST', { decision, version: last.version }); await refresh() }))
    box.append(title, state, table, row)
    return box
  }))
  if (!current.findings.length) $('findings').textContent = 'No lesion is marked – radiologist review required. This does not mean that the scan is normal.'
  $('edit-tools').hidden = !reviewer
  $('tool-brush').disabled = $('tool-erase').disabled = !drawing && finding?.status !== 'unreviewed'
  $('save').disabled = $('cancel').disabled = !Object.keys(edits).length
  $('review').replaceChildren()
  if (current.review) $('review').textContent = `Review recorded: no lesion found. ${current.review}.`
  else if (!current.findings.length && reviewer)
    $('review').append(button('I reviewed all slices and found no lesion', async () => { await get(`/cases/${current.id}/review`, 'POST'); await refresh() }))
  $('phase').value = current.phase
  $('confirm-phase').hidden = $('report').hidden = $('phase').parentElement.hidden = !reviewer
  $('blockers').textContent = current.blockers.join(' ')
  $('report').disabled = current.blockers.length > 0
  $('reports').replaceChildren(...current.reports.map(id => {
    const link = document.createElement('a')
    link.href = '/api/reports/' + id
    link.target = '_blank'
    link.textContent = `Open report ${id}`
    return Object.assign(document.createElement('p'), {}).appendChild(link).parentElement
  }))
}

async function goTo(finding) {
  if (Object.keys(edits).length) throw Error('Save or discard your edit first.')
  active = finding.id; drawing = false
  const centre = await get(`/findings/${finding.id}/centre`)
  panel()
  await Promise.all(PLANES.map(p => move(p, centre[AXES[p][2]])))
}

on('login-form', 'submit', async e => {
  e.preventDefault()
  await get('/login', 'POST', Object.fromEntries(new FormData(e.target)))
  e.target.reset()
  await start()
})
on('logout', 'click', async () => { await get('/logout', 'POST'); location.reload() })
on('back', 'click', showList)
on('upload-form', 'submit', async e => {
  e.preventDefault()
  const form = new FormData(e.target)
  for (const name of ['lesion', 'anatomy']) if (!form.get(name).size) form.delete(name)
  const made = await get('/cases', 'POST', form)
  e.target.reset()
  await showList()
  say(`Case ${made.id} was stored: ${made.status}.`, true)
})
for (const t of ['move', 'brush', 'erase']) on('tool-' + t, 'click', () => setTool(t))
for (const id of ['show-anatomy', 'show-lesion', 'opacity', 'level', 'width']) on(id, 'input', redraw)
on('draw', 'click', () => {
  if (Object.keys(edits).length) throw Error('Save or discard your edit first.')
  drawing = true; panel(); setTool('brush')
})
on('cancel', 'click', async () => { edits = {}; drawing = false; setTool('move'); panel(); redraw() })
on('save', 'click', async () => {
  if (drawing) active = (await get(`/cases/${current.id}/findings`, 'POST', { slices: packed() })).id
  else await get(`/findings/${active}/mask`, 'PUT', { base_version: current.findings.find(f => f.id === active).versions.at(-1).version, slices: packed() })
  await refresh()
  setTool('move')
  say('A new mask version was saved. The earlier version is unchanged.', true)
})
on('confirm-phase', 'click', async () => { await get(`/cases/${current.id}/phase`, 'PUT', { phase: $('phase').value }); await openCase(current.id) })
on('report', 'click', async () => {
  const id = (await get(`/cases/${current.id}/report`, 'POST')).id
  await refresh()
  say(`Report ${id} is ready.`, true)
})
addEventListener('keydown', e => {
  if ($('case-page').hidden || !['ArrowUp', 'ArrowDown'].includes(e.key) || ['INPUT', 'SELECT'].includes(e.target.tagName)) return
  e.preventDefault()
  move('axial', position.axial + (e.key === 'ArrowDown' ? 1 : -1)).catch(error => say(error.message))
})
start()
