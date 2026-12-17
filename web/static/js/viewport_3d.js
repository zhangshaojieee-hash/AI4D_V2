import {api, post} from './api.js';
import {state, setUpstreamArtifact, toast} from './state.js';

const $ = selector => document.querySelector(selector);
const COLORS = {1: '#06B6D4', '-1': '#F43F5E', 0: '#64748B'};
const meshes = new Map();
let THREE, OrbitControls, scene, camera, renderer, controls, rootGroup, raycaster, pointer;
let axisScene, axisCamera, axisRenderer, axisRaycaster, axisHitTargets = [];
let regions = [], design = null, selectedId = null, compileTimer = null, compileSequence = 0, compileController = null;
let referenceDataUrl = null, activeAssetId = null, framedJobId = null;
let pointerDown = null, editorDirty = false;
let generationTimer = null;

async function loadThree() {
  if (THREE) return;
  const [threeModule, controlsModule] = await Promise.all([
    import('https://unpkg.com/three@0.170.0/build/three.module.js'),
    import('https://unpkg.com/three@0.170.0/examples/jsm/controls/OrbitControls.js')
  ]);
  THREE = threeModule;
  OrbitControls = controlsModule.OrbitControls;
}
function disposeModel() {
  for (const child of [...rootGroup.children]) {
    rootGroup.remove(child);
    child.geometry?.dispose();
    if (Array.isArray(child.material)) child.material.forEach(material => material.dispose());
    else child.material?.dispose();
  }
  meshes.clear();
}
function render() { if (renderer && scene && camera) { renderer.render(scene, camera); updateAxisIndicator(); } }
function resize() {
  if (!renderer) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const width = Math.max(1, rect.width), height = Math.max(1, rect.height);
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  render();
}
function updateAxisIndicator() {
  if (!axisRenderer || !axisCamera || !camera) return;
  axisCamera.position.copy(camera.position).sub(controls.target).normalize().multiplyScalar(4);
  axisCamera.up.copy(camera.up);
  axisCamera.lookAt(0, 0, 0);
  axisRenderer.render(axisScene, axisCamera);
}
function setQuickView(view) {
  const offset = Math.max(camera.position.distanceTo(controls.target), 20);
  const directions = {top: new THREE.Vector3(0, 0, 1), front: new THREE.Vector3(0, -1, 0), right: new THREE.Vector3(1, 0, 0), iso: new THREE.Vector3(1, -1, 1).normalize()};
  const targetPosition = view === 'top'
    ? controls.target.clone().add(new THREE.Vector3(0, -0.01, offset))
    : controls.target.clone().addScaledVector(directions[view], offset);
  const startPosition = camera.position.clone(), startTarget = controls.target.clone(), started = performance.now(), duration = 240;
  const animate = now => {
    const t = Math.min(1, (now - started) / duration), eased = 1 - (1 - t) ** 3;
    camera.position.lerpVectors(startPosition, targetPosition, eased);
    controls.target.copy(startTarget);
    camera.up.set(0, 0, 1);
    camera.lookAt(controls.target); controls.update(); render();
    if (t < 1) requestAnimationFrame(animate);
  };
  requestAnimationFrame(animate);
}
function createAxisIndicator() {
  const canvas = $('#view-axis-canvas');
  if (!canvas || axisRenderer) return;
  axisScene = new THREE.Scene();
  axisCamera = new THREE.PerspectiveCamera(32, 1, .1, 20);
  axisCamera.position.set(3, -4, 3);
  axisRenderer = new THREE.WebGLRenderer({canvas, alpha: true, antialias: true});
  axisRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  axisRenderer.setSize(88, 88, false);
  axisCamera.aspect = 1;
  axisCamera.updateProjectionMatrix();
  axisRenderer.setClearColor(0x000000, 0);
  axisRenderer.outputColorSpace = THREE.SRGBColorSpace;
  axisScene.add(new THREE.AmbientLight(0xffffff, 2));
  const axisSpec = [
    {name: 'X', color: 0xef4444, direction: new THREE.Vector3(1, 0, 0)},
    {name: 'Y', color: 0x22c55e, direction: new THREE.Vector3(0, 1, 0)},
    {name: 'Z', color: 0x3b82f6, direction: new THREE.Vector3(0, 0, 1)}
  ];
  axisHitTargets = [];
  for (const axis of axisSpec) {
    for (const sign of [-1, 1]) {
      const direction = axis.direction.clone().multiplyScalar(sign);
      const material = new THREE.MeshBasicMaterial({color: axis.color});
      const shaft = new THREE.Mesh(new THREE.CylinderGeometry(.035, .035, .68, 12), material);
      shaft.position.copy(direction).multiplyScalar(.38);
      shaft.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
      axisScene.add(shaft);
      const tip = new THREE.Mesh(new THREE.SphereGeometry(.115, 20, 16), material);
      tip.position.copy(direction).multiplyScalar(.82);
      tip.userData.viewDirection = direction.clone();
      axisScene.add(tip);
      axisHitTargets.push(tip);
      if (sign > 0) {
        const spriteCanvas = document.createElement('canvas');
        spriteCanvas.width = spriteCanvas.height = 128;
        const ctx = spriteCanvas.getContext('2d');
        ctx.fillStyle = `#${axis.color.toString(16).padStart(6, '0')}`;
        ctx.font = 'bold 92px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(axis.name, 64, 67);
        const label = new THREE.Sprite(new THREE.SpriteMaterial({map: new THREE.CanvasTexture(spriteCanvas), depthTest: false}));
        label.position.copy(direction).multiplyScalar(1.12);
        label.scale.set(.42, .42, 1);
        axisScene.add(label);
      }
    }
  }
  const center = new THREE.Mesh(new THREE.SphereGeometry(.09, 20, 16), new THREE.MeshBasicMaterial({color: 0xe2e8f0}));
  axisScene.add(center);
  axisRaycaster = new THREE.Raycaster();
  canvas.addEventListener('click', event => {
    const rect = canvas.getBoundingClientRect();
    pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
    axisRaycaster.setFromCamera(pointer, axisCamera);
    const hit = axisRaycaster.intersectObjects(axisHitTargets)[0];
    if (hit) setDirectionView(hit.object.userData.viewDirection);
  });
  updateAxisIndicator();
}
function setDirectionView(direction) {
  const offset = Math.max(camera.position.distanceTo(controls.target), 20);
  const targetPosition = controls.target.clone().addScaledVector(direction, offset);
  const startPosition = camera.position.clone(), started = performance.now(), duration = 240;
  const animate = now => {
    const t = Math.min(1, (now - started) / duration), eased = 1 - (1 - t) ** 3;
    camera.position.lerpVectors(startPosition, targetPosition, eased);
    camera.up.copy(Math.abs(direction.z) > .9 ? new THREE.Vector3(0, -direction.z, 0) : new THREE.Vector3(0, 0, 1));
    camera.lookAt(controls.target); controls.update(); render();
    if (t < 1) requestAnimationFrame(animate);
  };
  requestAnimationFrame(animate);
}
function ensureScene() {
  const canvas = $('#workspace-1-canvas');
  if (!canvas || renderer) return;
  const webglCanvas = document.createElement('canvas');
  webglCanvas.className = 'planar-webgl-canvas';
  webglCanvas.setAttribute('aria-hidden', 'true');
  canvas.parentElement.append(webglCanvas);
  scene = new THREE.Scene();
  scene.background = new THREE.Color('#101827');
  camera = new THREE.PerspectiveCamera(38, 1, .01, 2000);
  camera.position.set(42, -54, 55);
  camera.up.set(0, 0, 1);
  renderer = new THREE.WebGLRenderer({canvas: webglCanvas, antialias: true, alpha: false});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  scene.add(new THREE.AmbientLight(0xffffff, 1.2));
  const light = new THREE.DirectionalLight(0xffffff, 2.1);
  light.position.set(-35, -45, 80);
  scene.add(light);
  rootGroup = new THREE.Group();
  scene.add(rootGroup);
  const grid = new THREE.GridHelper(100, 50, '#334155', '#1f2937');
  grid.rotation.x = Math.PI / 2;
  grid.position.z = -.06;
  scene.add(grid);
  const plate = new THREE.Mesh(new THREE.PlaneGeometry(60, 40), new THREE.MeshBasicMaterial({color: '#0b1220', side: THREE.DoubleSide}));
  plate.position.z = -.08;
  scene.add(plate);
  controls = new OrbitControls(camera, webglCanvas);
  controls.enableDamping = false;
  controls.minPolarAngle = 0.05;
  controls.maxPolarAngle = Math.PI - 0.05;
  controls.addEventListener('change', render);
  controls.addEventListener('change', updateAxisIndicator);
  raycaster = new THREE.Raycaster();
  pointer = new THREE.Vector2();
  webglCanvas.addEventListener('pointerdown', event => { pointerDown = {x: event.clientX, y: event.clientY}; });
  webglCanvas.addEventListener('pointerup', event => {
    if (!pointerDown) return;
    const distance = Math.hypot(event.clientX - pointerDown.x, event.clientY - pointerDown.y);
    pointerDown = null;
    if (distance < 5) onCanvasClick(event);
  });
  new ResizeObserver(resize).observe(canvas.parentElement);
  window.addEventListener('resize', resize);
  resize();
  updateAxisIndicator();
}
function colorFor(polarity) { return COLORS[polarity] || COLORS[0]; }
function drawPreview(preview, jobId = preview.job_id) {
  const preserveView = Boolean(framedJobId && jobId && framedJobId === jobId);
  const previousPosition = preserveView ? camera.position.clone() : null;
  const previousTarget = preserveView ? controls.target.clone() : null;
  disposeModel();
  regions = preview.regions || [];
  for (const region of regions) {
    const shape = new THREE.Shape(region.polygon_xy_mm.map(([x, y]) => new THREE.Vector2(x, y)));
    const geometry = new THREE.ExtrudeGeometry(shape, {depth: region.thickness_mm, bevelEnabled: false, curveSegments: 12});
    geometry.translate(0, 0, region.z_base_mm || 0);
    geometry.computeVertexNormals();
    const material = new THREE.MeshStandardMaterial({color: colorFor(region.polarity), roughness: .68, metalness: .05, side: THREE.DoubleSide});
    const mesh = new THREE.Mesh(geometry, material);
    mesh.userData.regionId = region.id;
    rootGroup.add(mesh);
    meshes.set(region.id, mesh);
  }
  rootGroup.position.set(0, 0, 0);
  const box = new THREE.Box3().setFromObject(rootGroup);
  if (!box.isEmpty()) {
    const center = box.getCenter(new THREE.Vector3());
    rootGroup.position.set(-center.x, -center.y, -box.min.z);
    const size = box.getSize(new THREE.Vector3());
    const span = Math.max(size.x, size.y, size.z, 10);
    if (!preserveView) {
      camera.position.set(span * 1.35, -span * 1.75, span * 1.65);
      controls.target.set(0, 0, size.z / 2);
    } else {
      camera.position.copy(previousPosition);
      controls.target.copy(previousTarget);
    }
    camera.near = Math.max(.01, span / 1000);
    camera.far = span * 20;
    camera.updateProjectionMatrix();
    controls.update();
  }
  if (jobId) framedJobId = jobId;
  $('#planar-empty').hidden = regions.length > 0;
  updateRegionSelect();
  highlightSelected();
  render();
}
function updateRegionSelect() {
  const select = $('#region-select');
  if (!select) return;
  const previous = selectedId;
  select.replaceChildren(new Option('选择区域', ''));
  const seen = new Set();
  for (const region of regions) {
    const sourceId = region.source_id || region.id;
    if (seen.has(sourceId)) continue;
    seen.add(sourceId);
    const mirrored = design?.regions?.find(item => item.id === sourceId)?.mirror_x;
    select.add(new Option(`${sourceId}${mirrored ? '（镜像对称）' : ''} · ${region.extruder} · ${region.thickness_mm} mm`, region.id));
  }
  const previousRegion = regions.find(region => region.id === previous);
  const previousSource = previousRegion?.source_id || previousRegion?.id;
  if (previousSource && [...select.options].some(option => option.value === previousSource)) select.value = previousSource;
  else selectedId = regions[0]?.id || null;
  selectRegion(selectedId);
}
function highlightSelected() {
  for (const [id, mesh] of meshes) {
    mesh.material.color.set(colorFor(regions.find(region => region.id === id)?.polarity));
    const chosen = regions.find(region => region.id === selectedId);
    const chosenSource = chosen?.source_id || chosen?.id;
    const sourceId = regions.find(region => region.id === id)?.source_id || id;
    const linked = chosenSource && chosenSource === sourceId;
    mesh.material.emissive.set(linked ? '#ffffff' : '#000000');
    mesh.material.emissiveIntensity = linked ? .18 : 0;
  }
}
function selectRegion(id) {
  const requested = regions.find(item => item.id === id);
  const sourceId = requested?.source_id || requested?.id || id;
  selectedId = regions.find(item => item.id === sourceId)?.id || id || null;
  const region = regions.find(item => item.id === selectedId);
  const select = $('#region-select');
  if (select && select.value !== (region?.source_id || region?.id || '')) select.value = region?.source_id || region?.id || '';
  const editor = $('#region-editor');
  if (editor) editor.hidden = !region;
  if (region) {
    $('#region-thickness').value = region.thickness_mm;
    $('#region-extruder').value = region.extruder;
    $('#region-polarity').value = String(region.polarity);
    $('#region-intensity').value = region.intensity;
    $('#region-pulse').value = region.pulse_ms;
    const mirrored = design?.regions?.find(item => item.id === (region.source_id || region.id))?.mirror_x;
    const label = $('#region-selection-hint');
    if (label) label.textContent = mirrored ? '此区域为镜像对称结构；左右两侧将同步编辑并高亮。' : '';
    syncMagnetControls();
  }
  highlightSelected();
  render();
}
function onCanvasClick(event) {
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const hit = raycaster.intersectObjects([...meshes.values()], false)[0];
  selectRegion(hit?.object.userData.regionId || null);
}
function setStatus(text, kind = 'info') {
  const status = $('#planar-validation-status');
  if (status) { status.textContent = text; status.dataset.state = kind; }
}
function syncEditorToDesign() {
  const region = regions.find(item => item.id === selectedId);
  if (!region || !design) return false;
  const sourceId = region.source_id || region.id.split('_mirror_')[0];
  const source = design.regions.find(item => item.id === sourceId);
  if (!source) return false;
  source.thickness_mm = Number($('#region-thickness').value);
  source.extruder = $('#region-extruder').value;
  source.magnetization.polarity = Number($('#region-polarity').value);
  source.magnetization.intensity = Number($('#region-intensity').value);
  source.magnetization.pulse_ms = Number($('#region-pulse').value);
  return true;
}
function markEditorDirty() {
  if (!syncEditorToDesign()) return;
  editorDirty = true;
  $('#compile-planar')?.classList.add('needs-apply');
  const report = validateEditorLocally();
  if (!report.valid) { setStatus(report.message, 'failed'); return; }
  setStatus('参数已修改，300 ms 后自动重编译…', 'pending');
  clearTimeout(compileTimer);
  compileTimer = setTimeout(() => compileCurrent(), 300);
}
function validateEditorLocally() {
  const region = regions.find(item => item.id === selectedId);
  const height = Number(design?.print_constraints?.layer_height_mm);
  if (!region || !height) return {valid: true};
  const thickness = Number($('#region-thickness').value);
  if (!Number.isFinite(thickness) || thickness <= 0 || Math.abs(thickness / height - Math.round(thickness / height)) > 1e-4) {
    return {valid: false, message: `区域 ${region.source_id || region.id} 厚度需为层高 ${height} mm 的整数倍，调整为合法值后将自动重编译。`};
  }
  return {valid: true};
}
function syncMagnetControls() {
  const polarity = $('#region-polarity');
  const intensity = $('#region-intensity');
  const pulse = $('#region-pulse');
  if (!polarity || !intensity || !pulse) return;
  polarity.disabled = false;
  intensity.disabled = pulse.disabled = Number(polarity.value) === 0;
}
function applyEditor() {
  clearTimeout(compileTimer);
  compileCurrent({manual: true});
}
async function compileCurrent({manual = false} = {}) {
  if (!design) return;
  if (editorDirty && !syncEditorToDesign()) return;
  const validation = validateEditorLocally();
  if (!validation.valid) { setStatus(validation.message, 'failed'); return; }
  const requestSequence = ++compileSequence;
  compileController?.abort();
  compileController = new AbortController();
  const button = $('#compile-planar');
  if (button && manual) button.disabled = true;
  if (button) button.dataset.compiling = 'true';
  setStatus('正在校验并编译水密 STL…', 'pending');
  try {
    const result = await post('/api/planar/compile', {design: structuredClone(design), ...(activeAssetId ? {update_job_id: activeAssetId} : {})}, {signal: compileController.signal});
    if (requestSequence !== compileSequence) return;
    state.planarPreview = result.preview_regions;
    state.planarDesign = design;
    activeAssetId = result.job_id;
    setUpstreamArtifact('planar', {jobId: result.job_id, title: design.semantic.name, footprintMm: design.print_constraints.footprint_mm, regionCount: result.preview_regions.regions.length, stlPaths: Object.entries(result.files).filter(([key]) => key.startsWith('part_')).map(([, path]) => path), magFieldPath: result.files.magnetization_field, ready: true});
    drawPreview(result.preview_regions, result.job_id);
    setStatus(`编译通过 · ${result.validation_report.expanded_region_ids.length} 个展开区域 · job ${result.job_id.slice(0, 8)}`, 'passed');
    editorDirty = false;
    $('#compile-planar')?.classList.remove('needs-apply');
    $('#compile-planar')?.classList.remove('needs-apply');
    $('#continue-slicing').disabled = false;
    await refreshAssets();
  } catch (error) {
    if (error.name === 'AbortError' || requestSequence !== compileSequence) return;
    const messages = error.payload?.errors?.map(item => item.message).filter(Boolean);
    setStatus(`参数未通过校验：${messages?.join('；') || error.message}`, 'failed');
    if (manual) toast(`扁平化编译失败：${messages?.join('；') || error.message}`);
  } finally { if (button && requestSequence === compileSequence) { button.disabled = false; delete button.dataset.compiling; } }
}
function installImageUpload(container) {
  container.insertAdjacentHTML('beforeend', '<div class="reference-upload"><input type="file" accept="image/png,image/jpeg,image/webp" hidden><button type="button" class="reference-pick glass-button">＋ 添加参考图片</button><span>点击、粘贴或拖拽 PNG / JPG / WebP</span><div class="reference-preview" hidden></div></div>');
  const upload = container.querySelector('.reference-upload');
  const input = upload.querySelector('input');
  const preview = upload.querySelector('.reference-preview');
  const setImage = file => {
    if (!file || !/^image\/(png|jpeg|webp)$/.test(file.type)) return toast('请选择 PNG、JPG 或 WebP 图片');
    if (file.size > 8 * 1024 * 1024) return toast('参考图片不能超过 8 MB');
    const reader = new FileReader();
    reader.onload = () => {
      referenceDataUrl = reader.result;
      preview.hidden = false;
      preview.replaceChildren();
      const image = document.createElement('img'); image.src = referenceDataUrl; image.alt = '参考图';
      const remove = document.createElement('button'); remove.textContent = '×'; remove.setAttribute('aria-label', '移除图片');
      remove.onclick = () => { referenceDataUrl = null; preview.hidden = true; input.value = ''; };
      preview.append(image, remove);
    };
    reader.readAsDataURL(file);
  };
  upload.querySelector('button').onclick = () => input.click();
  input.onchange = () => setImage(input.files[0]);
  upload.ondragover = event => { event.preventDefault(); upload.classList.add('dragging'); };
  upload.ondragleave = () => upload.classList.remove('dragging');
  upload.ondrop = event => { event.preventDefault(); upload.classList.remove('dragging'); setImage(event.dataTransfer.files[0]); };
  document.addEventListener('paste', event => {
    const image = [...(event.clipboardData?.items || [])].find(item => item.type.startsWith('image/'));
    if (image) setImage(image.getAsFile());
  });
}
function buildSidebar() {
  const sidebar = document.querySelector('#workspace-1 .placeholder-column');
  if (!sidebar) return;
  sidebar.classList.add('planar-sidebar');
  const prompt = $('#design-prompt');
  const parameterGrid = sidebar.querySelector('.parameter-grid');
  const oldGenerate = $('#generate-planar');
  const oldCompile = $('#compile-planar');
  const modelPanel = document.createElement('section');
  modelPanel.className = 'ai-model-panel';
  modelPanel.innerHTML = '<div class="eyebrow">PLANAR BIOMIMETIC 4D</div><h2>AI 建模</h2><label class="industrial-label" for="design-prompt">描述结构</label>';
  if (prompt) {
    modelPanel.append(prompt);
    prompt.rows = 3;
    prompt.placeholder = '例如：制作 50×30 mm 双翼蝴蝶，中央柔性铰链连接两侧可磁驱动翅膀。';
  }
  installImageUpload(modelPanel);
  if (parameterGrid) {
    const labels = parameterGrid.querySelectorAll('label');
    for (const [index, id, caption, value, step, min, max] of [[2, 'design-layer-height', '层高 (mm)', '.3', '.05', '.1', '.6'], [3, 'design-nozzle', '喷嘴 (mm)', '.6', '.1', '.2', '1.2']]) {
      const input = labels[index]?.querySelector('input');
      if (!input) continue;
      input.readOnly = false; input.type = 'number'; input.id = id; input.value = value;
      input.step = step; input.min = min; input.max = max;
      labels[index].firstChild.textContent = caption;
    }
    modelPanel.append(parameterGrid);
  }
  const styleControl = document.createElement('label');
  styleControl.className = 'industrial-label structure-style-control';
  styleControl.innerHTML = '<span>结构风格</span><select id="structure-style" class="glass-input"><option value="auto" selected>AI 自动</option><option value="continuous">连续整体</option><option value="segmented">多段铰链</option></select>';
  modelPanel.append(styleControl);
  const actions = document.createElement('div'); actions.className = 'ai-action-row';
  const generate = oldGenerate || document.createElement('button');
  generate.id = 'generate-planar'; generate.className = 'glass-button primary-action'; generate.textContent = 'AI 生成结构';
  oldCompile?.remove();
  actions.append(generate); modelPanel.append(actions);
  modelPanel.insertAdjacentHTML('beforeend', '<div id="generation-status" class="generation-status" aria-live="polite"></div><div id="generation-progress" class="generation-progress" hidden><div class="generation-progress-meta"><span id="generation-progress-label">准备中</span><span><b id="generation-progress-percent">0%</b> · <span id="generation-progress-elapsed">0 秒</span></span></div><div class="generation-progress-track"><i id="generation-progress-fill"></i></div></div>');
  const assetsPanel = document.createElement('section'); assetsPanel.className = 'ai-assets-panel';
  assetsPanel.innerHTML = '<div class="asset-heading"><h3>AI 资产 <span class="asset-count">(0)</span></h3><button class="asset-refresh" type="button" title="刷新资产">↻</button></div><div class="planar-assets"><div class="asset-placeholder">正在读取资产…</div></div>';
  sidebar.replaceChildren(modelPanel, assetsPanel);
  assetsPanel.querySelector('.asset-refresh').onclick = refreshAssets;
  const viewport = document.querySelector('#workspace-1 .viewport-canvas');
  viewport.insertAdjacentHTML('beforeend', '<div class="view-controls"><canvas id="view-axis-canvas" class="view-axis" width="88" height="88" aria-label="可点击的三维 XYZ 坐标轴，点击轴端切换视角"></canvas><div class="view-shortcuts"><button data-view="top">俯视</button><button data-view="front">正视</button><button data-view="right">侧视</button><button data-view="iso">等轴</button></div></div>');
  viewport.querySelectorAll('[data-view]').forEach(button => button.addEventListener('click', () => setQuickView(button.dataset.view)));
}
async function generateDesign() {
  const button = $('#generate-planar');
  const status = $('#generation-status');
  const prompt = $('#design-prompt').value.trim();
  if (!prompt) return toast('请先描述希望生成的结构');
  button.disabled = true; status.textContent = 'AI 正在生成结构并检查物理约束…'; status.dataset.state = 'pending';
  const progress = $('#generation-progress'), started = Date.now();
  progress.hidden = false;
  const setProgress = (percent, label) => {
    $('#generation-progress-fill').style.width = `${percent}%`;
    $('#generation-progress-percent').textContent = `${percent}%`;
    $('#generation-progress-label').textContent = label;
    $('#generation-progress-elapsed').textContent = `${Math.floor((Date.now() - started) / 1000)} 秒`;
  };
  setProgress(5, '排队准备生成');
  clearInterval(generationTimer);
  generationTimer = setInterval(() => $('#generation-progress-elapsed').textContent = `${Math.floor((Date.now() - started) / 1000)} 秒`, 1000);
  try {
    const task = await post('/api/planar/generate', {prompt, image_base64: referenceDataUrl, structure_style: $('#structure-style')?.value || 'auto', constraints: {footprint_mm: [Number($('#design-width').value), Number($('#design-height').value)], layer_height_mm: Number($('#design-layer-height').value), nozzle_mm: Number($('#design-nozzle').value)}});
    let result;
    while (true) {
      await new Promise(resolve => setTimeout(resolve, 1000));
      const current = await api(`/api/planar/generate/${task.task_id}`);
      setProgress(current.percent, current.message);
      if (current.status === 'completed') { result = current.result; break; }
      if (current.status === 'failed') { const error = new Error(current.result?.error || current.result?.errors?.map(item => item.message).join('；') || current.message || 'AI 生成失败'); error.payload = current.result; throw error; }
    }
    design = result.design; activeAssetId = result.job_id; state.planarDesign = design; state.planarPreview = result.preview_regions;
    drawPreview(result.preview_regions, result.job_id);
    setUpstreamArtifact('planar', {jobId: result.job_id, title: design.semantic.name, footprintMm: design.print_constraints.footprint_mm, regionCount: result.preview_regions.regions.length, stlPaths: Object.entries(result.files).filter(([key]) => key.startsWith('part_')).map(([, path]) => path), magFieldPath: result.files.magnetization_field, ready: true});
    setStatus(`生成并编译成功 · ${result.preview_regions.regions.length} 个区域`, 'passed');
    status.textContent = '生成并编译成功'; status.dataset.state = 'passed'; $('#continue-slicing').disabled = false; setProgress(100, '完成');
    editorDirty = false; $('#compile-planar')?.classList.remove('needs-apply');
    await refreshAssets();
  } catch (error) {
    const payload = error.payload || {};
    if (payload.design) {
      design = payload.design; state.planarDesign = design; regions = [];
      status.textContent = `需要手动修复：${(payload.errors || []).map(issue => issue.message).join('；')}`; status.dataset.state = 'failed';
      updateRegionSelect();
      const regionId = (payload.errors || []).flatMap(issue => issue.regions || [])[0];
      if (regionId) selectRegion(regionId);
    } else { status.textContent = error.message; status.dataset.state = 'failed'; }
    const errorSummaries = (payload.errors || []).slice(0, 3).map(issue => String(issue.message || '').slice(0, 180)).filter(Boolean);
    const remaining = Math.max(0, (payload.errors || []).length - errorSummaries.length);
    const toastMessage = errorSummaries.length ? `AI 生成失败：${errorSummaries.join('；')}${remaining ? `；另有 ${remaining} 条错误，请查看详情` : ''}` : `AI 生成失败：${String(error.message).slice(0, 420)}`;
    toast(toastMessage);
  } finally { clearInterval(generationTimer); button.disabled = false; }
}
async function refreshAssets() {
  const host = $('#workspace-1 .planar-assets');
  if (!host) return;
  try {
    const {assets} = await api('/api/planar/assets');
    const count = $('#workspace-1 .asset-count');
    if (count) count.textContent = `(${assets.length})`;
    host.replaceChildren();
    if (!assets.length) { host.innerHTML = '<div class="asset-placeholder">还没有生成的结构</div>'; return; }
    for (const asset of assets) {
      const card = document.createElement('article');
      card.className = `asset-card${asset.job_id === activeAssetId ? ' selected' : ''}`;
      const image = document.createElement('img'); image.src = asset.thumbnail_url; image.alt = '';
      const copy = document.createElement('div'); copy.className = 'asset-copy'; copy.innerHTML = '<strong></strong><span></span><small></small>';
      copy.querySelector('strong').textContent = asset.name;
      copy.querySelector('span').textContent = `${asset.footprint_mm.join('×')} mm · ${asset.region_count} 区域`;
      copy.querySelector('small').textContent = new Date(asset.created_at).toLocaleString();
      const remove = document.createElement('button'); remove.className = 'asset-delete'; remove.textContent = '×'; remove.title = '删除资产';
      remove.onclick = async event => {
        event.stopPropagation();
        if (!confirm(`删除资产“${asset.name}”？`)) return;
        try {
          const response = await fetch(`/api/planar/assets/${asset.job_id}`, {method: 'DELETE'});
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          if (activeAssetId === asset.job_id) {
            activeAssetId = null;
            setUpstreamArtifact('planar', {jobId: null, title: '', stlPaths: [], magFieldPath: null, ready: false});
            $('#continue-slicing').disabled = true;
          }
          await refreshAssets();
        } catch (error) { toast(`删除资产失败：${error.message}`); }
      };
      card.append(image, copy, remove);
      card.onclick = () => loadAsset(asset.job_id);
      if (asset.slice_inject?.safety_report?.passed) {
        const download = document.createElement('a');
        download.className = 'glass-button'; download.href = `/api/planar/download/${encodeURIComponent(asset.job_id)}`; download.download = `${asset.job_id}.gcode`; download.textContent = '下载 G-code';
        download.addEventListener('click', event => event.stopPropagation());
        card.append(download);
      }
      host.append(card);
    }
  } catch (error) { host.textContent = `读取资产失败：${error.message}`; }
}
async function loadAsset(jobId) {
  try {
    const item = await api(`/api/planar/assets/${jobId}`);
    design = item.design; activeAssetId = jobId; state.planarDesign = design; state.planarPreview = item.preview_regions;
    $('#design-width').value = design.print_constraints.footprint_mm[0];
    $('#design-height').value = design.print_constraints.footprint_mm[1];
    $('#design-layer-height').value = design.print_constraints.layer_height_mm;
    $('#design-nozzle').value = design.print_constraints.nozzle_mm;
    drawPreview(item.preview_regions, jobId);
    setUpstreamArtifact('planar', {jobId, title: design.semantic.name, footprintMm: design.print_constraints.footprint_mm, regionCount: item.preview_regions.regions.length, stlPaths: Object.entries(item.files || {}).filter(([key]) => key.startsWith('part_')).map(([, path]) => path), magFieldPath: item.files?.magnetization_field || `runs/${jobId}/magnetization_field.json`, ready: true});
    setStatus(`已载入资产 · ${item.preview_regions.regions.length} 个区域`, 'passed');
    $('#continue-slicing').disabled = false;
    await refreshAssets();
  } catch (error) { toast(`资产载入失败：${error.message}`); }
}
export async function initViewportPlaceholder() {
  const canvas = $('#workspace-1-canvas');
  if (!canvas) return;
  try { await loadThree(); ensureScene(); }
  catch (error) { setStatus(`Three.js 加载失败：${error.message}`, 'failed'); return; }
  buildSidebar();
  createAxisIndicator();
  $('#generate-planar').onclick = generateDesign;
  $('#compile-planar')?.addEventListener('click', applyEditor);
  $('#region-select')?.addEventListener('change', event => selectRegion(event.target.value));
  const extruder = $('#region-extruder'), polarity = $('#region-polarity');
  extruder?.addEventListener('change', () => { syncMagnetControls(); markEditorDirty(); });
  polarity?.addEventListener('change', () => {
    if (Number(polarity.value) !== 0) {
      if (Number($('#region-intensity').value) <= 0) $('#region-intensity').value = '.85';
      if (Number($('#region-pulse').value) <= 0) $('#region-pulse').value = '50';
    } else { $('#region-intensity').value = '0'; $('#region-pulse').value = '0'; }
    markEditorDirty();
  });
  ['region-thickness', 'region-intensity', 'region-pulse'].forEach(id => $('#' + id)?.addEventListener('input', markEditorDirty));
  document.addEventListener('ai4d:artifact', event => { if (event.detail?.mode === 'planar' && event.detail.ready) $('#continue-slicing').disabled = false; });
  await refreshAssets();
}
