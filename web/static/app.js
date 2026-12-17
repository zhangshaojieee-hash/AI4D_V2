const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
let lastTaskPayload = null;

const viewTitles = { overview: '工作台总览', model: '模型工作台', gcode: 'G-code 查看', printer: 'Klipper 控制', settings: '模型 API 设置', service: 'Web 服务管理' };

function arrangeModelPipeline() {
  const modelView = $('#view-model');
  const suggestion = $('.suggestion-panel');
  const batch = $('#batch-correction');
  const motion = $('.motion-panel');
  if (!modelView || !suggestion || !batch || !motion || $('#structure-correction-stage')) return;
  const stage = document.createElement('section');
  stage.id = 'structure-correction-stage';
  stage.className = 'workbench-stage structure-correction-stage';
  stage.dataset.workbenchStage = '2';
  const heading = document.createElement('div');
  heading.className = 'stage-heading';
  const intro = document.createElement('div');
  intro.innerHTML = '<span class="eyebrow">STAGE 02</span><h2>结构修正</h2>';
  const badge = document.createElement('span');
  badge.id = 'structure-correction-stage-state';
  badge.className = 'tag amber-tag';
  badge.textContent = '等待候选审核';
  heading.append(intro, badge);
  stage.append(heading);
  suggestion.parentElement.insertBefore(stage, suggestion);
  stage.append(batch);
  const helper = document.createElement('details');
  helper.className = 'suggestion-helper';
  const summary = document.createElement('summary');
  summary.innerHTML = '<span><strong>模型辅助检查</strong><small>可选：生成一份建议草稿</small></span><span class="tag gray-tag">可选</span>';
  helper.append(summary);
  helper.append(suggestion);
  stage.append(helper);
  const suggestionButton = $('#request-suggestion');
  if (suggestionButton) suggestionButton.textContent = '生成辅助意见草稿';
  const suggestionOption = $('#suggestion-kind option[value="motion_intent"]');
  if (suggestionOption) suggestionOption.disabled = true;

  const motionStage = document.createElement('section');
  motionStage.id = 'motion-intent-stage';
  motionStage.className = 'workbench-stage motion-stage';
  motionStage.dataset.workbenchStage = '3';
  const motionHeading = document.createElement('div');
  motionHeading.className = 'stage-heading';
  const motionIntro = document.createElement('div');
  motionIntro.innerHTML = '<span class="eyebrow">STAGE 03</span><h2>运动意图</h2>';
  const motionState = document.createElement('span');
  motionState.id = 'motion-stage-state';
  motionState.className = 'tag gray-tag';
  motionState.textContent = '等待结构修正审核';
  motionHeading.append(motionIntro, motionState);
  motionStage.append(motionHeading, motion);
  stage.after(motionStage);

  const stepper = document.createElement('details');
  stepper.className = 'workbench-stepper';
  stepper.open = true;
  const stepSummary = document.createElement('summary');
  stepSummary.innerHTML = '<span><strong>工作流程</strong><small>推理与审核 → 结构修正 → 运动意图</small></span><span class="tag gray-tag">三步</span>';
  stepper.append(stepSummary);
  const links = document.createElement('nav');
  links.setAttribute('aria-label', '模型处理步骤');
  const stepLabels = ['推理与审核', '结构修正', '运动意图'];
  for (const [index, label] of stepLabels.entries()) {
    const item = document.createElement('a');
    item.className = 'workbench-step';
      item.href = index === 0 ? '#inference-review-stage' : index === 1 ? '#structure-correction-stage' : '#motion-intent-stage';
    item.innerHTML = `<b>0${index + 1}</b><span>${label}</span>`;
    if (index === 0) item.setAttribute('aria-current', 'step');
    item.addEventListener('click', (event) => {
      event.preventDefault();
      (index === 0 ? inferenceStage : index === 1 ? stage : motionStage).scrollIntoView({ behavior: 'smooth', block: 'start' });
      const nextCurrent = index === 1 && motionStage.classList.contains('stage-locked') ? 1 : index;
      links.querySelectorAll('.workbench-step').forEach((step, stepIndex) => {
        if (stepIndex === nextCurrent) step.setAttribute('aria-current', 'step');
        else step.removeAttribute('aria-current');
      });
    });
    links.append(item);
  }
  stepper.append(links);
  modelView.querySelector('.section-heading').after(stepper);

  const inferenceStage = document.createElement('section');
  inferenceStage.id = 'inference-review-stage';
  inferenceStage.className = 'workbench-stage inference-review-stage';
  inferenceStage.dataset.workbenchStage = '1';
  const inferenceHeading = document.createElement('div');
  inferenceHeading.className = 'stage-heading';
  const inferenceIntro = document.createElement('div');
  inferenceIntro.innerHTML = '<span class="eyebrow">STAGE 01</span><h2>推理与审核</h2>';
  const inferenceState = document.createElement('span');
  inferenceState.id = 'inference-stage-state';
  inferenceState.className = 'tag amber-tag';
  inferenceState.textContent = '等待官方推理';
  inferenceHeading.append(inferenceIntro, inferenceState);
  inferenceStage.append(inferenceHeading);
  stepper.after(inferenceStage);

  const workbenchGrid = modelView.querySelector('.workbench-grid');
  const visionReview = modelView.querySelector('.vision-review-panel');
  if (workbenchGrid) inferenceStage.append(workbenchGrid);
  if (visionReview) inferenceStage.append(visionReview);

  const updatePipeline = () => {
    const task = lastTaskPayload;
    const taskReady = task?.state === 'ready';
    const structure = task?.structure;
    const reviewComplete = structure?.review?.status === 'approved_for_planning';
    const acceptedRevision = !motionStage.classList.contains('stage-locked');
    const currentIndex = !taskReady || !reviewComplete ? 0 : acceptedRevision ? 2 : 1;
    badge.textContent = taskReady ? (reviewComplete ? '结构审核已通过' : '等待结构审核') : '等待推理导入';
    inferenceState.textContent = taskReady ? (reviewComplete ? '结构审核已通过' : '待完成人工审核') : '等待官方推理';
    inferenceState.className = `tag ${reviewComplete ? 'green-tag' : 'amber-tag'}`;
    motionState.textContent = acceptedRevision ? '结构修正已接受 · 可继续' : '等待结构修正审核';
    motionState.className = `tag ${acceptedRevision ? 'green-tag' : 'gray-tag'}`;
    links.querySelectorAll('.workbench-step').forEach((step, index) => {
      if (index === currentIndex) step.setAttribute('aria-current', 'step');
      else step.removeAttribute('aria-current');
    });
  };
  const observer = new MutationObserver(updatePipeline);
  observer.observe(motionStage, { attributes: true, attributeFilter: ['class'] });
  document.addEventListener('ai4d:inference-task-updated', updatePipeline);
  updatePipeline();
}

function showView(name) {
  $$('.view').forEach((view) => view.classList.toggle('active', view.id === `view-${name}`));
  $$('.nav-item').forEach((item) => item.classList.toggle('active', item.dataset.view === name));
  $('#page-title').textContent = viewTitles[name];
  if (name === 'model') pollInferenceCompletion(true);
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', arrangeModelPipeline, { once: true });
else arrangeModelPipeline();
$$('.nav-item').forEach((item) => item.addEventListener('click', () => {
  showView(item.dataset.view);
}));
$$('[data-jump]').forEach((item) => item.addEventListener('click', () => showView(item.dataset.jump)));

async function getJson(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok && !data.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

async function refreshHealth() {
  try {
    const health = await getJson('/api/health');
    $('#health-label').textContent = health.ok ? '服务运行正常' : '服务异常';
  } catch (error) {
    $('#health-label').textContent = '后端未连接';
  }
}
$('#refresh-btn').addEventListener('click', refreshHealth);
refreshHealth();

async function requestWebServiceAction(action) {
  const label = action === 'restart' ? '重启' : '关闭';
  if (!window.confirm(`确定${label} AI4D Web 服务吗？这不会停止 Demo 或关闭电脑。`)) return;
  const result = $('#web-service-result');
  showResult(result, `正在${label} Web 服务…`);
  try {
    await getJson(`/api/web/${action}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
    $('#web-service-status').textContent = action === 'restart' ? '正在重启' : '正在关闭';
    $('#web-service-status').className = 'tag amber-tag';
    if (action === 'shutdown') showResult(result, '服务已关闭。当前页面即将无法连接；再次启动请运行 web/start.sh。', 'success-box');
    else {
      showResult(result, '服务正在重启，页面会自动等待重新连接…', 'success-box');
      const deadline = Date.now() + 30000;
      const timer = window.setInterval(async () => {
        try {
          await getJson('/api/health');
          window.clearInterval(timer);
          $('#web-service-status').textContent = '运行中';
          $('#web-service-status').className = 'tag green-tag';
          showResult(result, 'Web 服务已重新启动。', 'success-box');
          refreshHealth();
        } catch (_) {
          if (Date.now() > deadline) {
            window.clearInterval(timer);
            showResult(result, '尚未检测到服务恢复。请在终端运行 web/start.sh。', 'error-box');
          }
        }
      }, 1000);
    }
  } catch (error) { showResult(result, error.message, 'error-box'); }
}
$('#restart-web-service').addEventListener('click', () => requestWebServiceAction('restart'));
$('#shutdown-web-service').addEventListener('click', () => requestWebServiceAction('shutdown'));

(async () => {
  try {
    const config = await getJson('/api/config');
    $('#particulate-frame').src = config.particulate_url || 'about:blank';
    if (config.moonraker_url) $('#moonraker-url').value = config.moonraker_url;
    $('#model-ready-label').textContent = config.model?.configured ? `模型已配置 · ${config.model.model}` : '尚未配置模型 API';
    $('#model-config-status').textContent = config.model?.configured ? '已配置' : '未配置';
    $('#model-config-status').className = `tag ${config.model?.configured ? 'green-tag' : 'gray-tag'}`;
    $('#api-base-url').value = config.model?.base_url || '';
    $('#api-model').value = config.model?.model || '';
    $('#api-key-state').textContent = config.model?.configured ? '密钥已在当前服务进程中配置；不会回显。' : '密钥未配置';
  } catch (_) {}
})();
$('#open-demo').addEventListener('click', () => {
  const url = $('#particulate-frame').src;
  if (url && url !== 'about:blank') window.open(url, '_blank', 'noopener');
});

$('#inspect-adapter').addEventListener('click', async () => {
  const result = $('#adapter-result');
  result.textContent = '正在读取官方输出并运行适配器…';
  try {
    const data = await getJson('/api/adapter/inspect', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ output_dir: $('#output-dir').value }) });
    result.className = 'result-box';
    result.textContent = JSON.stringify({ source: data.structure.source, parts: data.structure.parts?.length, joints: data.structure.joints?.length, review: data.structure.review }, null, 2);
  } catch (error) { result.className = 'result-box error-box'; result.textContent = error.message; }
});

const reviewCheckLabels = {
  parts_correct: '部件正确',
  segmentation_correct: '分割正确',
  joint_exists: '关节存在',
  joint_type_correct: '关节类型正确',
  parent_child_correct: '父子关系正确',
  axis_correct: '轴线正确',
  unit_confirmed: '单位已确认',
};

$('#confirm-structure-review').addEventListener('click', async () => {
  const result = $('#structure-review-result');
  const reviewer = $('#structure-reviewer').value.trim();
  const structurePath = $('#structure-path').value.trim();
  if (!structurePath) return showResult(result, '请先导入 Structure JSON。', 'error-box');
  if (!reviewer) return showResult(result, '请填写审核人姓名。', 'error-box');

  const checks = Object.fromEntries($$('#structure-review-checks input[data-check]').map((input) => [input.dataset.check, input.checked]));
  showResult(result, '正在保存人工审核记录…');
  try {
    const data = await getJson('/api/structure/review', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ structure_path: structurePath, reviewer, checks }),
    });
    const approved = data.review.status === 'approved_for_planning';
    const badge = $('#human-review-status');
    badge.textContent = approved ? '审核已通过' : '审核已完成 · 待跟进';
    badge.className = `tag ${approved ? 'green-tag' : 'amber-tag'}`;

    const missing = data.missing_checks || [];
    if (missing.length) {
      $('#suggestion-kind').value = 'structure_correction';
      $('#suggestion-prompt').value = data.follow_up_prompt;
      $('#suggestion-structure').value = structurePath;
      showResult(result, `审核记录已保存。未通过项：${missing.map((key) => reviewCheckLabels[key] || key).join('、')}。已将对应检查任务填入模型建议；确认后点击“生成候选建议”。该记录尚未批准进入运动规划。`, 'success-box');
    } else {
      showResult(result, '审核记录已保存，七项检查全部通过。当前结构可进入后续规划审核。', 'success-box');
    }
    const task = lastTaskPayload;
    if (task?.structure) updateOverviewTask(task, { ...task.structure, review: { status: approved ? 'approved_for_planning' : 'reviewed_needs_follow_up' } });
  } catch (error) {
    showResult(result, error.message, 'error-box');
  }
});

let lastInferenceTaskId = '';
let lastImportedTaskId = '';
let lastCorrectionCandidate = null;
const pendingModelViewerUrls = new Map();

let threeModulesPromise;
function loadThreeModules() {
  if (!threeModulesPromise) {
    threeModulesPromise = Promise.all([
      import('https://unpkg.com/three@0.170.0/build/three.module.js'),
      import('https://unpkg.com/three@0.170.0/examples/jsm/loaders/GLTFLoader.js'),
      import('https://unpkg.com/three@0.170.0/examples/jsm/controls/OrbitControls.js'),
    ]).then(([THREE, { GLTFLoader }, { OrbitControls }]) => ({ THREE, GLTFLoader, OrbitControls }));
  }
  return threeModulesPromise;
}

for (const [elementId, url] of pendingModelViewerUrls) mountOfficialViewer(elementId, url);
pendingModelViewerUrls.clear();

function mountOfficialViewer(elementId, viewerUrl) {
  let viewer = document.getElementById(elementId);
  if (!viewer) return null;
  if (viewer.tagName !== 'CANVAS') {
    const canvas = document.createElement('canvas');
    canvas.id = elementId;
    canvas.className = 'glb-canvas';
    canvas.setAttribute('aria-label', viewer.alt || viewer.id);
    canvas.dataset.placeholderKey = elementId.startsWith('correction-') ? '' : elementId.startsWith('candidate-') ? 'candidate-parts' : elementId === 'source-animated-preview' ? 'source-animated' : 'source-parts';
    viewer.replaceWith(canvas);
    viewer = canvas;
  }
  const nextUrl = new URL(viewerUrl, window.location.href).href;
  if (viewer.dataset.viewerUrl === nextUrl) return viewer;
  viewer.dataset.viewerUrl = nextUrl;
  viewer.dataset.viewerAnimate = String(elementId.includes('animation') || elementId === 'source-animated-preview');
  viewer.hidden = false;
  const placeholder = viewer.dataset.placeholderKey ? document.querySelector(`[data-placeholder="${viewer.dataset.placeholderKey}"]`) : null;
  if (placeholder) {
    if (!placeholder.dataset.emptyText) placeholder.dataset.emptyText = placeholder.textContent;
    placeholder.textContent = '模型加载中…';
    placeholder.hidden = false;
  }
  loadGlbIntoCanvas(viewer, nextUrl, viewer.dataset.viewerAnimate === 'true');
  return viewer;
}

async function loadGlbIntoCanvas(canvas, url, animate) {
  try {
    const { THREE, GLTFLoader, OrbitControls } = await loadThreeModules();
    if (canvas.dataset.viewerUrl !== url) return;
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.setClearColor(0x20252b, 1);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x20252b);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x50545a, 2.0));
    const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
    keyLight.position.set(3, 5, 7);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xffffff, 1.0);
    fillLight.position.set(-4, 2, -3);
    scene.add(fillLight);
    const camera = new THREE.PerspectiveCamera(35, 1, 0.001, 1000);
    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.screenSpacePanning = true;
    const loader = new GLTFLoader();
    const gltf = await new Promise((resolve, reject) => loader.load(url, resolve, undefined, reject));
    if (canvas.dataset.viewerUrl !== url) {
      renderer.dispose();
      return;
    }
    const model = gltf.scene;
    scene.add(model);
    const box = new THREE.Box3().setFromObject(model);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const maxSize = Math.max(size.x, size.y, size.z, 0.001);
    model.position.sub(center);
    controls.target.set(0, 0, 0);
    camera.position.set(maxSize * 1.5, maxSize * 1.15, maxSize * 1.8);
    camera.near = Math.max(maxSize / 1000, 0.0001);
    camera.far = maxSize * 100;
    camera.updateProjectionMatrix();
    controls.update();
    const placeholder = canvas.dataset.placeholderKey ? document.querySelector(`[data-placeholder="${canvas.dataset.placeholderKey}"]`) : canvas.parentElement.querySelector('.visual-placeholder');
    if (placeholder) placeholder.hidden = true;
    const clock = new THREE.Clock();
    const mixer = animate && gltf.animations.length ? new THREE.AnimationMixer(model) : null;
    if (mixer) mixer.clipAction(gltf.animations[0]).play();
    let frame = 0;
    let resizeObserver;
    const render = () => {
      if (!canvas.isConnected || canvas.dataset.viewerUrl !== url) {
        cancelAnimationFrame(frame);
        resizeObserver?.disconnect();
        renderer.dispose();
        controls.dispose();
        return;
      }
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if (width && height) {
        renderer.setSize(width, height, false);
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
        if (mixer) mixer.update(Math.min(clock.getDelta(), 0.05));
        controls.update();
        renderer.render(scene, camera);
      }
      frame = requestAnimationFrame(render);
    };
    resizeObserver = new ResizeObserver(() => {
      if (!canvas.clientWidth || !canvas.clientHeight) return;
      renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
      camera.aspect = canvas.clientWidth / canvas.clientHeight;
      camera.updateProjectionMatrix();
    });
    resizeObserver.observe(canvas);
    canvas.dataset.viewerLoaded = 'true';
    render();
  } catch (error) {
    console.error('GLB viewer failed to load:', error);
    const placeholder = canvas.dataset.placeholderKey ? document.querySelector(`[data-placeholder="${canvas.dataset.placeholderKey}"]`) : canvas.parentElement.querySelector('.visual-placeholder');
    if (placeholder) {
      placeholder.textContent = '模型加载失败，请检查 GLB 文件或查看器网络连接。';
      placeholder.hidden = false;
    }
  }
}

function setVisualSlot(elementId, placeholderKey, url) {
  let element = document.getElementById(elementId);
  const placeholder = document.querySelector(`[data-placeholder="${placeholderKey}"]`);
  if (!element) return;
  const viewerSlot = elementId === 'source-animated-preview' || elementId === 'source-parts-preview' || elementId === 'candidate-parts-preview';
  if (url && viewerSlot) {
    pendingModelViewerUrls.set(elementId, url);
    element = mountOfficialViewer(elementId, url);
    pendingModelViewerUrls.delete(elementId);
    return;
  }
  if (url) {
    element.hidden = false;
    element.src = url;
    if (placeholder) placeholder.hidden = true;
  } else {
    pendingModelViewerUrls.delete(elementId);
    if (element.tagName === 'CANVAS') {
      element.dataset.viewerUrl = '';
      element.hidden = true;
      const placeholder = document.querySelector(`[data-placeholder="${placeholderKey}"]`);
      if (placeholder) placeholder.textContent = placeholder.dataset.emptyText || placeholder.textContent;
    }
    else element.removeAttribute('src');
    element.hidden = true;
    if (placeholder) placeholder.hidden = false;
  }
}

async function loadInferenceVisuals() {
  const structurePath = $('#suggestion-structure')?.value.trim();
  if (!structurePath) return;
  try {
    const visuals = await getJson('/api/structure-correction/visuals', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ structure_path: structurePath, candidate: null }),
    });
    setVisualSlot('source-animated-preview', 'source-animated', visuals.source_visuals.animated_model_viewer);
    setVisualSlot('source-parts-preview', 'source-parts', visuals.source_visuals.parts_and_axes_viewer);
    setVisualSlot('source-diagnostic-preview', 'source-diagnostic', visuals.source_visuals.segmentation_diagnostic);
  } catch (error) {
    showResult($('#correction-accept-result'), `推理视觉资产暂不可加载：${error.message}`, 'error-box');
  }
}

function formatTaskTime(value) {
  if (!value) return '时间未知';
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? value : date.toLocaleString();
}
function updateOverviewTask(task, structure = null) {
  const taskName = structure?.input?.file_name || structure?.input?.model_fingerprint || task.output_dir.split('/').filter(Boolean).at(-1);
  const review = structure?.review || {};
  const approved = review.status === 'approved_for_planning';
  $('#current-task-name').textContent = taskName || 'Instruct-Particulate 推理';
  $('#current-task-updated').textContent = `最近推理：${formatTaskTime(task.created_at)}`;
  $('#current-structure-status').textContent = approved ? '审核已通过' : review.status === 'candidate' ? '待人工审核' : '结构已导入';
  $('#current-structure-status').className = approved ? 'text-green' : 'text-amber';
  $('#current-structure-detail').textContent = `${structure?.parts?.length ?? '—'} 个部件 · ${structure?.joints?.length ?? '—'} 个关节`;
  $('#current-motion-status').textContent = '未验证';
  $('#current-motion-detail').textContent = approved ? '可开始规划 MotionIntent' : '等待结构审核通过';
  $('#recent-task-title').textContent = '官方 Structure JSON 已生成';
  $('#recent-task-detail').textContent = `${taskName} · ${formatTaskTime(task.created_at)}`;
  $('#recent-task-tag').textContent = '完成';
  $('#recent-task-tag').className = 'tag green-tag';
  $('#recent-review-title').textContent = approved ? '结构人工审核已通过' : '等待结构人工审核';
  $('#recent-review-detail').textContent = approved ? '可进入 MotionIntent 规划' : '7 项检查尚未全部确认';
  $('#safety-pending-tag').textContent = approved ? '1 项待处理' : '2 项待处理';
  $('#safety-review-state').textContent = approved ? '已通过' : '等待';
}
async function pollInferenceCompletion(force = false) {
  const status = $('#auto-import-status');
  if (force && !lastTaskPayload) showResult(status, '正在恢复最近一次推理任务…');
  try {
    const { latest: task } = await getJson('/api/inference/tasks');
    if (!task) {
      if (force) showResult(status, '尚无已完成的推理任务；完成一次 Instruct-Particulate 推理后会自动导入。');
      return;
    }
    lastTaskPayload = task;
    document.dispatchEvent(new Event('ai4d:inference-task-updated'));
    $('#current-task-name').textContent = task.output_dir.split('/').filter(Boolean).at(-1) || 'Instruct-Particulate 推理';
    $('#current-task-updated').textContent = `最近推理：${formatTaskTime(task.created_at)}`;
    $('#current-structure-status').textContent = task.state === 'ready' ? '结构已导入' : task.state === 'error' ? '导入失败' : '处理中';
    $('#current-structure-detail').textContent = task.error || task.structure_path || task.state;
    $('#recent-task-title').textContent = task.state === 'ready' ? '官方 Structure JSON 已生成' : '最近一次官方推理';
    $('#recent-task-detail').textContent = `${$('#current-task-name').textContent} · ${formatTaskTime(task.created_at)}`;
    $('#recent-task-tag').textContent = task.state === 'ready' ? '完成' : task.state;
    $('#recent-task-tag').className = `tag ${task.state === 'ready' ? 'green-tag' : 'amber-tag'}`;
    if (task.state === 'error') {
      if (force) showResult(status, `自动导入失败：${task.error || '未知错误'}\n任务：${task.task_id}`, 'error-box');
      return;
    }
    if (task.state !== 'ready') return;
    if (force || task.task_id !== lastInferenceTaskId) {
      $('#output-dir').value = task.output_dir;
      $('#suggestion-structure').value = task.structure_path;
      $('#structure-path').value = task.structure_path;
      $('#correction-structure-path').value = task.structure_path;
    }
    if (task && (force || task.task_id !== lastInferenceTaskId)) {
      lastInferenceTaskId = task.task_id;
      if (task.state === 'ready') loadInferenceVisuals();
      if (lastImportedTaskId !== task.task_id || force) {
        const structure = task.structure;
        if (!structure) throw new Error('服务未提供可读取的 Structure 摘要');
        lastImportedTaskId = task.task_id;
        updateOverviewTask(task, structure);
        $('#adapter-result').className = 'result-box success-box';
        $('#adapter-result').textContent = JSON.stringify({ structure_path: task.structure_path, parts: structure.parts?.length, joints: structure.joints?.length, review: structure.review }, null, 2);
        showResult(status, `已自动导入推理任务 ${task.task_id}\nStructure JSON：${task.structure_path}\n结构仅作为待审核输入，不会自动批准。`, 'success-box');
      }
    }
  } catch (error) {
    showResult(status, `读取自动导入状态失败：${error.message}`, 'error-box');
    $('#current-structure-status').textContent = '读取失败';
    $('#current-structure-detail').textContent = error.message;
  }
}
pollInferenceCompletion(true);
window.setInterval(() => pollInferenceCompletion(), 2500);
const correctionJobs = new Map();
let selectedCorrectionJob = '';
let correctionPollTimer = null;
const correctionStateLabels = { queued: '排队中', running: '本地修正中', candidate_ready: '本地校验通过 · 待人工选择', needs_manual_review: '已生成 · 需人工复核', stale: '源文件已变化', failed: '生成失败', accepted: '人工已接受', rejected: '人工已拒绝' };

function correctionAsset(jobId, filename) {
  return `/api/correction/jobs/${encodeURIComponent(jobId)}/assets/${encodeURIComponent(filename)}`;
}

async function deleteCorrectionJob(jobId) {
  await getJson(`/api/correction/jobs/${encodeURIComponent(jobId)}`, { method: 'DELETE' });
  correctionJobs.delete(jobId);
  if (selectedCorrectionJob === jobId) selectedCorrectionJob = '';
  await refreshCorrectionJobs();
}

function renderCorrectionJobs() {
  const list = $('#correction-job-list');
  list.replaceChildren();
  const jobs = [...correctionJobs.values()].sort((a, b) => (b.created_at || '').localeCompare(a.created_at || ''));
  if (!jobs.length) {
    const empty = document.createElement('div');
    empty.className = 'result-box muted-box';
    empty.textContent = '尚无批量修正任务。';
    list.append(empty);
  }
  const groups = new Map();
  for (const job of jobs) {
    const key = job.source_dir || job.job_id;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(job);
  }
  const renderJobButton = (job, isCurrent = false) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'correction-job-item';
    button.setAttribute('aria-current', String(job.job_id === selectedCorrectionJob));
    const title = document.createElement('span');
    const strong = document.createElement('strong');
    strong.textContent = isCurrent ? '当前修正结果' : `${correctionStateLabels[job.state] || job.state} · ${job.job_id.slice(0, 10)}`;
    const detail = document.createElement('small');
    const sourceName = (job.source_dir || '').split('/').filter(Boolean).at(-1) || '未知推理目录';
    detail.textContent = `${sourceName} · ${job.created_at || ''}`;
    title.append(strong, document.createElement('br'), detail);
    const badge = document.createElement('span');
    badge.className = `tag ${['candidate_ready', 'accepted'].includes(job.state) ? 'green-tag' : ['failed', 'stale', 'rejected'].includes(job.state) ? 'gray-tag' : 'amber-tag'}`;
    badge.textContent = correctionStateLabels[job.state] || job.state;
    button.append(title, badge);
    button.addEventListener('click', () => { selectedCorrectionJob = job.job_id; renderCorrectionJobs(); renderCorrectionJobDetail(job); });
    return button;
  };
  for (const [sourceDir, attempts] of groups) {
    const usable = attempts.filter((job) => ['queued', 'running', 'candidate_ready', 'needs_manual_review', 'accepted'].includes(job.state));
    const current = usable[0] || attempts[0];
    const group = document.createElement('div');
    group.className = 'correction-source-group';
    group.append(renderJobButton(current, true));
    const history = attempts.filter((job) => job.job_id !== current.job_id);
    if (history.length) {
      const details = document.createElement('details');
      details.className = 'correction-attempt-history';
      const summary = document.createElement('summary');
      summary.textContent = `历史尝试（${history.length}）`;
      details.append(summary);
      for (const attempt of history) {
        const row = document.createElement('div');
        row.className = 'correction-history-row';
        row.append(renderJobButton(attempt));
        if (['candidate_ready', 'needs_manual_review'].includes(attempt.state)) {
          const reject = document.createElement('button');
          reject.type = 'button';
          reject.className = 'secondary correction-history-reject';
          reject.textContent = '拒绝';
          reject.title = '拒绝此历史候选';
          reject.addEventListener('click', async (event) => {
            event.stopPropagation();
            const reviewer = window.prompt('请输入审核人姓名');
            if (!reviewer?.trim()) return;
            if (!window.confirm('拒绝此历史修正候选？拒绝后可删除其隔离产物。')) return;
            await decideCorrectionJob(attempt.job_id, 'reject', reviewer.trim(), '历史候选未采用');
          });
          row.append(reject);
        }
        if (['candidate_ready', 'needs_manual_review', 'stale', 'failed', 'rejected'].includes(attempt.state)) {
          const remove = document.createElement('button');
          remove.type = 'button';
          remove.className = 'secondary correction-history-delete';
          remove.title = '删除此候选及其隔离产物';
          remove.setAttribute('aria-label', `删除历史尝试 ${attempt.job_id}`);
          remove.textContent = '删除候选';
          remove.addEventListener('click', async (event) => {
            event.stopPropagation();
            try {
              await deleteCorrectionJob(attempt.job_id);
            } catch (error) {
              const status = document.createElement('div');
              status.className = 'result-box error-box';
              status.textContent = error.message;
              $('#correction-job-detail').prepend(status);
            }
          });
          row.append(remove);
        }
        details.append(row);
      }
      group.append(details);
    }
    list.append(group);
  }
  const selected = correctionJobs.get(selectedCorrectionJob);
  const state = $('#batch-correction-state');
  state.textContent = selected ? correctionStateLabels[selected.state] || selected.state : jobs.length ? `${jobs.length} 个任务` : '暂无任务';
  state.className = `tag ${selected?.state === 'candidate_ready' || selected?.state === 'accepted' ? 'green-tag' : selected ? 'amber-tag' : 'gray-tag'}`;
  updateMotionStageGate(selected);
}

function updateMotionStageGate(job) {
  const stage = $('#motion-intent-stage');
  if (!stage) return;
  const acceptedJob = [...correctionJobs.values()].find((item) => item.state === 'accepted' && item.result?.accepted_revision?.path);
  const accepted = acceptedJob || (job?.state === 'accepted' && job.result?.accepted_revision?.path ? job : null);
  const input = $('#structure-path');
  const button = $('#validate-motion');
  input.disabled = !accepted;
  button.disabled = !accepted;
  const suggestionKind = $('#suggestion-kind');
  if (suggestionKind) {
    const motionOption = suggestionKind.querySelector('option[value="motion_intent"]');
    if (motionOption) motionOption.disabled = true;
    if (suggestionKind.value === 'motion_intent') suggestionKind.value = 'structure_correction';
  }
  $('#motion-stage-state').textContent = accepted ? '结构修正已接受 · 可继续' : job?.state === 'rejected' ? '候选已拒绝 · 需重新修正' : '等待结构修正审核';
  $('#motion-stage-state').className = `tag ${accepted ? 'green-tag' : 'gray-tag'}`;
  if (accepted) {
    input.value = accepted.result.accepted_revision.path;
    input.title = '此路径指向独立派生修订，不会覆盖官方原始 Structure。';
    stage.classList.remove('stage-locked');
  } else {
    stage.classList.add('stage-locked');
  }
}
updateMotionStageGate(null);

async function renderCorrectionJobDetail(job) {
  const root = $('#correction-job-detail');
  root.replaceChildren();
  const result = job.result;
  if (!result) {
    const status = document.createElement('div');
    status.className = `result-box ${job.state === 'failed' ? 'error-box' : 'muted-box'}`;
    status.textContent = job.error || `${correctionStateLabels[job.state] || job.state}…`;
    root.append(status);
    return;
  }
  const heading = document.createElement('div');
  heading.className = 'panel-title';
  const title = document.createElement('div');
  const h = document.createElement('h3');
  h.textContent = '第 1 步 · 审核 Prompt';
  const small = document.createElement('small');
  small.textContent = `源 Structure SHA-256：${result.source?.structure_sha256 || '未知'} · 审核状态：${result.approval?.status || 'candidate'}`;
  title.append(h, small);
  heading.append(title);
  root.append(heading);

  const promptPanel = document.createElement('details');
  promptPanel.className = 'correction-prompt-panel';
  const promptSummary = document.createElement('summary');
  promptSummary.textContent = '查看人工审核摘要';
  const promptHeading = document.createElement('h4');
  promptHeading.textContent = '人工审核摘要（不是模型 Prompt）';
  const promptBody = document.createElement('pre');
  promptBody.textContent = job.review_summary || result.source?.human_review?.notes || '此任务没有保存审核摘要。';
  const executionNote = document.createElement('small');
  executionNote.className = 'correction-execution-note';
  executionNote.textContent = `执行器：${result.fixer?.name || 'infer-result-fixer'}（本地确定性几何审计/修正；不调用视觉模型 API，不产生模型 API 用量）。任务开始：${job.started_at || job.created_at || '未知'}`;
  promptPanel.append(promptSummary, promptHeading, promptBody, executionNote);
  root.append(promptPanel);

  const artifacts = result.artifacts || {};
  const sourceRun = result.source?.run_dir || job.source_dir || '';
  const runId = sourceRun.split('/').filter(Boolean).at(-1) || '';
  let sourceStructurePath = '';
  if (runId) {
    try {
      const sourceData = await getJson(`/api/correction/source-structure?run_id=${encodeURIComponent(runId)}`);
      sourceStructurePath = sourceData.structure_path;
    } catch (_) {}
  }
  if (selectedCorrectionJob !== job.job_id) return;
  const sourceBase = '/api/official-asset/';
  const visuals = document.createElement('div');
  visuals.className = 'visual-compare';
  const specs = [
    ['原始部件与轴线', 'source-parts', sourceStructurePath ? `${sourceBase}mesh_parts_with_axes.glb?path=${encodeURIComponent(`${sourceRun}/mesh_parts_with_axes.glb`)}` : null, 'model'],
    ['修正部件与轴线', 'candidate-parts', artifacts.annotated_glb ? correctionAsset(job.job_id, artifacts.annotated_glb.filename) : null, 'model'],
    ['修正前后对比图', 'comparison', artifacts.comparison ? correctionAsset(job.job_id, artifacts.comparison.filename) : null, 'image'],
    ['原始动画', 'source-animation', sourceStructurePath ? `${sourceBase}animated_textured.glb?path=${encodeURIComponent(`${sourceRun}/animated_textured.glb`)}` : null, 'model'],
    ['修正后动画', 'candidate-animation', artifacts.animated_glb ? correctionAsset(job.job_id, artifacts.animated_glb.filename) : null, 'model'],
    ['三分之四视角复核图', 'review-image', artifacts.review_image ? correctionAsset(job.job_id, artifacts.review_image.filename) : null, 'image'],
  ];
  for (const [label, key, url, kind] of specs) {
    const figure = document.createElement('figure');
    const caption = document.createElement('figcaption');
    caption.textContent = label;
    const slot = document.createElement('div');
    slot.className = 'visual-slot';
    if (url && kind === 'model') {
      const canvasId = `correction-${job.job_id}-${key}`;
      const existing = document.getElementById(canvasId);
      if (existing?.dataset.viewerUrl) {
        existing.dataset.viewerUrl = '';
        existing.dataset.viewerLoaded = '';
      }
      const canvas = document.createElement('canvas');
      canvas.id = canvasId;
      canvas.className = 'glb-canvas';
      canvas.setAttribute('aria-label', label);
      slot.append(canvas);
    } else if (url) {
      const image = document.createElement('img');
      image.src = url;
      image.alt = label;
      slot.append(image);
    } else {
      const placeholder = document.createElement('div');
      placeholder.className = 'visual-placeholder';
      placeholder.textContent = key.includes('animation') && !artifacts.animated_glb ? '动画资产未生成' : '未生成';
      slot.append(placeholder);
    }
    figure.append(caption, slot);
    visuals.append(figure);
  }
  root.append(visuals);
  if (job.state !== 'accepted' && job.state !== 'rejected') {
    $('#correction-review').hidden = false;
    $('#correction-target-label').textContent = '左列为官方推理基线；正式修正完成后，候选模型与对比图会显示在右侧。';
    for (const [id, key] of [['candidate-animated-preview', 'candidate-animated'], ['candidate-parts-preview', 'candidate-parts'], ['candidate-diagnostic-preview', 'candidate-diagnostic']]) setVisualSlot(id, key, null);
  }
  for (const [label, key, url, kind] of specs) if (url && kind === 'model') mountOfficialViewer(`correction-${job.job_id}-${key}`, url);

  const verification = result.independent_binary_verifier || {};
  const verifyBox = document.createElement('div');
  verifyBox.className = `result-box ${verification.status === 'passed' ? 'success-box' : 'error-box'}`;
  verifyBox.textContent = `独立 GLB 字节验证：${verification.status || '未运行'}\n${verification.error || verification.scope || ''}\n物理正确性证明：${verification.physical_validation || 'not_established'}`;
  root.append(verifyBox);
  const fixSummary = result.fix || {};
  const changedJoints = (fixSummary.joints || []).filter((joint) => joint.pivot_changed || joint.axis_changed);
  const changeBox = document.createElement('div');
  changeBox.className = `result-box ${changedJoints.length ? 'success-box' : 'muted-box'}`;
  changeBox.textContent = changedJoints.length
    ? `实际几何改动：${changedJoints.map((joint) => `${joint.id}：枢轴移动 ${joint.pivot_shift_mm} mm${joint.axis_changed ? '，轴线已重建' : ''}`).join('；')}`
    : '修正器没有改动关节几何；请检查审计报告及人工审核记录。';
  root.append(changeBox);
  const reports = document.createElement('pre');
  const candidatePanel = document.createElement('details');
  candidatePanel.className = 'correction-candidate-panel';
  const candidateSummary = document.createElement('summary');
  candidateSummary.textContent = '查看 Structure 候选 JSON';
  const candidateHeading = document.createElement('h4');
  candidateHeading.textContent = '修正后的 Structure 候选';
  const candidateBody = document.createElement('pre');
  candidateBody.textContent = JSON.stringify(result.candidate, null, 2);
  candidatePanel.append(candidateSummary, candidateHeading, candidateBody);
  root.append(candidatePanel);
  const reportDetails = document.createElement('details');
  const reportSummary = document.createElement('summary');
  reportSummary.textContent = '展开修正审计与验证报告';
  reports.textContent = JSON.stringify({ audit: result.audit, fix: result.fix, independent_binary_verifier: verification, source: result.source, fixer: result.fixer }, null, 2);
  reportDetails.append(reportSummary, reports);
  root.append(reportDetails);
  const detailGroups = root.querySelectorAll('.correction-prompt-panel, .correction-candidate-panel, .correction-job-detail > details');
  detailGroups.forEach((group) => {
    group.open = false;
    group.addEventListener('toggle', () => {
      if (group.open) detailGroups.forEach((other) => { if (other !== group) other.open = false; });
    });
  });

  const approval = result.approval || {};
  if (approval.status !== 'candidate') {
    const decision = document.createElement('div');
    decision.className = 'result-box success-box';
    decision.textContent = `${approval.status === 'accepted' ? '已接受' : '已拒绝'} · ${approval.reviewer || ''} · ${approval.reviewed_at || ''}\n${approval.notes || ''}`;
    root.append(decision);
    if (approval.status === 'rejected') {
      const remove = document.createElement('button');
      remove.className = 'secondary correction-delete-current';
      remove.textContent = '删除此候选历史';
      remove.addEventListener('click', async () => {
        try {
          await getJson(`/api/correction/jobs/${encodeURIComponent(job.job_id)}`, { method: 'DELETE' });
          correctionJobs.delete(job.job_id);
          selectedCorrectionJob = '';
          await refreshCorrectionJobs();
        } catch (error) {
          const status = document.createElement('div');
          status.className = 'result-box error-box';
          status.textContent = error.message;
          root.prepend(status);
        }
      });
      root.append(remove);
    }
    if (result.accepted_revision?.path) {
      const revision = document.createElement('div');
      revision.className = 'result-box';
      revision.textContent = `派生修订结构（原件未覆盖）：${result.accepted_revision.path}`;
      root.append(revision);
      $('#structure-path').value = result.accepted_revision.path;
      $('#motion-stage-state').textContent = '结构修正已接受 · 可继续';
      $('#motion-stage-state').className = 'tag green-tag';
      $('#structure-path').disabled = false;
      $('#validate-motion').disabled = false;
      $('#motion-intent-stage')?.classList.remove('stage-locked');
    }
    return;
  }
  const actions = document.createElement('div');
  actions.className = 'review-actions';
  const decisionHeading = document.createElement('h4');
  decisionHeading.className = 'correction-decision-heading';
  decisionHeading.textContent = '最后一步 · 选择是否采用该修正';
  const reviewerLabel = document.createElement('label');
  reviewerLabel.textContent = '审核人';
  const reviewer = document.createElement('input');
  reviewer.placeholder = '填写审核人姓名';
  reviewer.value = $('#structure-reviewer').value.trim();
  reviewerLabel.append(reviewer);
  const notesLabel = document.createElement('label');
  notesLabel.textContent = '审核备注';
  const notes = document.createElement('textarea');
  notes.rows = 2;
  notes.placeholder = '记录接受或拒绝理由';
  notesLabel.append(notes);
  const canAccept = result.post_build_verification_passed === true && verification.status === 'passed';
  for (const decisionName of ['accept', 'reject']) {
    const button = document.createElement('button');
    button.className = decisionName === 'accept' ? 'primary' : 'secondary';
    button.textContent = decisionName === 'accept' ? '接受为派生结构修订' : '拒绝此候选';
    button.disabled = decisionName === 'accept' && !canAccept;
    button.addEventListener('click', () => decideCorrectionJob(job.job_id, decisionName, reviewer.value, notes.value));
    actions.append(button);
  }
  const remove = document.createElement('button');
  remove.className = 'secondary correction-delete-current';
  remove.textContent = '删除此候选';
  remove.title = '删除候选及其隔离产物';
  remove.addEventListener('click', async () => {
    try {
      await deleteCorrectionJob(job.job_id);
    } catch (error) {
      const status = document.createElement('div');
      status.className = 'result-box error-box';
      status.textContent = error.message;
      root.prepend(status);
    }
  });
  actions.append(remove);
  actions.prepend(decisionHeading, reviewerLabel, notesLabel);
  root.append(actions);
  updateMotionStageGate(job);
}

async function refreshCorrectionJobs() {
  try {
    const data = await getJson('/api/correction/jobs');
    const incomingIds = new Set((data.jobs || []).map((job) => job.job_id));
    for (const jobId of correctionJobs.keys()) if (!incomingIds.has(jobId)) correctionJobs.delete(jobId);
    for (const job of data.jobs || []) correctionJobs.set(job.job_id, job);
    if (selectedCorrectionJob && correctionJobs.has(selectedCorrectionJob)) {
      const selected = await getJson(`/api/correction/jobs/${encodeURIComponent(selectedCorrectionJob)}`);
      correctionJobs.set(selectedCorrectionJob, selected.job);
    } else if (correctionJobs.size) selectedCorrectionJob = [...correctionJobs.values()].sort((a, b) => (b.created_at || '').localeCompare(a.created_at || ''))[0].job_id;
    renderCorrectionJobs();
    const current = correctionJobs.get(selectedCorrectionJob);
    if (current) renderCorrectionJobDetail(current);
    const active = [...correctionJobs.values()].some((job) => ['queued', 'running'].includes(job.state));
    if (active && !correctionPollTimer) correctionPollTimer = window.setInterval(refreshCorrectionJobs, 1800);
    if (!active && correctionPollTimer) { clearInterval(correctionPollTimer); correctionPollTimer = null; }
  } catch (error) {
    const status = document.createElement('div');
    status.className = 'result-box error-box';
    status.textContent = error.message;
    $('#correction-job-detail').replaceChildren(status);
  }
}

async function decideCorrectionJob(jobId, decision, reviewer, notes) {
  try {
    await getJson(`/api/correction/jobs/${encodeURIComponent(jobId)}/${decision}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ reviewer, notes }) });
    await refreshCorrectionJobs();
  } catch (error) {
    const status = document.createElement('div');
    status.className = 'result-box error-box';
    status.textContent = error.message;
    $('#correction-job-detail').prepend(status);
  }
}

$('#create-correction-job').addEventListener('click', async () => {
  const path = $('#correction-structure-path').value.trim() || $('#structure-path').value.trim();
  if (!path) return;
  try {
    const currentJobs = await getJson('/api/correction/jobs');
    for (const job of currentJobs.jobs || []) correctionJobs.set(job.job_id, job);
    const sourceDir = path.slice(0, path.lastIndexOf('/'));
    const running = [...correctionJobs.values()].find((job) => job.source_dir === sourceDir && ['queued', 'running'].includes(job.state));
    if (running) {
      selectedCorrectionJob = running.job_id;
      renderCorrectionJobs();
      renderCorrectionJobDetail(running);
      const status = document.createElement('div');
      status.className = 'result-box muted-box';
      status.textContent = '此官方推理目录的修正任务正在运行，已打开现有任务。';
      $('#correction-job-detail').prepend(status);
      return;
    }
    const pending = [...correctionJobs.values()].find((job) => job.source_dir === sourceDir && ['candidate_ready', 'needs_manual_review'].includes(job.state));
    if (pending && !window.confirm('此官方推理目录已有未完成审核的几何修正候选。仍要基于当前审核记录再运行一次修正并生成新候选吗？现有候选会保留在历史记录中。')) return;
    const data = await getJson('/api/correction/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ structure_path: path }) });
    selectedCorrectionJob = data.job.job_id;
    await refreshCorrectionJobs();
  } catch (error) {
    const status = document.createElement('div');
    status.className = 'result-box error-box';
    status.textContent = error.message;
    $('#correction-job-detail').replaceChildren(status);
  }
});
$('#preview-correction-prompt').addEventListener('click', async () => {
  const path = $('#correction-structure-path').value.trim() || $('#structure-path').value.trim();
  const preview = $('#correction-prompt-preview');
  if (!path) {
    preview.hidden = false;
    preview.textContent = '请先填写官方 structure.json 路径。';
    return;
  }
  try {
    const data = await getJson('/api/correction/jobs', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ structure_path: path, preview: true }),
    });
    preview.hidden = false;
    preview.textContent = data.review_summary;
  } catch (error) {
    preview.hidden = false;
    preview.textContent = error.message;
  }
});
$('#refresh-correction-jobs').addEventListener('click', refreshCorrectionJobs);
refreshCorrectionJobs();

$('#validate-motion').addEventListener('click', async () => {
  const result = $('#motion-result');
  result.textContent = '正在执行 Schema 和关节范围校验…';
  try {
    const data = await getJson('/api/motion/validate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ candidate_path: $('#motion-path').value, structure_path: $('#structure-path').value }) });
    result.className = `result-box ${data.result.status === 'passed' ? 'success-box' : 'error-box'}`;
    result.textContent = JSON.stringify(data.result, null, 2);
  } catch (error) { result.className = 'result-box error-box'; result.textContent = error.message; }
});

function showResult(element, message, state = 'muted-box') {
  element.className = `result-box ${state}`;
  element.textContent = message;
}

$('#save-model-settings').addEventListener('click', async () => {
  const result = $('#settings-result');
  showResult(result, '正在保存到当前服务进程…');
  try {
    const data = await getJson('/api/model/settings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ base_url: $('#api-base-url').value, model: $('#api-model').value, api_key: $('#api-key').value }) });
    $('#api-key').value = '';
    $('#api-key-state').textContent = data.key_saved ? '密钥已在当前服务进程中配置；不会回显。' : '密钥未配置';
    $('#model-config-status').textContent = data.configured ? '已配置' : '信息未填全';
    $('#model-config-status').className = `tag ${data.configured ? 'green-tag' : 'amber-tag'}`;
    $('#model-ready-label').textContent = data.configured ? `模型已配置 · ${data.model}` : '请完成全部连接参数';
    showResult(result, data.configured ? `已配置 ${data.model}。密钥仅保存在当前后端进程内存，重启服务后需重新输入。` : '请填写 URL、模型名和 API Key。', data.configured ? 'success-box' : 'error-box');
  } catch (error) { showResult(result, error.message, 'error-box'); }
});

$('#clear-model-settings').addEventListener('click', async () => {
  const result = $('#settings-result');
  try {
    await getJson('/api/model/settings/clear', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
    $('#api-base-url').value = ''; $('#api-model').value = ''; $('#api-key').value = '';
    $('#api-key-state').textContent = '密钥未配置'; $('#model-config-status').textContent = '未配置'; $('#model-config-status').className = 'tag gray-tag';
    $('#model-ready-label').textContent = '尚未配置模型 API';
    showResult(result, '已清除当前服务进程中的模型设置。', 'success-box');
  } catch (error) { showResult(result, error.message, 'error-box'); }
});

$('#test-model-connection').addEventListener('click', async () => {
  const result = $('#settings-result');
  showResult(result, '正在测试 API 连接…');
  try {
    const data = await getJson('/api/model/test', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
    showResult(result, `${data.message}${data.reply ? `\n模型响应：${data.reply}` : ''}`, 'success-box');
  } catch (error) { showResult(result, error.message, 'error-box'); }
});

$('#request-suggestion').addEventListener('click', async () => {
  const result = $('#suggestion-result');
  showResult(result, '正在请求模型建议；图片（如有）只随本次请求发送…');
  const imageFile = $('#suggestion-image').files[0];
  try {
    let image;
    if (imageFile) {
      if (imageFile.size > 8 * 1024 * 1024) throw new Error('图片不能超过 8 MB');
      const base64 = await new Promise((resolve, reject) => {
        const reader = new FileReader(); reader.onload = () => resolve(String(reader.result).split(',')[1]); reader.onerror = () => reject(new Error('读取图片失败')); reader.readAsDataURL(imageFile);
      });
      image = { media_type: imageFile.type, data: base64 };
    }
    const payload = { kind: $('#suggestion-kind').value, structure_path: $('#suggestion-structure').value, prompt: $('#suggestion-prompt').value, image };
    const data = await getJson('/api/model/suggest', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    const validation = data.validation || {};
    const attachments = (data.vision_attachments || []).map(item => `- ${item.filename}: ${item.description}`).join('\n');
    const summary = `结果：${validation.status === 'passed' ? '格式与范围检查通过' : '检查未通过'}\n审批：${data.approval}（仍为草稿）\n设备就绪：${data.device_ready ? '是' : '否'}\n设备命令：${data.device_command_generated ? '已生成' : '未生成'}\n发送给模型的推理图像：\n${attachments || '- 无自动推理图像'}${validation.errors?.length ? `\n\n问题：\n- ${validation.errors.join('\n- ')}` : ''}\n\n候选 JSON：\n${JSON.stringify(data.candidate, null, 2)}`;
    showResult(result, `模型辅助意见草稿（非正式修正候选，不会创建派生修订）\n\n${summary}`, validation.status === 'passed' ? 'muted-box' : 'error-box');
    lastCorrectionCandidate = null;
    $('#correction-review').hidden = false;
    $('#accept-correction').disabled = validation.status !== 'passed';
    $('#reject-correction').disabled = false;
    for (const [id, key] of [['candidate-animated-preview', 'candidate-animated'], ['candidate-parts-preview', 'candidate-parts'], ['candidate-diagnostic-preview', 'candidate-diagnostic']]) {
      setVisualSlot(id, key, null);
    }
    if (payload.kind === 'structure_correction' && data.candidate?.approval?.status === 'candidate') {
      lastCorrectionCandidate = data.candidate;
      const target = data.candidate.target || {};
      const proposals = data.candidate.proposals || [];
      $('#correction-target-label').textContent = target.joint_id
        ? `${target.joint_id} · ${proposals.map(item => item.field).join(', ') || '模型未提出修正'}`
        : '模型未提出可应用的字段修正';
      $('#correction-diff').textContent = proposals.length
        ? JSON.stringify({
          推理值与候选值: proposals.map(item => ({ field: item.field, inference_value: item.official_value, proposed_value: item.proposed_value, evidence: item.evidence, rationale: item.rationale, uncertainty: item.uncertainty })),
          说明: '候选在人工接受前不会应用；原始推理结果保持不变。',
        }, null, 2)
        : '模型未提出有证据支持的修正。推理侧三项结果仍显示，候选侧三项均标记为“未生成”。';
      $('#correction-review').hidden = false;
      showResult($('#correction-accept-result'), !proposals.length
        ? '没有可应用的修正参数；可填写审核人后拒绝候选，或补充证据重新请求。'
        : validation.status === 'passed'
        ? '候选已就绪。只有填写审核人并点击接受后才会创建独立修订文件。'
        : '候选检查未通过：可查看差异并拒绝，但不能接受应用。', validation.status === 'passed' ? 'muted-box' : 'error-box');
      try {
        const visuals = await getJson('/api/structure-correction/visuals', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ structure_path: payload.structure_path, candidate: data.candidate }),
        });
        setVisualSlot('source-animated-preview', 'source-animated', visuals.source_visuals.animated_model_viewer);
        setVisualSlot('source-parts-preview', 'source-parts', visuals.source_visuals.parts_and_axes_viewer);
        setVisualSlot('source-diagnostic-preview', 'source-diagnostic', visuals.source_visuals.segmentation_diagnostic);
        setVisualSlot('candidate-animated-preview', 'candidate-animated', visuals.candidate_visuals.animated_model_render);
        setVisualSlot('candidate-parts-preview', 'candidate-parts', visuals.candidate_visuals.parts_and_axes_viewer);
        setVisualSlot('candidate-diagnostic-preview', 'candidate-diagnostic', visuals.candidate_visuals.segmentation_diagnostic);
        $('#accept-correction').disabled = validation.status !== 'passed' || !proposals.length || visuals.candidate_status === 'not_generated';
        $('#correction-review').scrollIntoView({ behavior: 'smooth', block: 'center' });
        if (visuals.candidate_status === 'not_generated') {
          showResult($('#correction-accept-result'), '未生成可应用的候选视觉结构。请检查模型建议；若没有有效字段提案，只能拒绝或补充证据后重新生成。', 'error-box');
        }
      } catch (previewError) {
        for (const [id, key] of [['candidate-animated-preview', 'candidate-animated'], ['candidate-parts-preview', 'candidate-parts'], ['candidate-diagnostic-preview', 'candidate-diagnostic']]) {
          setVisualSlot(id, key, null);
        }
        showResult($('#correction-accept-result'), `推理结果仍可对照；候选三项未生成：${previewError.message}`, 'error-box');
      }
    } else if (payload.kind === 'structure_correction') {
      showResult(result, `${summary}\n\n未显示审核面板：模型响应没有包含待审核 candidate。`, 'error-box');
    }
  } catch (error) { showResult(result, error.message, 'error-box'); }
});

$('#accept-correction').addEventListener('click', async () => {
  const reviewer = $('#correction-reviewer').value.trim();
  if (!lastCorrectionCandidate) return showResult($('#correction-accept-result'), '没有可接受的有效结构修正候选。', 'error-box');
  if (!reviewer) return showResult($('#correction-accept-result'), '请先填写审核人姓名。', 'error-box');
  if (!window.confirm('接受该修正并创建独立 Structure 修订文件？原始 structure.json 和官方预测不会被覆盖。')) return;
  const target = $('#correction-accept-result');
  showResult(target, '正在校验候选来源并创建修订文件…');
  try {
    const result = await getJson('/api/structure-correction/accept', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ structure_path: $('#suggestion-structure').value, candidate: lastCorrectionCandidate, reviewer }),
    });
    lastCorrectionCandidate = result.candidate;
    $('#accept-correction').disabled = true;
    $('#reject-correction').disabled = true;
    showResult(target, `已接受候选并创建独立修订：\n${result.revision_path}\n候选审核记录：${result.candidate_path}\n\n原始 structure.json 与 raw_prediction 未修改。修订版几何验证需要重新运行。`, 'success-box');
  } catch (error) {
    showResult(target, error.message, 'error-box');
  }
});

$('#reject-correction').addEventListener('click', async () => {
  const reviewer = $('#correction-reviewer').value.trim();
  if (!lastCorrectionCandidate) return showResult($('#correction-accept-result'), '没有可拒绝的结构修正候选。', 'error-box');
  if (!reviewer) return showResult($('#correction-accept-result'), '请先填写审核人姓名。', 'error-box');
  if (!window.confirm('拒绝此候选并保存审核记录？官方 Structure 不会更改。')) return;
  try {
    const result = await getJson('/api/structure-correction/reject', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ structure_path: $('#suggestion-structure').value, candidate: lastCorrectionCandidate, reviewer }),
    });
    lastCorrectionCandidate = null;
    for (const [id, key] of [['candidate-animated-preview', 'candidate-animated'], ['candidate-parts-preview', 'candidate-parts'], ['candidate-diagnostic-preview', 'candidate-diagnostic']]) {
      setVisualSlot(id, key, null);
    }
    $('#accept-correction').disabled = true;
    $('#reject-correction').disabled = true;
    showResult($('#correction-accept-result'), `候选已拒绝并记录：\n${result.candidate_path}\n官方 Structure 未修改。`, 'success-box');
  } catch (error) {
    showResult($('#correction-accept-result'), error.message, 'error-box');
  }
});

$('#gcode-file').addEventListener('change', async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const text = await file.text();
  const lines = text.split(/\r?\n/);
  $('#gcode-name').textContent = file.name;
  $('#gcode-stats').textContent = `${lines.length.toLocaleString()} 行 · ${(file.size / 1024).toFixed(1)} KB`;
  $('#code-view').innerHTML = lines.slice(0, 5000).map((line, index) => `<div class="code-line"><span>${index + 1}</span><span>${escapeHtml(line)}</span></div>`).join('');
  drawToolpath(lines);
});
function escapeHtml(value) { return value.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;'); }
function drawToolpath(lines) {
  const canvas = $('#gcode-canvas'); const ctx = canvas.getContext('2d'); ctx.clearRect(0, 0, canvas.width, canvas.height);
  const points = []; let x = 0; let y = 0; let minX = 0; let minY = 0; let maxX = 1; let maxY = 1;
  for (const line of lines) { const matchX = line.match(/(?:^|\s)X(-?[\d.]+)/i); const matchY = line.match(/(?:^|\s)Y(-?[\d.]+)/i); if (matchX) x = Number(matchX[1]); if (matchY) y = Number(matchY[1]); if (matchX || matchY) { points.push({ x, y, extrusion: /(?:^|\s)E-?[\d.]+/i.test(line) }); minX = Math.min(minX, x); maxX = Math.max(maxX, x); minY = Math.min(minY, y); maxY = Math.max(maxY, y); } }
  const sx = (canvas.width - 40) / Math.max(maxX - minX, 1); const sy = (canvas.height - 40) / Math.max(maxY - minY, 1); ctx.lineWidth = 1.4; ctx.lineCap = 'round';
  for (let i = 1; i < points.length; i++) { const a = points[i - 1]; const b = points[i]; ctx.strokeStyle = b.extrusion ? '#54d69a' : '#5c8bb7'; ctx.beginPath(); ctx.moveTo(20 + (a.x - minX) * sx, canvas.height - 20 - (a.y - minY) * sy); ctx.lineTo(20 + (b.x - minX) * sx, canvas.height - 20 - (b.y - minY) * sy); ctx.stroke(); }
}

$('#check-printer').addEventListener('click', async () => {
  const status = $('#printer-status');
  status.textContent = '检查中';
  try {
    const data = await getJson('/api/moonraker/status'); const values = data.data?.result?.status || data.data?.result || {};
    $('#nozzle-temp').textContent = `${Number(values.extruder?.temperature || 0).toFixed(1)} °C`; $('#bed-temp').textContent = `${Number(values.heater_bed?.temperature || 0).toFixed(1)} °C`; $('#print-progress').textContent = values.virtual_sdcard?.progress ? `${(values.virtual_sdcard.progress * 100).toFixed(1)}%` : '--';
    status.className = 'tag green-tag'; status.textContent = '已连接'; $('#printer-metric').textContent = '已连接';
  } catch (error) { status.className = 'tag amber-tag'; status.textContent = '连接失败'; $('#printer-metric').textContent = '连接失败'; }
});
