import {api, post} from './api.js';
import {state, getActiveUpstreamArtifact, selectWorkspace, toast} from './state.js';

let scene, camera, renderer, root, controls, segments = [], framePending = false, lineGeometry;
let axisScene,axisCamera,axisRenderer,axisRaycaster,axisHitTargets=[];
let THREE, OrbitControls, viewerLoading=false;
let viewerReady=Promise.resolve();
let visibleSegmentCount=0;
const $ = selector => document.querySelector(selector);

function requestRender() {
	if (!renderer || framePending) return;
	framePending = true;
	requestAnimationFrame(() => { framePending = false; renderer.render(scene, camera); if(axisRenderer){axisCamera.position.copy(camera.position).sub(controls.target).normalize().multiplyScalar(4);axisCamera.up.copy(camera.up);axisCamera.lookAt(0,0,0);axisRenderer.render(axisScene,axisCamera)} });
}
function setView(name) {
	if (!camera || !controls) return;
	const distance = Math.max(camera.position.distanceTo(controls.target), 100);
	const vectors = {top:new THREE.Vector3(0,0,1),front:new THREE.Vector3(0,-1,0),right:new THREE.Vector3(1,0,0),iso:new THREE.Vector3(1,-1,1).normalize()};
	const target = controls.target.clone().addScaledVector(vectors[name],distance), start=camera.position.clone(), started=performance.now(), duration=240;
	const animate=now=>{const t=Math.min(1,(now-started)/duration),eased=1-(1-t)**3;camera.position.lerpVectors(start,target,eased);camera.up.set(0,name==='top'?1:0,name==='top'?0:1);camera.lookAt(controls.target);controls.update();requestRender();if(t<1)requestAnimationFrame(animate)};requestAnimationFrame(animate);
}
function createAxisIndicator(){
	const canvas=$('#gcode-axis-canvas');if(!canvas||axisRenderer)return;
	axisScene=new THREE.Scene();axisCamera=new THREE.PerspectiveCamera(32,1,.1,20);axisCamera.position.set(3,-4,3);
	axisRenderer=new THREE.WebGLRenderer({canvas,alpha:true,antialias:true});axisRenderer.setPixelRatio(Math.min(devicePixelRatio||1,2));axisRenderer.setSize(88,88,false);axisRenderer.setClearColor(0,0);axisRenderer.outputColorSpace=THREE.SRGBColorSpace;axisScene.add(new THREE.AmbientLight(0xffffff,2));
	const specs=[{name:'X',color:0xef4444,direction:new THREE.Vector3(1,0,0)},{name:'Y',color:0x22c55e,direction:new THREE.Vector3(0,1,0)},{name:'Z',color:0x3b82f6,direction:new THREE.Vector3(0,0,1)}];axisHitTargets=[];
	for(const axis of specs)for(const sign of [-1,1]){const direction=axis.direction.clone().multiplyScalar(sign),material=new THREE.MeshBasicMaterial({color:axis.color}),shaft=new THREE.Mesh(new THREE.CylinderGeometry(.035,.035,.68,12),material);shaft.position.copy(direction).multiplyScalar(.38);shaft.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),direction);axisScene.add(shaft);const tip=new THREE.Mesh(new THREE.SphereGeometry(.115,20,16),material);tip.position.copy(direction).multiplyScalar(.82);tip.userData.viewDirection=direction.clone();axisScene.add(tip);axisHitTargets.push(tip);if(sign>0){const labelCanvas=document.createElement('canvas');labelCanvas.width=labelCanvas.height=128;const ctx=labelCanvas.getContext('2d');ctx.fillStyle=`#${axis.color.toString(16).padStart(6,'0')}`;ctx.font='bold 92px sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(axis.name,64,67);const label=new THREE.Sprite(new THREE.SpriteMaterial({map:new THREE.CanvasTexture(labelCanvas),depthTest:false}));label.position.copy(direction).multiplyScalar(1.12);label.scale.set(.42,.42,1);axisScene.add(label)}}
	axisScene.add(new THREE.Mesh(new THREE.SphereGeometry(.09,20,16),new THREE.MeshBasicMaterial({color:0xe2e8f0})));axisRaycaster=new THREE.Raycaster();
	canvas.addEventListener('click',event=>{const rect=canvas.getBoundingClientRect(),pointer=new THREE.Vector2(((event.clientX-rect.left)/rect.width)*2-1,-((event.clientY-rect.top)/rect.height)*2+1);axisRaycaster.setFromCamera(pointer,axisCamera);const hit=axisRaycaster.intersectObjects(axisHitTargets)[0];if(hit)setDirectionView(hit.object.userData.viewDirection)});
}
function setDirectionView(direction){const distance=Math.max(camera.position.distanceTo(controls.target),100),target=controls.target.clone().addScaledVector(direction,distance),start=camera.position.clone(),started=performance.now(),duration=240;const animate=now=>{const t=Math.min(1,(now-started)/duration),eased=1-(1-t)**3;camera.position.lerpVectors(start,target,eased);camera.up.copy(Math.abs(direction.z)>.9?new THREE.Vector3(0,-direction.z,0):new THREE.Vector3(0,0,1));camera.lookAt(controls.target);controls.update();requestRender();if(t<1)requestAnimationFrame(animate)};requestAnimationFrame(animate)}
function initializeViewer() {
	const canvas = $('#workspace-2-canvas');
	if (!canvas || renderer || viewerLoading) return;
	viewerLoading=true;
	viewerReady=Promise.all([import('https://unpkg.com/three@0.170.0/build/three.module.js'),import('https://unpkg.com/three@0.170.0/examples/jsm/controls/OrbitControls.js')]).then(([three,orbit])=>{THREE=three;OrbitControls=orbit.OrbitControls;createViewer(canvas)}).catch(error=>{const status=$('#slice-status');if(status)status.textContent=`G-code 视图加载失败：${error.message}`}).finally(()=>{viewerLoading=false});
}
function createViewer(canvas) {
	scene = new THREE.Scene(); scene.background = new THREE.Color('#101827');
	camera = new THREE.PerspectiveCamera(40,1,.1,5000); camera.up.set(0,0,1); camera.position.set(120,-150,130);
	renderer = new THREE.WebGLRenderer({canvas,antialias:true,alpha:false}); renderer.setPixelRatio(Math.min(devicePixelRatio||1,1.5));
	root = new THREE.Group(); scene.add(root);
	createAxisIndicator();
	controls = new OrbitControls(camera,canvas); controls.enableDamping=false; controls.minPolarAngle=.05; controls.maxPolarAngle=Math.PI-.05; controls.addEventListener('change',requestRender);
	const resize=()=>{const r=canvas.getBoundingClientRect();renderer.setSize(Math.max(1,r.width),Math.max(1,r.height),false);camera.aspect=Math.max(1,r.width)/Math.max(1,r.height);camera.updateProjectionMatrix();requestRender()};
	new ResizeObserver(resize).observe(canvas.parentElement); resize();
}
function updateLayerView() {
	if (!root) return;
	root.clear();
	const maxLayer=Number($('#layer-slider').value)||1, showTravel=$('#show-travel').checked, mode=$('#layer-display-mode')?.value||'cumulative';
	for(const child of [...root.children]){root.remove(child);child.geometry?.dispose();child.material?.dispose()}
	lineGeometry=null;
	const vertices=[], colors=[], travelVertices=[];
	const palette={1:new THREE.Color('#06B6D4'),'-1':new THREE.Color('#F43F5E'),0:new THREE.Color('#cbd5e1'),travel:new THREE.Color('#334155')};
	visibleSegmentCount=0;
	for(const item of segments){if((!item.extrusion&&!showTravel)||(mode==='single'&&item.layer!==maxLayer))continue;if(!item.extrusion){travelVertices.push(...item.start,...item.end);continue}vertices.push(...item.start,...item.end);const color=palette[item.polarity]||palette[0];colors.push(color.r,color.g,color.b,color.r,color.g,color.b)}
	lineGeometry=new THREE.BufferGeometry();lineGeometry.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));lineGeometry.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));lineGeometry.setDrawRange(0,vertices.length/3);
	if(vertices.length)root.add(new THREE.LineSegments(lineGeometry,new THREE.LineBasicMaterial({vertexColors:true,transparent:true,opacity:.92})));
	if(travelVertices.length){const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(travelVertices,3));const lines=new THREE.LineSegments(geometry,new THREE.LineDashedMaterial({color:'#334155',transparent:true,opacity:.65,dashSize:.65,gapSize:.5}));root.add(lines);lines.computeLineDistances()}
	$('#layer-label').textContent=`${maxLayer} / ${$('#layer-slider').max} 层`;requestRender();
}
function loadPreview(preview) {
	segments=preview.layers.flatMap(layer=>layer.segments.map(segment=>({...segment,layer:layer.layer})));
	const max=Math.max(1,preview.statistics.total_layers||1);$('#layer-slider').min='1';$('#layer-slider').max=String(max);$('#layer-slider').value=String(max);$('#gcode-empty').hidden=true;
	updateLayerView();setView('iso');
	const s=preview.statistics;$('#slice-total-layers').textContent=s.total_layers;$('#slice-mag-segments').textContent=s.magnetized_segment_count;$('#slice-plus-length').textContent=`${s.magnetized_length_mm['+Z'].toFixed(1)} mm`;$('#slice-minus-length').textContent=`${s.magnetized_length_mm['-Z'].toFixed(1)} mm`;$('#slice-peak-duty').textContent=`${(s.peak_duty_cycle*100).toFixed(1)}%`;
}
function renderDispatchCard() {
	const result=state.sliceResult,artifact=getActiveUpstreamArtifact(),enabled=Boolean(state.moonraker.deviceControlEnabled);
	const info=$('#dispatch-task-info'),gate=$('#dispatch-gate-state'),upload=$('#dispatch-upload'),print=$('#dispatch-print');
	if(info)info.textContent=result?`${artifact?.title||result.job_id} · ${result.statistics.total_layers} 层 · 安全校验通过`:'尚无通过安全校验的 G-code。';
	if(gate)gate.textContent=enabled?'AI4D_ENABLE_DEVICE_CONTROL=1：设备下发授权已开启，仍需任务安全报告通过。':'设备控制锁定：AI4D_ENABLE_DEVICE_CONTROL=1 未开启；需重启服务后才可下发。';
	if(upload)upload.disabled=!result||!result.safety_report?.passed||!enabled;if(print)print.disabled=!result||!result.safety_report?.passed||!enabled;
}
async function runSlice() {
	const artifact=getActiveUpstreamArtifact();if(!artifact?.ready||!artifact.jobId)return toast('请先在工作区 01 加载或生成模型');
	$('#slice-inject-button').disabled=true;$('#slice-status').textContent='正在运行 PrusaSlicer 并执行磁控安全校验…';
	try {
		const config = {layer_height_mm:Number($('#slice-layer-height').value),nozzle_diameter_mm:Number($('#slice-nozzle').value),bed_center_xy_mm:[Number($('#bed-center-x').value),Number($('#bed-center-y').value)],spatial_offset_mm:Number($('#spatial-offset').value),temporal_offset_ms:Number($('#temporal-offset').value),idex:Boolean($('#slice-idex')?.checked)};
		if (![config.layer_height_mm,config.nozzle_diameter_mm,...config.bed_center_xy_mm,config.spatial_offset_mm,config.temporal_offset_ms].every(Number.isFinite)) throw new Error('切片参数必须为有限数值');
		const result=await post('/api/planar/slice-inject',{job_id:artifact.jobId,...config});
		state.sliceResult=result;state.pendingDispatchJob=artifact.jobId;await viewerReady;if(renderer)loadPreview(result.preview);else $('#slice-status').textContent='切片与磁控注入完成；3D 预览模块暂不可用。';const link=$('#download-gcode');link.href=result.download_url;link.hidden=false;link.download=`${artifact.jobId}.gcode`;
		const report=$('#slice-safety-state');report.textContent=result.safety_report.passed?'通过':'拦截';report.className=`safety-badge ${result.safety_report.passed?'passed':'blocked'}`;$('#slice-status').textContent='切片及磁控 G-code 注入完成';$('#push-to-printer').disabled=!result.safety_report.passed;
		document.dispatchEvent(new CustomEvent('ai4d:slice-complete',{detail:result}));
	} catch(error){$('#slice-status').textContent=error.message;const report=$('#slice-safety-state');if(error.payload?.safety_report){report.textContent='拦截';report.className='safety-badge blocked';const details=error.payload.safety_report.violations?.join('；');if(details)$('#slice-status').textContent=`安全校验拦截：${details}`}toast(`切片失败：${error.message}`)}finally{$('#slice-inject-button').disabled=false}
}
async function dispatch(startPrint) {
	if(!state.sliceResult?.safety_report?.passed)return toast('G-code 尚未通过安全校验');
	const result=await post('/api/moonraker/dispatch',{job_id:state.pendingDispatchJob,start_print:startPrint});$('#dispatch-result').textContent=startPrint?'已上传并请求开始打印':'已上传至 Moonraker';toast($('#dispatch-result').textContent);
}
export function initGcodePlaceholder(){
	const initIfVisible=()=>{if(state.workspace==='2'){initializeViewer();if(renderer)requestRender()}};document.addEventListener('ai4d:workspace',initIfVisible);initIfVisible();$('#slice-inject-button')?.addEventListener('click',runSlice);$('#layer-slider')?.addEventListener('input',updateLayerView);$('#show-travel')?.addEventListener('change',updateLayerView);$('#layer-display-mode')?.addEventListener('change',updateLayerView);
	$('#push-to-printer')?.addEventListener('click',()=>{renderDispatchCard();selectWorkspace('3')});$('#dispatch-upload')?.addEventListener('click',()=>dispatch(false).catch(e=>toast(e.message)));$('#dispatch-print')?.addEventListener('click',()=>{if(confirm('确认将安全校验通过的 G-code 上传并开始打印？'))dispatch(true).catch(e=>toast(e.message))});
	document.querySelectorAll('[data-gcode-view]').forEach(button=>button.addEventListener('click',()=>setView(button.dataset.gcodeView)));
	document.addEventListener('ai4d:workspace',()=>{if(state.workspace==='3')renderDispatchCard()});document.addEventListener('ai4d:slice-complete',()=>renderDispatchCard());
	document.addEventListener('ai4d:artifact',()=>{$('#slice-status').textContent='上游模型已更新，请重新切片。';state.sliceResult=null;$('#download-gcode').hidden=true});
	api('/api/health').then(data=>{state.moonraker.deviceControlEnabled=Boolean(data.device_control_enabled);renderDispatchCard()}).catch(()=>{});
}
