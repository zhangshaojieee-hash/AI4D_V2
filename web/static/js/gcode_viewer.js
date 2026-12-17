import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {api, post} from './api.js';
import {state, getActiveUpstreamArtifact, selectWorkspace, toast} from './state.js';

let scene, camera, renderer, root, controls, segments = [], framePending = false;
const $ = selector => document.querySelector(selector);

function requestRender() {
	if (!renderer || framePending) return;
	framePending = true;
	requestAnimationFrame(() => { framePending = false; renderer.render(scene, camera); });
}
function setView(name) {
	if (!camera || !controls) return;
	const distance = Math.max(camera.position.distanceTo(controls.target), 100);
	const vectors = {top:new THREE.Vector3(0,-.01,1),front:new THREE.Vector3(0,-1,0),right:new THREE.Vector3(1,0,0),iso:new THREE.Vector3(1,-1,1).normalize()};
	camera.position.copy(controls.target).addScaledVector(vectors[name], distance);
	camera.up.set(0,0,1); camera.lookAt(controls.target); controls.update(); requestRender();
}
function initializeViewer() {
	const canvas = $('#workspace-2-canvas');
	if (!canvas || renderer) return;
	scene = new THREE.Scene(); scene.background = new THREE.Color('#101827');
	camera = new THREE.PerspectiveCamera(40,1,.1,5000); camera.up.set(0,0,1); camera.position.set(120,-150,130);
	renderer = new THREE.WebGLRenderer({canvas,antialias:true,alpha:false}); renderer.setPixelRatio(Math.min(devicePixelRatio||1,1.5));
	root = new THREE.Group(); scene.add(root);
	controls = new OrbitControls(camera,canvas); controls.enableDamping=false; controls.minPolarAngle=.05; controls.maxPolarAngle=Math.PI-.05; controls.addEventListener('change',requestRender);
	const resize=()=>{const r=canvas.getBoundingClientRect();renderer.setSize(Math.max(1,r.width),Math.max(1,r.height),false);camera.aspect=Math.max(1,r.width)/Math.max(1,r.height);camera.updateProjectionMatrix();requestRender()};
	new ResizeObserver(resize).observe(canvas.parentElement); resize();
}
function updateLayerView() {
	if (!root) return;
	root.clear();
	const maxLayer=Number($('#layer-slider').value)||1, showTravel=$('#show-travel').checked;
	const vertices=[], colors=[];
	const palette={1:new THREE.Color('#06B6D4'),'-1':new THREE.Color('#F43F5E'),0:new THREE.Color('#cbd5e1'),travel:new THREE.Color('#334155')};
	for(const item of segments){if(item.layer>maxLayer||(!item.extrusion&&!showTravel))continue;vertices.push(...item.start,...item.end);const color=!item.extrusion?palette.travel:palette[item.polarity]||palette[0];colors.push(color.r,color.g,color.b,color.r,color.g,color.b)}
	const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));geometry.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
	root.add(new THREE.LineSegments(geometry,new THREE.LineBasicMaterial({vertexColors:true,transparent:true,opacity:.92})));
	$('#layer-label').textContent=`${Math.min(maxLayer,Number($('#layer-slider').max)||0)} / ${$('#layer-slider').max} 层`;requestRender();
}
function loadPreview(preview) {
	segments=preview.layers.flatMap(layer=>layer.segments.map(segment=>({...segment,layer:layer.layer})));
	const max=Math.max(1,preview.statistics.total_layers||1);$('#layer-slider').min='1';$('#layer-slider').max=String(max);$('#layer-slider').value=String(max);$('#gcode-empty').hidden=true;
	updateLayerView();setView('iso');
	const s=preview.statistics;$('#slice-total-layers').textContent=s.total_layers;$('#slice-mag-segments').textContent=s.magnetized_segment_count;$('#slice-plus-length').textContent=`${s.magnetized_length_mm['+Z'].toFixed(1)} mm`;$('#slice-minus-length').textContent=`${s.magnetized_length_mm['-Z'].toFixed(1)} mm`;$('#slice-peak-duty').textContent=`${(s.peak_duty_cycle*100).toFixed(1)}%`;
}
function renderDispatchCard() {
	const result=state.sliceResult,artifact=getActiveUpstreamArtifact(),enabled=Boolean(state.moonraker.deviceControlEnabled);
	$('#dispatch-task-info').textContent=result?`${artifact?.title||result.job_id} · ${result.statistics.total_layers} 层 · 安全校验通过`:'尚无通过安全校验的 G-code。';
	$('#dispatch-gate-state').textContent=enabled?'设备下发授权已开启，仍需安全校验通过。':'设备控制锁定：设置 AI4D_ENABLE_DEVICE_CONTROL=1 后重启服务。';
	$('#dispatch-upload').disabled=!result||!result.safety_report?.passed||!enabled;$('#dispatch-print').disabled=!result||!result.safety_report?.passed||!enabled;
}
async function runSlice() {
	const artifact=getActiveUpstreamArtifact();if(!artifact?.ready||!artifact.jobId)return toast('请先在工作区 01 加载或生成模型');
	$('#slice-inject-button').disabled=true;$('#slice-status').textContent='正在运行 PrusaSlicer 并执行磁控安全校验…';
	try {
		const config = {layer_height_mm:Number($('#slice-layer-height').value),nozzle_diameter_mm:Number($('#slice-nozzle').value),bed_center_xy_mm:[Number($('#bed-center-x').value),Number($('#bed-center-y').value)],spatial_offset_mm:Number($('#spatial-offset').value),temporal_offset_ms:Number($('#temporal-offset').value)};
		if (![config.layer_height_mm,config.nozzle_diameter_mm,...config.bed_center_xy_mm,config.spatial_offset_mm,config.temporal_offset_ms].every(Number.isFinite)) throw new Error('切片参数必须为有限数值');
		const result=await post('/api/planar/slice-inject',{job_id:artifact.jobId,...config});
		state.sliceResult=result;state.pendingDispatchJob=artifact.jobId;loadPreview(result.preview);const link=$('#download-gcode');link.href=result.download_url;link.hidden=false;link.download=`${artifact.jobId}.gcode`;
		const report=$('#slice-safety-state');report.textContent=result.safety_report.passed?'通过':'拦截';report.className=`safety-badge ${result.safety_report.passed?'passed':'blocked'}`;$('#slice-status').textContent='切片及磁控 G-code 注入完成';$('#push-to-printer').disabled=!result.safety_report.passed;
		document.dispatchEvent(new CustomEvent('ai4d:slice-complete',{detail:result}));
	} catch(error){$('#slice-status').textContent=error.message;toast(`切片失败：${error.message}`)}finally{$('#slice-inject-button').disabled=false}
}
async function dispatch(startPrint) {
	if(!state.sliceResult?.safety_report?.passed)return toast('G-code 尚未通过安全校验');
	const result=await post('/api/moonraker/dispatch',{job_id:state.pendingDispatchJob,start_print:startPrint});$('#dispatch-result').textContent=startPrint?'已上传并请求开始打印':'已上传至 Moonraker';toast($('#dispatch-result').textContent);
}
export function initGcodePlaceholder(){
	initializeViewer();$('#slice-inject-button')?.addEventListener('click',runSlice);$('#layer-slider')?.addEventListener('input',updateLayerView);$('#show-travel')?.addEventListener('change',updateLayerView);
	$('#push-to-printer')?.addEventListener('click',()=>{renderDispatchCard();selectWorkspace('3')});$('#dispatch-upload')?.addEventListener('click',()=>dispatch(false).catch(e=>toast(e.message)));$('#dispatch-print')?.addEventListener('click',()=>{if(confirm('确认将安全校验通过的 G-code 上传并开始打印？'))dispatch(true).catch(e=>toast(e.message))});
	document.querySelectorAll('[data-gcode-view]').forEach(button=>button.addEventListener('click',()=>setView(button.dataset.gcodeView)));
	document.addEventListener('ai4d:workspace',()=>{if(state.workspace==='3')renderDispatchCard()});document.addEventListener('ai4d:slice-complete',()=>renderDispatchCard());
	document.addEventListener('ai4d:artifact',()=>{$('#slice-status').textContent='上游模型已更新，请重新切片。';state.sliceResult=null;$('#download-gcode').hidden=true});
	api('/api/health').then(data=>{state.moonraker.deviceControlEnabled=Boolean(data.device_control_enabled);renderDispatchCard()}).catch(()=>{});
}
