import {state,setUpstreamArtifact,setActiveMode,selectWorkspace} from './state.js';
const $=s=>document.querySelector(s);
let historyLoaded=false,legacyFrameLoaded=false,tasks=[];
let sliceHistory=[],historyKind='model';
const taskMode=task=>task.mode==='planar'||task.metadata?.mode==='planar'?'planar':'legacy_3d';
function chooseTask(task){
  state.selectedHistoryTask=task;
  $('#slice-history-detail').hidden=true;
  const mode=taskMode(task);setActiveMode(mode);
  if(mode==='legacy_3d')setUpstreamArtifact(mode,{runId:task.task_id,title:task.metadata?.input_path?.split(/[\\/]/).pop()||task.task_id,structurePath:task.structure_path||null,magFieldPath:task.metadata?.mag_field_path||null,ready:Boolean(task.structure_path)});
  $('#slice-history-detail').hidden=true;
  $('#history-detail-title').textContent=task.metadata?.input_path?.split(/[\\/]/).pop()||task.task_id;
  $('#history-detail-metadata').textContent=JSON.stringify(task.metadata||task,null,2);
  $('#history-load-model').disabled=false;
  $('#history-load-slice').disabled=!getArtifactReady(mode);
  $('#legacy-selected-summary').textContent=task.structure_path?`已选任务：${task.task_id} · 结构文件已就绪`:`已选任务：${task.task_id} · 尚无 structure.json，无法送入切片`;
  $('#legacy-send-slice').disabled=!task.structure_path;
  document.dispatchEvent(new Event('ai4d:artifact'));
}
function getArtifactReady(mode){return Boolean(state.upstreamArtifacts[mode]?.ready)}
function showLegacyTask(task){
  const source=`/legacy?task_id=${encodeURIComponent(task.task_id)}`;
  const host=$('#legacy-iframe-host');if(!host)return;
  host.hidden=false;host.style.display='flex';
  let frame=host.querySelector('iframe');
  if(!frame){frame=document.createElement('iframe');frame.title='Instruct-Particulate 通用 3D 导入工作台';frame.style.cssText='width:100%;height:100%;min-height:0;flex:1;border:0';host.replaceChildren(frame)}
  legacyFrameLoaded=true;state.legacyMounted=true;if(frame.src!==new URL(source,location.href).href)frame.src=source;
  if(task.structure_path)setUpstreamArtifact('legacy_3d',{runId:task.task_id,title:task.metadata?.input_path?.split(/[\\/]/).pop()||task.task_id,structurePath:task.structure_path,magFieldPath:task.metadata?.mag_field_path||null,ready:true});
}
function renderTasks(){
 const host=$('#run-history');if(!host)return;
 host.hidden=historyKind!=='model';$('#slice-history-list').hidden=historyKind!=='slice';$('#slice-history-detail').hidden=true;
 const filter=$('#history-mode-filter')?.value||'all';const visible=filter==='all'?tasks:tasks.filter(t=>taskMode(t)===filter);host.replaceChildren();
 if(!visible.length){host.textContent=tasks.length?'没有符合筛选条件的历史任务':'暂无历史任务';return}
 for(const task of visible){const item=document.createElement('article');item.className='history-task';const button=document.createElement('button');button.type='button';button.className='history-task-title';button.textContent=`${taskMode(task)==='planar'?'扁平化 4D':'通用 3D'} · ${task.task_id} · ${task.state}`;button.addEventListener('click',()=>chooseTask(task));item.append(button);host.append(item)}
}
function renderSliceHistory(){const host=$('#slice-history-list');if(!host)return;host.replaceChildren();if(!sliceHistory.length){host.textContent='暂无切片与注入记录';return}for(const record of sliceHistory){const item=document.createElement('article');item.className='history-task';const button=document.createElement('button');button.type='button';button.className='history-task-title';button.textContent=`${record.model_name||record.job_id} · ${new Date(record.created_at).toLocaleString()} · ${record.safety_report?.passed?'安全通过':'已拦截'}`;button.addEventListener('click',()=>showSliceDetail(record));item.append(button);host.append(item)}}
function showSliceDetail(record){state.selectedHistoryTask=null;$('#history-detail-title').textContent=`切片与注入 · ${record.model_name||record.job_id}`;$('#history-detail-metadata').textContent=JSON.stringify({job_id:record.job_id,slice_config:record.slice_config,statistics:record.statistics,safety_report:record.safety_report},null,2);$('#slice-history-detail').hidden=false;$('#history-slice-model').textContent=record.model_name||record.job_id;$('#history-slice-created').textContent=record.created_at?new Date(record.created_at).toLocaleString():'—';$('#history-slice-statistics').textContent=`${record.statistics?.total_layers??'—'} 层 / ${record.statistics?.magnetized_segment_count??'—'} 段`;$('#history-slice-safety').textContent=record.safety_report?.passed?'通过':'拦截';$('#history-load-model').disabled=true;$('#history-load-slice').disabled=false;$('#history-load-slice').onclick=()=>{const design=record.planar_design;if(design)state.planarDesign=design;setUpstreamArtifact('planar',{jobId:record.job_id,title:design?.semantic?.name||record.model_name,footprintMm:design?.print_constraints?.footprint_mm,regionCount:design?.regions?.length||record.statistics?.magnetized_segment_count||0,ready:true});setActiveMode('planar');selectWorkspace('2')};const download=$('#history-download-gcode');download.hidden=!record.download_url;download.href=record.download_url||'#';download.download=`${record.job_id}.gcode`}
async function loadSliceHistory(){const host=$('#slice-history-list');if(!host)return;host.textContent='正在读取切片记录…';try{const response=await fetch('/api/planar/slice-history');if(!response.ok)throw new Error(`HTTP ${response.status}`);const data=await response.json();sliceHistory=data.records||[];renderSliceHistory()}catch(error){host.textContent=`切片记录加载失败：${error.message}`}}
async function loadHistory(force=false){
 const host=$('#run-history');if(!host||historyLoaded&&!force)return;historyLoaded=true;host.textContent='正在读取最近任务…';
 try{const response=await fetch('/api/inference/tasks?include_runs=1');if(!response.ok)throw new Error(`HTTP ${response.status}`);const data=await response.json();if(data.ok===false)throw new Error(data.error||'历史任务请求失败');tasks=Array.isArray(data.tasks)?data.tasks:[];renderTasks()}
 catch(error){historyLoaded=false;host.textContent=`历史任务加载失败：${error.message||'请重试'}`}
}
function loadLegacy(source='/legacy'){
 const host=$('#legacy-iframe-host');if(!host)return;host.hidden=false;host.style.display='flex';
 $('#load-legacy-workbench')?.remove();
 if(!legacyFrameLoaded){legacyFrameLoaded=true;const frame=document.createElement('iframe');frame.src=source;frame.title='Instruct-Particulate 通用 3D 导入工作台';frame.style.cssText='width:100%;height:100%;min-height:0;flex:1;border:0';host.replaceChildren(frame);state.legacyMounted=true}
}
document.addEventListener('DOMContentLoaded',()=>{
 $('#load-legacy-workbench')?.addEventListener('click',()=>loadLegacy());
 $('#legacy-model-refresh')?.addEventListener('click',()=>{const frame=$('#legacy-iframe-host iframe');if(frame)frame.src=frame.src;else loadLegacy()});
 $('#legacy-send-slice')?.addEventListener('click',()=>{if(getArtifactReady('legacy_3d')){setActiveMode('legacy_3d');selectWorkspace('2')}});
 $('#history-load-model')?.addEventListener('click',()=>{const task=state.selectedHistoryTask;if(task){setActiveMode(taskMode(task));if(taskMode(task)==='legacy_3d')showLegacyTask(task);selectWorkspace('1')}});
 $('#history-load-slice')?.addEventListener('click',()=>{const task=state.selectedHistoryTask;if(task){chooseTask(task);selectWorkspace('2')}});
 document.querySelectorAll('[data-history-kind]').forEach(button=>button.addEventListener('click',()=>{historyKind=button.dataset.historyKind;document.querySelectorAll('[data-history-kind]').forEach(item=>item.classList.toggle('active',item===button));if(historyKind==='slice')loadSliceHistory();else renderTasks()}));
 document.addEventListener('ai4d:slice-complete',loadSliceHistory);
 document.addEventListener('ai4d:workspace',event=>{if(String(event.detail)==='4')loadHistory()});
 document.addEventListener('ai4d:mode',event=>{if(event.detail==='legacy_3d')loadLegacy()});
 document.addEventListener('ai4d:history-filter',()=>{if(historyKind==='model')renderTasks()});
 document.addEventListener('ai4d:legacy-refresh',()=>{const frame=$('#legacy-iframe-host iframe');if(frame)frame.src=frame.src;else loadLegacy()});
});
