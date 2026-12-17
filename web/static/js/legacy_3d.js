import {state,setUpstreamArtifact,setActiveMode,selectWorkspace} from './state.js';
const $=s=>document.querySelector(s);
let historyLoaded=false,legacyFrameLoaded=false,tasks=[];
const taskMode=task=>task.mode==='planar'||task.metadata?.mode==='planar'?'planar':'legacy_3d';
function chooseTask(task){
  state.selectedHistoryTask=task;
  const mode=taskMode(task);setActiveMode(mode);
  if(mode==='legacy_3d')setUpstreamArtifact(mode,{runId:task.task_id,title:task.metadata?.input_path?.split(/[\\/]/).pop()||task.task_id,structurePath:task.structure_path||null,magFieldPath:task.metadata?.mag_field_path||null,ready:Boolean(task.structure_path)});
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
}
function renderTasks(){
 const host=$('#run-history');if(!host)return;
 const filter=$('#history-mode-filter')?.value||'all';const visible=filter==='all'?tasks:tasks.filter(t=>taskMode(t)===filter);host.replaceChildren();
 if(!visible.length){host.textContent=tasks.length?'没有符合筛选条件的历史任务':'暂无历史任务';return}
 for(const task of visible){const item=document.createElement('article');item.className='history-task';const button=document.createElement('button');button.type='button';button.className='history-task-title';button.textContent=`${taskMode(task)==='planar'?'扁平化 4D':'通用 3D'} · ${task.task_id} · ${task.state}`;button.addEventListener('click',()=>chooseTask(task));item.append(button);host.append(item)}
}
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
 document.addEventListener('ai4d:workspace',event=>{if(String(event.detail)==='4')loadHistory()});
 document.addEventListener('ai4d:mode',event=>{if(event.detail==='legacy_3d')loadLegacy()});
 document.addEventListener('ai4d:history-filter',renderTasks);
 document.addEventListener('ai4d:legacy-refresh',()=>{const frame=$('#legacy-iframe-host iframe');if(frame)frame.src=frame.src;else loadLegacy()});
});
