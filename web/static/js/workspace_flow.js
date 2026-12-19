import {state,selectWorkspace,setActiveMode,getActiveUpstreamArtifact} from './state.js';

const $=s=>document.querySelector(s);
const modeNames={planar:'扁平化仿生 4D',legacy_3d:'通用 3D 导入'};
function updateSourceCard(){
  const card=$('#upstream-source-card'),artifact=getActiveUpstreamArtifact(),button=$('#continue-slicing');
  if(!card)return;
  card.classList.toggle('ready',Boolean(artifact?.ready));
  card.innerHTML=artifact?.ready
    ? `<strong>当前输入来源</strong><span>来源：${modeNames[artifact.mode]} · ${artifact.title||artifact.runId||artifact.jobId}</span><small>${artifact.footprintMm?`尺寸 ${artifact.footprintMm.join(' × ')} mm · `:''}${artifact.regionCount?`${artifact.regionCount} 个区域`:''}</small>`
    : `<strong>当前输入来源</strong><span>来源：${modeNames[state.activeMode]}</span><small>${state.activeMode==='planar'?'请先在 01 生成并确认扁平化模型。':'请在 01 加载通用 3D 任务并选择包含结构文件的历史记录。'}</small>`;
  if(button)button.disabled=!artifact?.ready;
  const height=$('#slice-layer-height'),nozzle=$('#slice-nozzle'),bedX=$('#bed-center-x'),bedY=$('#bed-center-y');
  const print=state.planarDesign?.print_constraints;
  if(artifact?.mode==='planar'&&print){if(height)height.value=print.layer_height_mm;if(nozzle)nozzle.value=print.nozzle_mm;if(bedX)bedX.value=print.bed_center_xy_mm?.[0]??150;if(bedY)bedY.value=print.bed_center_xy_mm?.[1]??150}
  if(card){const strong=document.createElement('strong'),name=document.createElement('span'),detail=document.createElement('small');strong.textContent='当前输入来源';name.textContent=artifact?.ready?`来源：${modeNames[artifact.mode]} · ${artifact.title||artifact.runId||artifact.jobId}`:`来源：${modeNames[state.activeMode]}`;detail.textContent=artifact?.ready?`${artifact.footprintMm?`尺寸 ${artifact.footprintMm.join(' × ')} mm · `:''}${artifact.regionCount?`${artifact.regionCount} 个区域`:''}`:state.activeMode==='planar'?'请先在 01 生成并确认扁平化模型。':'请在 01 加载通用 3D 模型。';card.replaceChildren(strong,name,detail)}
}
function setModeView(){
  document.querySelectorAll('[data-mode]').forEach(b=>b.classList.toggle('active',b.dataset.mode===(state.activeMode==='planar'?'bio':'general')));
  $('#planar-model-view')?.toggleAttribute('hidden',state.activeMode!=='planar');
  $('#legacy-model-view')?.toggleAttribute('hidden',state.activeMode!=='legacy_3d');
  updateSourceCard();
}
function buildViews(){
  const workspace=$('#workspace-1');if(!workspace||$('#planar-model-view'))return;
  const planar=document.createElement('div');planar.id='planar-model-view';planar.className='model-mode-view';
  while(workspace.firstChild)planar.append(workspace.firstChild);
  workspace.append(planar);
  const legacy=document.createElement('section');legacy.id='legacy-model-view';legacy.className='model-mode-view legacy-model-view';legacy.hidden=true;
  legacy.innerHTML='<div id="legacy-iframe-host" class="legacy-iframe-host" hidden></div><button class="glass-button primary-action" id="load-legacy-workbench">加载通用 3D 导入工作台</button><div class="legacy-model-toolbar"><strong>通用 3D 模型工作台</strong><span class="spacer"></span><button class="glass-button" id="legacy-model-refresh">刷新</button><a class="glass-button" href="/legacy" target="_blank" rel="noopener">新窗口打开 /legacy ↗</a></div><div class="legacy-transfer"><span id="legacy-selected-summary">选择一条通用 3D 历史任务后可送入切片工作区。</span><button class="glass-button primary-action" id="legacy-send-slice" disabled>将当前 3D 任务送入 02 切片 →</button></div>';
  workspace.append(legacy);
  const oldShell=$('#legacy-shell');
  const history=document.createElement('section');history.className='history-workspace';history.innerHTML='<aside class="history-list-panel glass-panel"><div class="eyebrow">RUN HISTORY</div><h2>历史任务</h2><label>任务类型<select id="history-mode-filter"><option value="all">全部类型</option><option value="planar">扁平化 4D</option><option value="legacy_3d">通用 3D 导入</option></select></label><div id="run-history" aria-live="polite">正在读取最近任务…</div></aside><section class="history-detail-panel glass-panel"><div class="eyebrow">TASK DETAILS</div><h2 id="history-detail-title">选择一条历史任务</h2><pre id="history-detail-metadata">历史任务元数据将在此显示。</pre><div class="history-detail-actions"><button id="history-load-model" class="glass-button" disabled>载入 01 模型工作台</button><button id="history-load-slice" class="glass-button primary-action" disabled>载入 02 切片与磁控仿真</button></div></section></section>';
  if(oldShell)oldShell.replaceWith(history);
}
function ensureCard(){
  const first=$('#workspace-2 .workspace-placeholder>.placeholder-column');
  if(first&&!$('#upstream-source-card')){const card=document.createElement('div');card.id='upstream-source-card';card.className='upstream-source-card';card.setAttribute('role','status');first.prepend(card)}
}
export function initWorkspaceFlow(){
  buildViews();ensureCard();
  const names=['01 模型工作台','02 切片与磁控仿真','03 打印机与 Fluidd','04 历史任务'];
  document.querySelectorAll('[data-workspace-tab]').forEach((b,i)=>b.textContent=names[i]||b.textContent);
  document.querySelectorAll('[data-mode]').forEach(b=>b.addEventListener('click',()=>setActiveMode(b.dataset.mode==='general'?'legacy_3d':'planar')));
  document.addEventListener('ai4d:mode',setModeView);
  document.addEventListener('ai4d:artifact',updateSourceCard);
  $('#continue-slicing')?.addEventListener('click',()=>{if(getActiveUpstreamArtifact()?.ready)selectWorkspace('2')});
  $('#legacy-send-slice')?.addEventListener('click',()=>{if(getActiveUpstreamArtifact()?.ready)selectWorkspace('2')});
  $('#legacy-model-refresh')?.addEventListener('click',()=>document.dispatchEvent(new Event('ai4d:legacy-refresh')));
  $('#history-mode-filter')?.addEventListener('change',()=>document.dispatchEvent(new Event('ai4d:history-filter')));
  $('#history-load-model')?.addEventListener('click',()=>{const a=getActiveUpstreamArtifact();if(a?.ready)selectWorkspace('1')});
  $('#history-load-slice')?.addEventListener('click',()=>{const a=getActiveUpstreamArtifact();if(a?.ready)selectWorkspace('2')});
  setModeView();
}
