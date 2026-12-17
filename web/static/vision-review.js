(() => {
  const $ = (selector) => document.querySelector(selector);
  const pathInput = $('#vision-review-structure');
  const analyzeButton = $('#analyze-six-views');
  if (!pathInput || !analyzeButton) return;

  let reviewId = null;
  let rendered = false;
  let runName = '';

  async function post(url, payload) {
    const response = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    const data = await response.json();
    if (!response.ok || !data.ok) throw new Error(data.error || `HTTP ${response.status}`);
    return data;
  }
  function state(message, error = false) {
    $('#vision-review-state').textContent = message;
    $('#vision-review-result').className = `result-box ${error ? 'error-box' : 'muted-box'}`;
    $('#vision-review-result').textContent = message;
  }
  pathInput.addEventListener('input', () => {
    rendered = false;
    reviewId = null;
    analyzeButton.disabled = true;
    $('#export-inference-prompt-package').disabled = true;
    $('#vision-review-findings').replaceChildren();
    $('#download-inference-prompt-package').hidden = true;
    state('Structure 路径已变更；请重新生成并审核六视图。');
  });
  function structurePath() {
    const value = pathInput.value.trim();
    if (!value) throw new Error('请填写本次推理的 Structure JSON 路径');
    return value;
  }
  function showViews(views) {
    const grid = $('#vision-review-views');
    grid.replaceChildren();
    for (const item of views) {
      const figure = document.createElement('figure');
      figure.className = 'vision-view-card';
      const caption = document.createElement('figcaption');
      caption.textContent = item.view;
      const image = document.createElement('img');
      image.src = item.url;
      image.alt = `Blender ${item.view} 固定视图`;
      image.loading = 'lazy';
      figure.append(caption, image);
      grid.append(figure);
    }
  }
  function showLegend(parts) {
    const grid = $('#vision-review-views');
    let legend = $('#vision-review-legend');
    if (!legend) {
      legend = document.createElement('div');
      legend.id = 'vision-review-legend';
      legend.className = 'vision-review-legend';
      grid.after(legend);
    }
    legend.replaceChildren();
    for (const part of parts || []) {
      const item = document.createElement('span');
      const swatch = document.createElement('i');
      swatch.style.backgroundColor = `rgba(${part.color.slice(0, 3).map((value) => Math.round(value * 255)).join(',')},1)`;
      const label = document.createElement('span');
      label.textContent = `part ${part.id} · link ${part.official_link_id} · ${part.name}`;
      item.append(swatch, label);
      legend.append(item);
    }
  }
  function showFindings(feedback) {
    const container = $('#vision-review-findings');
    container.replaceChildren();
    const summary = document.createElement('p');
    summary.textContent = feedback.summary || '模型未提供摘要';
    container.append(summary);
    (feedback.findings || []).forEach((finding, index) => {
      const card = document.createElement('article');
      card.className = 'vision-finding';
      const label = document.createElement('label');
      const checkbox = document.createElement('input');
      checkbox.type = 'checkbox';
      checkbox.className = 'vision-finding-select';
      checkbox.value = String(index);
      const heading = document.createElement('strong');
      heading.textContent = `${finding.kind} · ${finding.part_ids.join(', ') || '未关联部件'}${finding.joint_id ? ` · ${finding.joint_id}` : ''}`;
      label.append(checkbox, heading);
      const detail = document.createElement('p');
      detail.textContent = finding.observation;
      const action = document.createElement('textarea');
      action.className = 'vision-action';
      action.dataset.index = String(index);
      action.rows = 2;
      action.value = finding.suggested_action || '';
      action.setAttribute('aria-label', `人工编辑第 ${index + 1} 条建议动作`);
      const evidence = document.createElement('small');
      evidence.textContent = `视图：${finding.views.join(', ') || '未标注'}；置信度：${Number(finding.confidence).toFixed(2)}；建议：${finding.suggested_action}`;
      card.append(label, detail, action, evidence);
      const pointLabel = document.createElement('label');
      pointLabel.textContent = '人工确认点提示（Structure model-local mm；每条 finding 一个点；x,y,z）';
      const pointInput = document.createElement('input');
      pointInput.className = 'vision-point';
      pointInput.dataset.index = String(index);
      pointInput.placeholder = 'x, y, z（留空则不导出点提示）';
      pointInput.inputMode = 'decimal';
      pointLabel.append(pointInput);
      const normalLabel = document.createElement('label');
      normalLabel.textContent = '表面外法向（nx,ny,nz）';
      const normalInput = document.createElement('input');
      normalInput.className = 'vision-normal';
      normalInput.dataset.index = String(index);
      normalInput.placeholder = 'nx, ny, nz';
      normalInput.inputMode = 'decimal';
      normalLabel.append(normalInput);
      const linkLabel = document.createElement('label');
      linkLabel.textContent = '目标 official link ID';
      const linkInput = document.createElement('input');
      linkInput.className = 'vision-link-id';
      linkInput.dataset.index = String(index);
      linkInput.placeholder = '例如 1';
      linkInput.inputMode = 'numeric';
      const suggestedLink = finding.point_prompt?.link_id;
      linkInput.value = suggestedLink === undefined || suggestedLink === null ? '' : String(suggestedLink);
      linkLabel.append(linkInput);
      card.append(pointLabel, normalLabel, linkLabel);
      container.append(card);
    });
    for (const question of feedback.unresolved_questions || []) {
      const item = document.createElement('p');
      item.textContent = `待确认：${question}`;
      container.append(item);
    }
    $('#export-inference-prompt-package').disabled = !(feedback.findings || []).length;
  }

  $('#render-six-views').addEventListener('click', async () => {
    const button = $('#render-six-views');
    button.disabled = true;
    analyzeButton.disabled = true;
    try {
      state('正在用 Blender 生成六个固定视图…');
      const result = await post('/api/vision-review/render', { structure_path: structurePath() });
      button.dataset.renderId = result.render_id;
      runName = pathInput.value.trim().split('/').slice(-2, -1)[0] || '';
      const viewItems = result.views.map((item) => ({ ...item, url: item.url }));
      showViews(viewItems);
      showLegend(result.manifest?.parts || []);
      analyzeButton.dataset.renderedViews = JSON.stringify(viewItems);
      $('#vision-review-findings').replaceChildren();
      $('#export-inference-prompt-package').disabled = true;
      rendered = true;
      analyzeButton.disabled = false;
      state(`六视图已生成 · Structure SHA-256 ${result.structure_sha256}`);
    } catch (error) { state(error.message, true); }
    finally { button.disabled = false; }
  });

  $('#analyze-six-views').addEventListener('click', async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    try {
      if (!rendered || !button.dataset.renderedViews) throw new Error('请先生成并确认六视图');
      state('正在向视觉模型提交六视图…');
      reviewId = null;
      $('#vision-review-findings').replaceChildren();
      $('#export-inference-prompt-package').disabled = true;
      const result = await post('/api/vision-review/analyze', { structure_path: structurePath(), prompt: $('#vision-review-prompt').value });
      if (result.render_id !== $('#render-six-views').dataset.renderId) throw new Error('分析使用的源视图 revision 与当前预览不一致，请重新生成后重试');
      if (!Array.isArray(result.views) || result.views.length !== 6 || result.views.some((view) => !view.url || !view.view)) throw new Error('服务器返回的六视图链接不完整');
      reviewId = result.review_id;
      runName = pathInput.value.trim().split('/').slice(-2, -1)[0] || '';
      showViews(result.views);
      showLegend(result.manifest?.parts || []);
      rendered = true;
      showFindings(result.feedback);
      $('#download-inference-prompt-package').hidden = true;
      state(result.note || '审核候选已保存');
    } catch (error) { state(error.message, true); }
    finally { button.disabled = false; }
  });

  $('#export-inference-prompt-package').addEventListener('click', async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    try {
      if (!rendered || !reviewId) throw new Error('请先生成并完成六视图 AI 审核');
      const selected = [...document.querySelectorAll('.vision-finding-select:checked')].map((item) => Number(item.value));
      if (!selected.length) throw new Error('请至少选择一条人工确认的反馈');
      const edits = selected.map((index) => ({ index, suggested_action: $(`.vision-action[data-index="${index}"]`).value.trim() }));
      if (edits.some((item) => !item.suggested_action)) throw new Error('每条已选反馈都需要填写人工确认的提示动作');
      await post('/api/vision-review/confirm-findings', { structure_path: structurePath(), review_id: reviewId, edits });
      const prompts = selected.flatMap((index) => {
        const point = $(`.vision-point[data-index="${index}"]`).value.trim();
        const normal = $(`.vision-normal[data-index="${index}"]`).value.trim();
        const link = $(`.vision-link-id[data-index="${index}"]`).value.trim();
        if (!point && !normal && !link) return [];
        const vector = (text, name) => {
          const values = text.split(',').map((part) => Number(part.trim()));
          if (values.length !== 3 || values.some((value) => !Number.isFinite(value))) throw new Error(`${name} 必须输入三个逗号分隔的数字`);
          return values;
        };
        if (!point || !normal || !link || !/^\d+$/.test(link)) throw new Error('点提示需要同时填写 link ID、点坐标和表面法向量');
        return [{ finding_index: index, link_id: Number(link), point_model_mm: vector(point, '点坐标'), normal_model: vector(normal, '表面法向量') }];
      });
      if (prompts.length) await post('/api/vision-review/confirm-point-prompts', { structure_path: structurePath(), review_id: reviewId, prompts });
      const result = await post('/api/vision-review/prompt-package', { structure_path: structurePath(), review_id: reviewId, selected_findings: selected });
      const download = $('#download-inference-prompt-package');
      download.href = result.download_url || `/api/vision-review/package/${encodeURIComponent(reviewId)}?run=${encodeURIComponent(runName)}`;
      download.hidden = false;
      download.textContent = '下载审核提示包 ZIP';
      state(`审核提示包 ${reviewId} 已导出。ZIP 包含人工确认 feedback、运动学树、点提示、源 Structure snapshot 及哈希审计；下一轮推理仍需在官方 UI 手动提交。`);
    } catch (error) { state(error.message, true); }
    finally { button.disabled = false; }
  });
})();
