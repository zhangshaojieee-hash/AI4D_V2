import {api, post} from './api.js';
import {state, toast} from './state.js';

const $ = selector => document.querySelector(selector);
const modal = $('#settings-modal');
let apiKeyConfigured = false;

async function loadSettings() {
  try {
    const {settings} = await api('/api/settings');
    $('#settings-api-url').value = settings.llm.api_url || '';
    $('#settings-model-name').value = settings.llm.model_name || '';
    $('#settings-api-key').value = '';
    $('#settings-moonraker-url').value = settings.moonraker.moonraker_url || '';
    $('#settings-fluidd-url').value = settings.moonraker.fluidd_url || '';
    apiKeyConfigured = Boolean(settings.llm.api_key_configured);
    $('#settings-key-state').textContent = apiKeyConfigured ? '已保存 API Key；留空将继续使用已保存密钥。' : '尚未配置 API Key。';
    $('#settings-key-state').dataset.configured = apiKeyConfigured ? 'true' : 'false';
    $('#settings-api-url').dataset.loaded = settings.llm.api_url || '';
    $('#settings-model-name').dataset.loaded = settings.llm.model_name || '';
    $('#settings-key-state').dataset.configured = String(apiKeyConfigured);
    state.moonraker.url = settings.moonraker.moonraker_url || '';
    state.moonraker.fluiddUrl = settings.moonraker.fluidd_url || '';
    const moonInput = $('#mr-url');
    const fluiddInput = $('#fluidd-url');
    if (moonInput) moonInput.value = state.moonraker.url;
    if (fluiddInput) fluiddInput.value = state.moonraker.fluiddUrl;
    document.dispatchEvent(new CustomEvent('ai4d:settings-loaded', {detail: settings}));
  } catch (error) { toast(`读取设置失败：${error.message}`); }
}
function open() { modal.classList.add('open'); modal.setAttribute('aria-hidden', 'false'); }
function close() { modal.classList.remove('open'); modal.setAttribute('aria-hidden', 'true'); }
async function save() {
  const button = $('#settings-save');
  button.disabled = true;
  try {
    const {settings} = await post('/api/settings', {
      llm: {api_url: $('#settings-api-url').value.trim(), model_name: $('#settings-model-name').value.trim(), api_key: $('#settings-api-key').value},
      moonraker: {moonraker_url: $('#settings-moonraker-url').value.trim(), fluidd_url: $('#settings-fluidd-url').value.trim()}
    });
    $('#settings-api-key').value = '';
    apiKeyConfigured = Boolean(settings.llm.api_key_configured);
    $('#settings-key-state').textContent = apiKeyConfigured ? 'API Key 已安全保存。' : '尚未配置 API Key。';
    state.moonraker.url = settings.moonraker.moonraker_url || '';
    state.moonraker.fluiddUrl = settings.moonraker.fluidd_url || '';
    $('#mr-url').value = state.moonraker.url;
    $('#fluidd-url').value = state.moonraker.fluiddUrl;
    document.dispatchEvent(new CustomEvent('ai4d:settings-saved', {detail: settings}));
    close(); toast('工作台设置已保存并生效');
  } catch (error) { toast(`保存设置失败：${error.message}`); }
  finally { button.disabled = false; }
}
export function initSettings() {
  $('#settings-open').addEventListener('click', open);
  $('#settings-close').addEventListener('click', close);
  $('#settings-cancel').addEventListener('click', close);
  modal.addEventListener('click', event => { if (event.target === modal) close(); });
  $('#settings-save').addEventListener('click', save);
  $('#settings-key-toggle').addEventListener('click', () => {
    const input = $('#settings-api-key');
    input.type = input.type === 'password' ? 'text' : 'password';
    $('#settings-key-toggle').setAttribute('aria-label', input.type === 'password' ? '显示 API Key' : '隐藏 API Key');
  });
  loadSettings();
}
