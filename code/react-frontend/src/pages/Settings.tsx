import React, { useEffect, useState } from 'react';
import { Button, Spin, Switch, message } from 'antd';
import Layout from '../components/Layout';
import { getStatus, getStats, clearCache } from '../api/client';
import type { SystemStatus, SystemStats } from '../types/api';

const STORAGE_KEYS = {
  base_url: 'base_url',
  max_tokens: 'max_tokens',
  temperature: 'temperature',
  top_p: 'top_p',
  enable_react: 'enable_react',
  enable_web_search: 'enable_web_search',
  retrieval_strategy: 'retrieval_strategy',
  web_fallback_min_score: 'web_fallback_min_score',
  web_max_results: 'web_max_results',
};

function loadStored<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    if (raw === null) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function storeValue(key: string, value: unknown) {
  localStorage.setItem(key, JSON.stringify(value));
}

export default function SettingsPage() {
  const [baseUrl, setBaseUrl] = useState(() => loadStored<string>(STORAGE_KEYS.base_url, 'http://localhost:8000'));
  const [maxTokens, setMaxTokens] = useState(() => loadStored<number>(STORAGE_KEYS.max_tokens, 2048));
  const [temperature, setTemperature] = useState(() => loadStored<number>(STORAGE_KEYS.temperature, 0.7));
  const [topP, setTopP] = useState(() => loadStored<number>(STORAGE_KEYS.top_p, 0.9));
  const [enableReact, setEnableReact] = useState(() => loadStored<boolean>(STORAGE_KEYS.enable_react, true));
  const [enableWebSearch, setEnableWebSearch] = useState(() => loadStored<boolean>(STORAGE_KEYS.enable_web_search, true));
  const [retrievalStrategy, setRetrievalStrategy] = useState(() => loadStored<string>(STORAGE_KEYS.retrieval_strategy, 'hybrid'));
  const [webFallbackMinScore, setWebFallbackMinScore] = useState(() => loadStored<number>(STORAGE_KEYS.web_fallback_min_score, 0.6));
  const [webMaxResults, setWebMaxResults] = useState(() => loadStored<number>(STORAGE_KEYS.web_max_results, 5));

  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [stats, setStats] = useState<SystemStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [clearing, setClearing] = useState(false);

  useEffect(() => {
    Promise.all([
      getStatus().then(r => r.data).catch(() => null),
      getStats().then(r => r.data).catch(() => null),
    ]).then(([s, st]) => { setStatus(s); setStats(st); setLoading(false); });
  }, []);

  const saveAll = () => {
    storeValue(STORAGE_KEYS.base_url, baseUrl);
    storeValue(STORAGE_KEYS.max_tokens, maxTokens);
    storeValue(STORAGE_KEYS.temperature, temperature);
    storeValue(STORAGE_KEYS.top_p, topP);
    storeValue(STORAGE_KEYS.enable_react, enableReact);
    storeValue(STORAGE_KEYS.enable_web_search, enableWebSearch);
    storeValue(STORAGE_KEYS.retrieval_strategy, retrievalStrategy);
    storeValue(STORAGE_KEYS.web_fallback_min_score, webFallbackMinScore);
    storeValue(STORAGE_KEYS.web_max_results, webMaxResults);
    message.success('全部参数已保存');
  };

  const handleClearCache = async () => {
    setClearing(true);
    try { await clearCache(); message.success('缓存已清除'); } catch { message.error('清除失败'); }
    setClearing(false);
  };

  return (
    <Layout>
      <div className="page-content">
        <div className="settings-grid">

          {/* Connection */}
          <div className="card">
            <div className="card-title">🔗 连接配置</div>
            <div style={{ marginBottom: 14 }}>
              <div style={{ fontSize: 12, color: 'var(--text3)', marginBottom: 6 }}>后端地址</div>
              <input className="input" style={{ width: '100%', height: 38, padding: '0 14px', fontSize: 14 }} value={baseUrl} onChange={e => setBaseUrl(e.target.value)} placeholder="http://localhost:8000" />
            </div>
            <button className="btn-primary" onClick={saveAll} style={{ padding: '8px 16px', fontSize: 13 }}>💾 保存全部设置</button>
          </div>

          {/* Generation */}
          <div className="card">
            <div className="card-title">🤖 生成参数</div>
            <div style={{ marginBottom: 18 }}>
              <div className="slider-labels">
                <span className="slider-label">Max Tokens</span>
                <span className="slider-value accent">{maxTokens}</span>
              </div>
              <input type="range" min={64} max={4096} step={64} value={maxTokens} onChange={e => setMaxTokens(Number(e.target.value))} style={{ width: '100%', accentColor: 'var(--accent)' }} />
            </div>
            <div style={{ marginBottom: 18 }}>
              <div className="slider-labels">
                <span className="slider-label">Temperature</span>
                <span className="slider-value success">{temperature.toFixed(2)}</span>
              </div>
              <input type="range" min={0} max={2} step={0.05} value={temperature} onChange={e => setTemperature(Number(e.target.value))} style={{ width: '100%', accentColor: 'var(--accent)' }} />
            </div>
            <div style={{ marginBottom: 18 }}>
              <div className="slider-labels">
                <span className="slider-label">Top-P</span>
                <span className="slider-value warning">{topP.toFixed(2)}</span>
              </div>
              <input type="range" min={0} max={1} step={0.05} value={topP} onChange={e => setTopP(Number(e.target.value))} style={{ width: '100%', accentColor: 'var(--accent)' }} />
            </div>
          </div>

          {/* Retrieval & Reasoning */}
          <div className="card">
            <div className="card-title">🔍 检索与推理</div>

            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 16 }}>
              <div>
                <div style={{ fontWeight: 600, fontSize: 13, color: 'var(--text)' }}>ReAct 推理</div>
                <div style={{ fontSize: 11, color: 'var(--text3)' }}>多步推理链提高准确率，但会降低响应速度</div>
              </div>
              <Switch checked={enableReact} onChange={setEnableReact} />
            </div>

            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 16 }}>
              <div>
                <div style={{ fontWeight: 600, fontSize: 13, color: 'var(--text)' }}>联网搜索</div>
                <div style={{ fontSize: 11, color: 'var(--text3)' }}>知识库相关度不足时自动网络补充</div>
              </div>
              <Switch checked={enableWebSearch} onChange={setEnableWebSearch} />
            </div>

            <div style={{ marginBottom: 16 }}>
              <div style={{ fontSize: 12, color: 'var(--text3)', marginBottom: 6 }}>检索策略</div>
              <select
                value={retrievalStrategy}
                onChange={e => setRetrievalStrategy(e.target.value)}
                style={{ width: '100%', height: 38, background: 'var(--bg3)', border: '1px solid var(--border)', borderRadius: 10, color: 'var(--text)', padding: '0 12px', fontSize: 14 }}
              >
                <option value="hybrid">hybrid — 混合检索（推荐）</option>
                <option value="dense">dense — 语义向量</option>
                <option value="sparse">sparse — 关键词 BM25</option>
                <option value="mmr">mmr — 最大边际相关性</option>
              </select>
            </div>

            <div style={{ marginBottom: 18 }}>
              <div className="slider-labels">
                <span className="slider-label">联网触发阈值</span>
                <span className="slider-value" style={{ color: webFallbackMinScore >= 0.7 ? 'var(--error)' : webFallbackMinScore >= 0.5 ? 'var(--warning)' : 'var(--success)' }}>{(webFallbackMinScore * 100).toFixed(0)}%</span>
              </div>
              <input type="range" min={0.1} max={0.9} step={0.05} value={webFallbackMinScore} onChange={e => setWebFallbackMinScore(Number(e.target.value))} style={{ width: '100%', accentColor: 'var(--accent)' }} />
              <div style={{ fontSize: 10, color: 'var(--text3)', marginTop: 2 }}>知识库命中相关度低于此值 → 自动联网</div>
            </div>

            <div style={{ marginBottom: 14 }}>
              <div style={{ fontSize: 12, color: 'var(--text3)', marginBottom: 6 }}>联网最大结果数</div>
              <input type="number" min={1} max={10} value={webMaxResults} onChange={e => setWebMaxResults(Number(e.target.value))} style={{ width: 80, height: 34, background: 'var(--bg3)', border: '1px solid var(--border)', borderRadius: 8, color: 'var(--text)', padding: '0 10px', fontSize: 14 }} />
            </div>
          </div>

          {/* System */}
          <div className="card">
            <div className="card-title">🛠️ 系统操作</div>
            <div style={{ marginBottom: 20 }}>
              <div style={{ fontSize: 14, fontWeight: 600, color: 'var(--text)', marginBottom: 10 }}>🗑️ 清除缓存</div>
              <button className="btn-ghost" onClick={handleClearCache} disabled={clearing} style={{ padding: '8px 16px' }}>
                {clearing ? <Spin size="small" /> : undefined} 执行清除
              </button>
            </div>
            <div>
              <div style={{ fontSize: 14, fontWeight: 600, color: 'var(--text)', marginBottom: 10 }}>ℹ️ 版本信息</div>
              <div style={{ fontSize: 13, color: 'var(--text3)', lineHeight: 2 }}>
                <div>🤖 LLM: <span style={{ color: 'var(--text)' }}>MiniMax API</span></div>
                <div>📊 Embedding: <span style={{ color: 'var(--text)' }}>bge-small-zh-v1.5</span></div>
                <div>👁️ OCR: <span style={{ color: 'var(--text)' }}>Tesseract / PaddleOCR</span></div>
                <div>📦 版本: <span style={{ color: 'var(--accent2)', fontWeight: 700 }}>3.0.0</span></div>
              </div>
            </div>
          </div>

          {/* Diagnostics */}
          <div className="card">
            <div className="card-title">📊 诊断</div>
            {loading ? (
              <div style={{ textAlign: 'center', padding: 24 }}><Spin /></div>
            ) : (
              <>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 10, marginBottom: 16 }}>
                  {[
                    { label: 'LLM', ok: status?.llm_ready },
                    { label: '知识库', ok: status?.kb_ready },
                    { label: 'OCR', ok: status?.ocr_ready },
                  ].map(s => (
                    <div key={s.label} style={{ textAlign: 'center', padding: 14, borderRadius: 12, background: s.ok ? 'rgba(16,185,129,0.1)' : 'rgba(239,68,68,0.1)', border: `1px solid ${s.ok ? 'rgba(16,185,129,0.3)' : 'rgba(239,68,68,0.3)'}` }}>
                      <div style={{ fontSize: 22, marginBottom: 4 }}>{s.ok ? '✅' : '❌'}</div>
                      <div style={{ fontWeight: 600, fontSize: 13, color: 'var(--text)' }}>{s.label}</div>
                    </div>
                  ))}
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 10 }}>
                  <div className="metric-card"><div className="metric-num">{stats?.conversation_count ?? 0}</div><div className="metric-lbl">对话</div></div>
                  <div className="metric-card"><div className="metric-num">{status?.document_count ?? 0}</div><div className="metric-lbl">文档</div></div>
                  <div className="metric-card"><div className="metric-num">{stats?.message_count ?? 0}</div><div className="metric-lbl">消息</div></div>
                </div>
              </>
            )}
          </div>

        </div>
        <div style={{ textAlign: 'center', marginTop: 20 }}>
          <button className="btn-primary" onClick={saveAll} style={{ padding: '10px 32px', fontSize: 14 }}>💾 保存全部设置</button>
        </div>
      </div>
    </Layout>
  );
}
