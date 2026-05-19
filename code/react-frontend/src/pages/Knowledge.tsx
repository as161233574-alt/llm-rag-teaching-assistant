import React, { useCallback, useEffect, useState } from 'react';
import { Button, Spin, message } from 'antd';
import { UploadOutlined, ReloadOutlined, SearchOutlined, DeleteOutlined, LikeOutlined, DislikeOutlined } from '@ant-design/icons';
import Layout from '../components/Layout';
import { getDocuments, deleteDocument, rebuildIndex, searchKnowledge, submitFeedback, uploadDocuments } from '../api/client';
import type { Document, SearchResult } from '../types/api';

const statusBadge: Record<string, { label: string; cls: string }> = {
  ready: { label: '已就绪', cls: 'badge badge-green' },
  processing: { label: '处理中', cls: 'badge badge-yellow' },
  error: { label: '出错', cls: 'badge badge-red' },
  pending: { label: '等待中', cls: 'badge' },
};

const typeIcon: Record<string, string> = {
  pdf: '📄', txt: '📝', md: '📋', image: '🖼️', web_summary: '🌐',
};

export default function KnowledgePage() {
  const [docs, setDocs] = useState<Document[]>([]);
  const [loading, setLoading] = useState(true);
  const [rebuilding, setRebuilding] = useState(false);
  const [uploading, setUploading] = useState(false);

  const [searchQuery, setSearchQuery] = useState('');
  const [searchStrategy, setSearchStrategy] = useState('hybrid');
  const [searchResults, setSearchResults] = useState<SearchResult[]>([]);
  const [searching, setSearching] = useState(false);

  const loadDocs = useCallback(() => {
    setLoading(true);
    getDocuments().then(r => setDocs(r.data ?? [])).catch(() => setDocs([])).finally(() => setLoading(false));
  }, []);

  useEffect(() => { loadDocs(); }, [loadDocs]);

  const handleDelete = async (id: string) => {
    try {
      await deleteDocument(id);
      message.success('删除成功');
      loadDocs();
    } catch { message.error('删除失败'); }
  };

  const handleRebuild = async () => {
    setRebuilding(true);
    try {
      await rebuildIndex();
      message.success('索引重建成功');
      loadDocs();
    } catch { message.error('重建失败'); }
    setRebuilding(false);
  };

  const handleUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    try {
      await uploadDocuments(Array.from(files));
      message.success(`上传成功`);
      loadDocs();
    } catch { message.error('上传失败'); }
    setUploading(false);
  };

  const handleSearch = async () => {
    if (!searchQuery.trim()) return;
    setSearching(true);
    try {
      const r = await searchKnowledge({ query: searchQuery, top_k: 5, strategy: searchStrategy });
      setSearchResults(r.data.results ?? []);
    } catch { message.error('检索失败'); setSearchResults([]); }
    setSearching(false);
  };

  const docsReady = docs.filter(d => d.status === 'ready').length;
  const total = docs.length;

  return (
    <Layout>
      <div className="page-content">
        {/* Metrics — 3-column asymmetric, no filler stat */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1.5fr', gap: 14, marginBottom: 24 }}>
          <div className="metric-card"><div className="metric-num">{total}</div><div className="metric-lbl">📄 文档总数</div></div>
          <div className="metric-card"><div className="metric-num" style={{ color: 'var(--success)' }}>{docsReady}</div><div className="metric-lbl">✅ 已就绪</div></div>
          <div className="metric-card" style={{ textAlign: 'left', padding: '18px 20px' }}>
            <div className="metric-num" style={{ fontSize: 14, color: 'var(--text2)', fontWeight: 500, marginBottom: 4 }}>
              {docs.length > 0 ? '最近更新' : '暂无文档'}
            </div>
            <div style={{ fontSize: 12, color: 'var(--text3)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {docs.find(d => d.status === 'ready')?.title || '—'}
            </div>
          </div>
        </div>

        {/* Toolbar */}
        <div className="card">
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
            <Button icon={<UploadOutlined />} onClick={() => { const f = document.createElement('input'); f.type = 'file'; f.multiple = true; f.accept = '.pdf,.txt,.md,.png,.jpg,.jpeg,.bmp,.webp'; f.onchange = () => f.files && handleUpload(f.files); f.click(); }} loading={uploading}>上传文档</Button>
            <Button icon={<ReloadOutlined />} onClick={handleRebuild} loading={rebuilding}>重建索引</Button>
            <Button onClick={loadDocs}>刷新列表</Button>
          </div>
        </div>

        {/* Document Grid */}
        {loading ? (
          <div style={{ textAlign: 'center', padding: 40 }}><Spin size="large" /></div>
        ) : docs.length === 0 ? (
          <div className="card" style={{ textAlign: 'center', padding: 48, color: 'var(--text3)' }}>知识库为空，请上传文档</div>
        ) : (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12 }}>
            {docs.map(doc => (
              <div key={doc.id} className="doc-card" style={doc.status === 'error' ? { borderLeft: '3px solid var(--error)', opacity: 0.75 } : undefined}>
                <div className="doc-icon">{typeIcon[doc.source_type] || '📁'}</div>
                <div className="doc-info">
                  <div className="doc-title">{doc.title || '（无标题）'}</div>
                  <div className="doc-meta">
                    <span className={statusBadge[doc.status]?.cls || 'badge'}>{statusBadge[doc.status]?.label || doc.status}</span>
                    <span style={{ fontSize: 11, color: 'var(--text3)' }}>{doc.source_type}</span>
                  </div>
                </div>
                <button onClick={() => handleDelete(doc.id)} style={{ background: 'none', border: 'none', color: 'var(--error)', cursor: 'pointer', padding: 4 }}><DeleteOutlined /></button>
              </div>
            ))}
          </div>
        )}

        {/* Search */}
        <div className="card" style={{ marginTop: 20 }}>
          <div className="card-title">🔍 检索测试</div>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
            <input
              className="input"
              style={{ flex: 1, minWidth: 200, height: 38, padding: '0 14px', fontSize: 14 }}
              placeholder="输入检索问题…"
              value={searchQuery}
              onChange={e => setSearchQuery(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && handleSearch()}
            />
            <select
              value={searchStrategy}
              onChange={e => setSearchStrategy(e.target.value)}
              style={{ height: 38, background: 'var(--bg3)', border: '1px solid var(--border)', borderRadius: 10, color: 'var(--text)', padding: '0 12px', fontSize: 14 }}
            >
              {['hybrid', 'dense', 'sparse', 'mmr'].map(s => <option key={s} value={s}>{s}</option>)}
            </select>
            <button className="btn-primary" onClick={handleSearch} disabled={searching} style={{ height: 38, padding: '0 20px', display: 'flex', alignItems: 'center', gap: 6 }}>
              {searching ? <Spin size="small" /> : <SearchOutlined />} 搜索
            </button>
          </div>

          {searchResults.length > 0 && (
            <div style={{ marginTop: 16 }}>
              <div style={{ fontSize: 13, color: 'var(--text3)', marginBottom: 12 }}>共 {searchResults.length} 条结果</div>
              {searchResults.map((r, i) => {
                const chunkId = r.id || r.chunk_id || String(i);
                return (
                  <div key={chunkId} style={{ background: 'var(--bg3)', border: '1px solid var(--border)', borderLeft: '3px solid var(--accent)', borderRadius: 10, padding: 14, marginBottom: 10 }}>
                    <div style={{ fontWeight: 600, color: 'var(--text)', fontSize: 13, marginBottom: 6 }}>
                      [{i + 1}] {r.title || r.source || '片段'}
                      {r.score != null && <span style={{ color: 'var(--accent2)', fontWeight: 400, marginLeft: 8, fontSize: 12 }}>相关度 {(parseFloat(String(r.score)) * 100).toFixed(1)}%</span>}
                    </div>
                    <div style={{ fontSize: 13, color: 'var(--text3)', lineHeight: 1.6 }}>{r.snippet || r.content || r.text || ''}</div>
                    <div style={{ display: 'flex', gap: 8, marginTop: 8 }}>
                      <button className="btn-ghost" onClick={() => submitFeedback(chunkId, true).catch(() => message.error('反馈失败'))} style={{ padding: '4px 10px', fontSize: 12, display: 'flex', alignItems: 'center', gap: 4 }}><LikeOutlined /> 有用</button>
                      <button className="btn-ghost" onClick={() => submitFeedback(chunkId, false).catch(() => message.error('反馈失败'))} style={{ padding: '4px 10px', fontSize: 12, display: 'flex', alignItems: 'center', gap: 4 }}><DislikeOutlined /> 无用</button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </Layout>
  );
}
