import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { getStatus, getStats, getConversations } from '../api/client';
import type { SystemStatus, SystemStats, Conversation } from '../types/api';
import Layout from '../components/Layout';

const features = [
  { icon: '📚', title: 'RAG 知识库检索', desc: '支持 hybrid/dense/sparse/MMR 多种检索策略，精匹配知识库内容', color: '#6366f1' },
  { icon: '🌐', title: '联网搜索补充', desc: '本地检索不足时自动触发 DuckDuckGo 联网搜索补充答案', color: '#10b981' },
  { icon: '🧠', title: 'ReAct 推理', desc: '多步骤推理链，逐步分析问题并验证结果，提高回答准确性', color: '#f59e0b' },
  { icon: '🖼️', title: '图片 OCR', desc: '支持上传图片，自动识别图片中的文字内容进行问答', color: '#ec4899' },
  { icon: '⚡', title: '流式输出', desc: '实时流式返回，字数计数器同步更新，所见即所得', color: '#06b6d4' },
  { icon: '💾', title: '配置持久化', desc: '生成参数自动保存，跨会话保持你的偏好设置', color: '#8b5cf6' },
];

export default function HomePage() {
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [stats, setStats] = useState<SystemStats | null>(null);
  const [convs, setConvs] = useState<Conversation[]>([]);

  useEffect(() => {
    Promise.all([
      getStatus().then(r => r.data).catch(() => null),
      getStats().then(r => r.data).catch(() => null),
      getConversations().then(r => r.data ?? []).catch(() => []),
    ]).then(([s, st, c]) => {
      setStatus(s);
      setStats(st);
      setConvs(c);
    });
  }, []);

  const allOk = !!(status?.llm_ready && status?.kb_ready && status?.ocr_ready);

  return (
    <Layout>
      <div className="page-content">
        {/* Status Banner */}
        {allOk ? (
          <div className="status-banner ok">
            <span className="status-banner-icon">✅</span>
            <div>
              <div className="status-banner-title">后端服务已就绪</div>
              <div className="status-banner-sub">
                LLM ●{status?.llm_ready ? ' MiniMax API' : ''} &nbsp;|&nbsp;
                知识库 ● {status?.document_count ?? 0} 文档 &nbsp;|&nbsp;
                对话 ● {stats?.conversation_count ?? 0} 条
              </div>
            </div>
          </div>
        ) : (
          <div className="status-banner warn">
            <span className="status-banner-icon">⚠️</span>
            <div>
              <div className="status-banner-title">后端服务未就绪</div>
              <div className="status-banner-sub">请确认后端已启动并运行在 http://localhost:8000</div>
            </div>
          </div>
        )}

        {/* Hero */}
        <div className="hero">
          <span className="hero-icon">🎓</span>
          <h1 className="hero-title">智能体助教</h1>
          <p className="hero-sub">
            基于 MiniMax 大语言模型 + RAG 知识库检索的智能问答系统<br />
            支持联网搜索补充、ReAct 推理、多策略检索
          </p>
          <div className="hero-btns">
            <Link to="/chat" className="hero-btn-primary">💬 开始对话</Link>
            <Link to="/knowledge" className="hero-btn-ghost">📚 管理知识库</Link>
          </div>
        </div>

        {/* Features — asymmetric editorial layout */}
        <div style={{ margin: '20px 0 40px' }}>
          {/* Lead feature — full width */}
          <div className="feature-card" style={{ marginBottom: 12, display: 'flex', alignItems: 'center', gap: 20, padding: '24px 26px' }}>
            <div style={{ width: 52, height: 52, borderRadius: 14, background: 'rgba(99,102,241,0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 26, flexShrink: 0 }}>
              📚
            </div>
            <div style={{ flex: 1 }}>
              <div className="feature-title" style={{ fontSize: 17, marginBottom: 6 }}>RAG 知识库检索</div>
              <div className="feature-desc" style={{ fontSize: 14, lineHeight: 1.8 }}>支持 hybrid / dense / sparse / MMR 多种检索策略，精匹配知识库内容</div>
            </div>
            <Link to="/knowledge" className="btn-primary" style={{ padding: '8px 20px', fontSize: 13, flexShrink: 0 }}>管理知识库 →</Link>
          </div>
          {/* Remaining features — 3-column grid */}
          <div className="features-grid">
            {features.slice(1).map(f => (
              <div key={f.title} className="feature-card">
                <div style={{ width: 40, height: 40, borderRadius: 10, background: f.color + '22', display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 20, marginBottom: 10 }}>
                  {f.icon}
                </div>
                <div className="feature-title">{f.title}</div>
                <div className="feature-desc">{f.desc}</div>
              </div>
            ))}
          </div>
        </div>

        {/* Recent Conversations */}
        {convs.length > 0 && (
          <div>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 16 }}>
              <h2 style={{ fontSize: 16, fontWeight: 600, color: 'var(--text)' }}>🕒 最近对话</h2>
              <Link to="/chat" style={{ color: 'var(--text3)', fontSize: 13 }}>查看全部 →</Link>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: convs.length === 1 ? '1fr' : convs.length === 2 ? '1fr 1fr' : '2fr 1fr 1fr', gap: 12 }}>
              {convs.slice(0, 3).map((conv, i) => (
                <Link key={conv.id} to={`/chat/${conv.id}`}>
                  <div className="card" style={{ cursor: 'pointer', padding: 16 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                      <span style={{ fontSize: 18 }}>💬</span>
                      <span style={{ fontWeight: 600, color: 'var(--text)', fontSize: 13, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flex: 1 }}>{conv.title || '无标题'}</span>
                    </div>
                    <div style={{ fontSize: 11, color: 'var(--text3)' }}>
                      {conv.updated_at ? conv.updated_at.replace('T', ' ').slice(0, 16) : ''}
                    </div>
                  </div>
                </Link>
              ))}
            </div>
          </div>
        )}

        <div className="app-footer">
          智能体助教 v3.0.0 · MiniMax-M2.7 · bge-small-zh
        </div>
      </div>
    </Layout>
  );
}
