import React, { useEffect, useState, useRef, useCallback } from 'react';
import { useParams } from 'react-router-dom';
import { message, Spin, Switch } from 'antd';
import { SendOutlined } from '@ant-design/icons';
import Layout from '../components/Layout';
import { getConversations, createConversation, getMessages, getMessageSources, streamChat } from '../api/client';
import type { Conversation, Message, Source } from '../types/api';
import { useMarkdown } from '../hooks/useMarkdown';

// ── Message Bubble ──────────────────────────────────────────
function MessageBubble({ msg }: { msg: Message }) {
  const [sources, setSources] = useState<Source[]>([]);
  const [showSources, setShowSources] = useState(false);
  const [loading, setLoading] = useState(false);
  const { renderMarkdown } = useMarkdown();

  const loadSources = useCallback(async () => {
    if (!msg.id || msg.role !== 'assistant') return;
    setLoading(true);
    try {
      const r = await getMessageSources(msg.id);
      setSources(r.data ?? []);
    } catch {
      setSources([]);
    }
    setLoading(false);
  }, [msg.id, msg.role]);

  const toggleSources = () => {
    if (!showSources) {
      setShowSources(true);
      if (sources.length === 0) loadSources();
    } else {
      setShowSources(false);
    }
  };

  return (
    <div className={`msg-row ${msg.role}`}>
      <div className="msg-role-row">
        <span className={`msg-role ${msg.role}`}>{msg.role === 'user' ? '你' : '助手'}</span>
      </div>
      <div className="msg-bubble" dangerouslySetInnerHTML={{ __html: renderMarkdown(msg.content) }} />

      {msg.role === 'assistant' && (
        <div className="msg-sources">
          {!showSources ? (
            <button className="sources-toggle" onClick={toggleSources} aria-label="查看来源">
              {loading ? <span className="spin" /> : '📄'} 查看来源
            </button>
          ) : (
            <div className="sources-panel">
              <div className="sources-header">📖 参考来源</div>
              {sources.length === 0 && !loading && (
                <div style={{ color: 'var(--text3)', fontSize: 12 }}>无来源信息</div>
              )}
              {sources.map((s, i) => (
                <div key={s.id || s.url || s.title || String(i)} className="source-item">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <span style={{ background: s.source_type === 'web' ? 'rgba(16,185,129,0.15)' : 'rgba(99,102,241,0.15)', color: s.source_type === 'web' ? 'var(--success)' : 'var(--accent2)', padding: '2px 6px', borderRadius: 4, border: '1px solid ' + (s.source_type === 'web' ? 'rgba(16,185,129,0.3)' : 'rgba(99,102,241,0.3)'), fontSize: 10 }}>
                      {s.source_type === 'web' ? '🌐 联网' : '📄 知识库'}
                    </span>
                    <div className="source-title">{s.title || s.url || `来源 ${i + 1}`}</div>
                  </div>
                  <div className="source-snippet">{s.snippet || ''}</div>
                  {s.score != null && (
                    <div className="source-score">相关度 {(parseFloat(String(s.score)) * 100).toFixed(1)}%</div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// ── Streaming Assistant Bubble ───────────────────────────────
function StreamingBubble({ text, renderMarkdown }: { text: string; renderMarkdown: (c: string) => string }) {
  const html = renderMarkdown(text);
  return (
    <div className="msg-row assistant">
      <div className="msg-role-row">
        <span className="msg-role assistant">助手</span>
      </div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
        {html && <div className="msg-bubble" dangerouslySetInnerHTML={{ __html: html }} />}
        <span style={{ opacity: 0.6 }} className="spin" />
      </div>
    </div>
  );
}

function loadStoredBoolean(key: string, fallback: boolean): boolean {
  try {
    const raw = localStorage.getItem(key);
    if (raw === null) return fallback;
    return JSON.parse(raw) as boolean;
  } catch { return fallback; }
}

function loadStoredString(key: string, fallback: string): string {
  try {
    const raw = localStorage.getItem(key);
    if (raw === null) return fallback;
    const parsed = JSON.parse(raw);
    return typeof parsed === 'string' ? parsed : String(parsed);
  } catch { return fallback; }
}

// ── Chat Page ───────────────────────────────────────────────
export default function ChatPage() {
  const { convId } = useParams();
  const [convs, setConvs] = useState<Conversation[]>([]);
  const [activeConv, setActiveConv] = useState<Conversation | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const [streamText, setStreamText] = useState('');
  const [streamDone, setStreamDone] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<(() => void) | null>(null);
  const { renderMarkdown } = useMarkdown();

  // Per-conversation controls (defaults from localStorage, adjustable per send)
  const [enableReact, setEnableReact] = useState(() => loadStoredBoolean('enable_react', true));
  const [enableWebSearch, setEnableWebSearch] = useState(() => loadStoredBoolean('enable_web_search', true));
  const [retrievalStrategy, setRetrievalStrategy] = useState(() => loadStoredString('retrieval_strategy', 'hybrid'));

  // Refs for latest control values, so _doSend doesn't need deps on them
  const controlRef = useRef({ enableReact, enableWebSearch, retrievalStrategy });
  controlRef.current = { enableReact, enableWebSearch, retrievalStrategy };

  useEffect(() => {
    getConversations()
      .then(r => {
        const list = r.data ?? [];
        setConvs(list);
        if (convId) {
          const found = list.find(c => c.id === convId);
          if (found) setActiveConv(found);
        }
      })
      .catch(() => setConvs([]));
  }, [convId]);

  useEffect(() => {
    if (!activeConv) { setMessages([]); return; }
    // Abort any in-flight stream from previous conversation
    abortRef.current?.();
    getMessages(activeConv.id)
      .then(r => setMessages(r.data ?? []))
      .catch(() => setMessages([]));
  }, [activeConv]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, streamText]);

  const handleSend = useCallback(async () => {
    if (!input.trim() || sending) return;

    const textCopy = input;
    const convId = activeConv?.id;

    if (!convId) {
      try {
        const r = await createConversation({ title: textCopy.slice(0, 20) });
        const newConv = r.data;
        setConvs(prev => [newConv, ...prev]);
        setActiveConv(newConv);
        setInput('');
        _doSend(newConv.id, textCopy);
      } catch { message.error('创建对话失败，请重试'); }
      return;
    }

    setInput('');
    _doSend(convId, textCopy);
  }, [input, sending, activeConv]);

  const _doSend = useCallback((convId: string, text: string) => {
    const userMsg: Message = { id: crypto.randomUUID(), conversation_id: convId, role: 'user', content: text, created_at: new Date().toISOString() };
    setMessages(prev => [...prev, userMsg]);
    setSending(true);
    setStreamText('');
    setStreamDone(false);

    let assistantContent = '';

    const cleanup = streamChat(convId, text, {
      onChunk: (chunk: string) => {
        assistantContent += chunk;
        setStreamText(assistantContent);
      },
      onDone: (backendMsgId: string, sources: unknown[]) => {
        const finalMsgId = backendMsgId || crypto.randomUUID();
        const assistantMsg: Message = { id: finalMsgId, conversation_id: convId, role: 'assistant', content: assistantContent, created_at: new Date().toISOString(), sources: sources as Message['sources'] };
        setMessages(prev => [...prev, assistantMsg]);
        setSending(false);
        setStreamDone(true);
      },
      onError: () => {
        setSending(false);
        setStreamDone(true);
        message.error('生成失败，请检查网络或后端服务');
      },
    }, {
      enable_react: controlRef.current.enableReact,
      enable_web_search: controlRef.current.enableWebSearch,
      retrieval_strategy: controlRef.current.retrievalStrategy,
    });

    abortRef.current = cleanup;
  }, []);

  if (!activeConv) {
    return (
      <Layout>
        <div className="page-empty" style={{ flex: 1 }}>
          <span className="page-empty-icon">💬</span>
          <div className="page-empty-title">智能体助教</div>
          <div className="page-empty-sub">选择一个对话或新建对话开始</div>
        </div>
      </Layout>
    );
  }

  return (
    <Layout>
      {/* Controls Toolbar */}
      <div className="chat-controls">
        <div className="control-group">
          <span className="control-label">🧠 ReAct</span>
          <Switch size="small" checked={enableReact} onChange={setEnableReact} />
        </div>
        <div className="control-group">
          <span className="control-label">🌐 联网</span>
          <Switch size="small" checked={enableWebSearch} onChange={setEnableWebSearch} />
        </div>
        <div className="control-group">
          <select
            className="control-select"
            value={retrievalStrategy}
            onChange={e => setRetrievalStrategy(e.target.value)}
          >
            <option value="hybrid">hybrid</option>
            <option value="dense">dense</option>
            <option value="sparse">sparse</option>
            <option value="mmr">mmr</option>
          </select>
        </div>
        {messages.length === 0 && (
          <span style={{ fontSize: 11, color: 'var(--text3)', marginLeft: 'auto' }}>
            Enter 发送 · Shift+Enter 换行
          </span>
        )}
      </div>

      <div className="chat-messages">
        {messages.map(msg => (
          <MessageBubble key={msg.id} msg={msg} />
        ))}

        {sending && !streamDone && (
          <StreamingBubble text={streamText} renderMarkdown={renderMarkdown} />
        )}

        <div ref={messagesEndRef} />
      </div>

      <div className="chat-input-area">
        <textarea
          className="chat-textarea"
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={e => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              handleSend();
            }
          }}
          placeholder="输入问题，Enter 发送，Shift+Enter 换行"
          aria-label="输入消息"
          rows={1}
        />
        <button
          className="btn-primary"
          onClick={handleSend}
          disabled={sending}
          aria-label="发送消息"
          style={{ height: 42, width: 42, display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0, borderRadius: 12 }}
        >
          {sending ? <Spin size="small" /> : <SendOutlined />}
        </button>
      </div>
    </Layout>
  );
}
