import React, { useCallback, useEffect, useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { getConversations, createConversation, deleteConversation } from '../api/client';
import type { Conversation } from '../types/api';
import { PlusOutlined, MessageOutlined, BookOutlined, SettingOutlined, DeleteOutlined } from '@ant-design/icons';

interface LayoutProps {
  children: React.ReactNode;
}

const navItems = [
  { path: '/chat', label: '对话', icon: <MessageOutlined /> },
  { path: '/knowledge', label: '知识库', icon: <BookOutlined /> },
  { path: '/settings', label: '设置', icon: <SettingOutlined /> },
];

export default function Layout({ children }: LayoutProps) {
  const location = useLocation();
  const navigate = useNavigate();
  const [convs, setConvs] = useState<Conversation[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);

  useEffect(() => {
    getConversations().then(r => setConvs(r.data ?? [])).catch(() => setConvs([]));
  }, []);

  const handleNewChat = useCallback(async () => {
    try {
      const r = await createConversation({ title: '新对话' });
      const newConv = r.data;
      setConvs(prev => [newConv, ...prev]);
      navigate(`/chat/${newConv.id}`);
    } catch (e) {
      console.error('创建对话失败', e);
    }
  }, [navigate]);

  const handleDeleteConv = useCallback(async (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await deleteConversation(id);
      setConvs(prev => prev.filter(c => c.id !== id));
    } catch (e) {
      console.error('删除失败', e);
    }
  }, []);

  return (
    <div className="app-layout">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <div className="sidebar-logo" aria-label="智能体助教">
            <svg width="20" height="20" viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg">
              <path d="M10 2L3 6V11C3 14.55 6.13 17.92 10 19C13.87 17.92 17 14.55 17 11V6L10 2Z" fill="white" fillOpacity="0.9"/>
              <path d="M8 10.5L11 13.5L14.5 8.5" stroke="rgba(99,102,241,1)" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
            </svg>
          </div>
          <div>
            <div className="sidebar-title">智能体助教</div>
            <div className="sidebar-sub">MiniMax + RAG</div>
          </div>
        </div>

        <div className="sidebar-actions">
          <button className="btn-primary" onClick={handleNewChat} style={{ width: '100%', padding: '9px', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8, fontSize: 14 }}>
            <PlusOutlined /> 新建对话
          </button>
        </div>

        <div className="sidebar-conv-list">
          {convs.length === 0 ? (
            <div style={{ textAlign: 'center', padding: 24, color: 'var(--text3)', fontSize: 13 }}>暂无对话记录</div>
          ) : (
            convs.map(conv => (
              <Link key={conv.id} to={`/chat/${conv.id}`}>
                <div
                  className={`sidebar-conv-item${location.pathname === `/chat/${conv.id}` ? ' active' : ''}`}
                >
                  <div style={{ flex: 1, overflow: 'hidden' }}>
                    <div className="sidebar-conv-title">{conv.title || '无标题'}</div>
                    <div className="sidebar-conv-time">
                      {conv.updated_at ? conv.updated_at.replace('T', ' ').slice(0, 16) : ''}
                    </div>
                  </div>
                  <DeleteOutlined
                    onClick={(e: React.MouseEvent) => handleDeleteConv(conv.id, e)}
                    style={{ color: 'var(--text3)', fontSize: 12, padding: 4, flexShrink: 0 }}
                  />
                </div>
              </Link>
            ))
          )}
        </div>

        <div style={{ padding: 12, borderTop: '1px solid var(--border)' }}>
          <div className="sidebar-nav">
            {navItems.map(item => (
              <Link key={item.path} to={item.path}>
                <div className={`sidebar-nav-item${location.pathname.startsWith(item.path) ? ' active' : ''}`}>
                  {item.icon}
                  <span>{item.label}</span>
                </div>
              </Link>
            ))}
          </div>
        </div>
      </aside>

      {/* Main */}
      <main className="main-area">
        {children}
      </main>
    </div>
  );
}
