import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { ConfigProvider } from 'antd';
import Home from './pages/Home';
import Chat from './pages/Chat';
import Knowledge from './pages/Knowledge';
import Settings from './pages/Settings';
import './styles/globals.css';
import 'highlight.js/styles/github-dark.css';

// Delegated copy button handler (module-level, runs once)
document.addEventListener('click', (e) => {
  const btn = (e.target as Element).closest('.code-copy-btn') as HTMLElement | null;
  if (!btn) return;
  const wrapper = btn.closest('.code-block-wrapper');
  const code = wrapper?.querySelector('code');
  if (!code) return;
  const text = decodeURIComponent((btn as HTMLElement).dataset.code ?? code.innerText ?? '');
  navigator.clipboard.writeText(text).then(() => {
    btn.textContent = '已复制';
    setTimeout(() => { btn.textContent = '复制代码'; }, 2000);
  });
});

const theme = {
  token: {
    colorPrimary: '#6366f1',
    colorBgContainer: '#16161f',
    colorBgElevated: '#1a1a24',
    colorText: '#e4e4e7',
    colorTextSecondary: '#a1a1aa',
    colorBorder: 'rgba(255,255,255,0.1)',
    borderRadius: 12,
    fontFamily: "'Noto Sans SC', 'PingFang SC', 'Microsoft YaHei', sans-serif",
  },
};

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ConfigProvider theme={theme}>
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/chat" element={<Chat />} />
          <Route path="/chat/:convId" element={<Chat />} />
          <Route path="/knowledge" element={<Knowledge />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
    </ConfigProvider>
  </StrictMode>
);
