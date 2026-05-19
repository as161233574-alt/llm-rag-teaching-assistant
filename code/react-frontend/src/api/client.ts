import axios from 'axios';
import type {
  Conversation,
  Message,
  Source,
  SystemStatus,
  SystemStats,
  Document,
  SearchResult,
} from '../types/api';

/** Default request timeout in milliseconds */
const DEFAULT_TIMEOUT_MS = 30000;
/** Maximum character length for truncating logged SSE lines */
const MAX_LOG_LINE_LENGTH = 100;

const BASE = localStorage.getItem('base_url') || '/api';

const client = axios.create({ baseURL: BASE, timeout: DEFAULT_TIMEOUT_MS });

// ── System ───────────────────────────────────────────────────────────────────

export const getStatus = () => client.get<SystemStatus>('/system/status');
export const getStats = () => client.get<SystemStats>('/system/stats');
export const clearCache = () => client.post('/system/cache/clear');

// ── Conversations ──────────────────────────────────────────────────────────────

export const getConversations = () => client.get<Conversation[]>('/conversations');
export const createConversation = (data: { title: string }) =>
  client.post<Conversation>('/conversations', data);
export const getConversation = (id: string) =>
  client.get<Conversation>(`/conversations/${id}`);
export const deleteConversation = (id: string) =>
  client.delete(`/conversations/${id}`);

// ── Messages ──────────────────────────────────────────────────────────────────

export const getMessages = (convId: string) =>
  client.get<Message[]>(`/conversations/${convId}/messages`);
export const getMessageSources = (msgId: string) =>
  client.get<Source[]>(`/messages/${msgId}/sources`);

// ── Chat (XHR streaming) ─────────────────────────────────────────────────────

export interface ChatOptions {
  run_ocr?: boolean;
  response_mode?: string;
  context_limit?: number;
  retrieval_top_k?: number;
  retrieval_score_threshold?: number;
  retrieval_strategy?: string;
  rewrite_followup_queries?: boolean;
  enable_web_search?: boolean;
  web_max_results?: number;
  web_fallback_min_score?: number;
  enable_react?: boolean;
  mmr_diversity?: number;
  max_new_tokens?: number;
  temperature?: number;
  top_p?: number;
}

const DEFAULT_CHAT_OPTIONS: ChatOptions = {
  enable_react: true,
  enable_web_search: true,
  retrieval_strategy: 'hybrid',
  web_fallback_min_score: 0.6,
  max_new_tokens: 2048,
  temperature: 0.7,
  top_p: 0.9,
};

/**
 * Sends a chat message via XHR with Server-Sent Events (SSE) streaming.
 */
export function streamChat(
  convId: string,
  text: string,
  callbacks: {
    onChunk: (text: string) => void;
    onDone: (messageId: string, sources: unknown[]) => void;
    onError: (e: Error) => void;
  },
  options?: ChatOptions
): () => void {
  const opts = { ...DEFAULT_CHAT_OPTIONS, ...options };

  // Load user overrides from localStorage (handles both JSON and raw string formats)
  const loadStored = (key: string): string | null => {
    const raw = localStorage.getItem(key);
    if (!raw) return null;
    try { const parsed = JSON.parse(raw); return String(parsed); } catch { return raw; }
  };

  const storedTokens = loadStored('max_tokens');
  if (storedTokens) opts.max_new_tokens = parseInt(storedTokens);
  const storedTemp = loadStored('temperature');
  if (storedTemp) opts.temperature = parseFloat(storedTemp);
  const storedTopP = loadStored('top_p');
  if (storedTopP) opts.top_p = parseFloat(storedTopP);
  const storedReact = loadStored('enable_react');
  if (storedReact) opts.enable_react = storedReact === 'true';
  const storedWeb = loadStored('enable_web_search');
  if (storedWeb) opts.enable_web_search = storedWeb === 'true';
  const storedStrategy = loadStored('retrieval_strategy');
  if (storedStrategy) opts.retrieval_strategy = storedStrategy;
  const storedFallback = loadStored('web_fallback_min_score');
  if (storedFallback) opts.web_fallback_min_score = parseFloat(storedFallback);
  const storedWebMax = loadStored('web_max_results');
  if (storedWebMax) opts.web_max_results = parseInt(storedWebMax);

  const params = new URLSearchParams();
  params.set('text', text);
  if (opts.run_ocr !== undefined) params.set('run_ocr', String(opts.run_ocr));
  if (opts.response_mode !== undefined) params.set('response_mode', opts.response_mode);
  if (opts.context_limit !== undefined) params.set('context_limit', String(opts.context_limit));
  if (opts.retrieval_top_k !== undefined) params.set('retrieval_top_k', String(opts.retrieval_top_k));
  if (opts.retrieval_score_threshold !== undefined) params.set('retrieval_score_threshold', String(opts.retrieval_score_threshold));
  if (opts.retrieval_strategy !== undefined) params.set('retrieval_strategy', opts.retrieval_strategy);
  if (opts.rewrite_followup_queries !== undefined) params.set('rewrite_followup_queries', String(opts.rewrite_followup_queries));
  if (opts.enable_web_search !== undefined) params.set('enable_web_search', String(opts.enable_web_search));
  if (opts.web_max_results !== undefined) params.set('web_max_results', String(opts.web_max_results));
  if (opts.web_fallback_min_score !== undefined) params.set('web_fallback_min_score', String(opts.web_fallback_min_score));
  if (opts.enable_react !== undefined) params.set('enable_react', String(opts.enable_react));
  if (opts.mmr_diversity !== undefined) params.set('mmr_diversity', String(opts.mmr_diversity));
  if (opts.max_new_tokens !== undefined) params.set('max_new_tokens', String(opts.max_new_tokens));
  if (opts.temperature !== undefined) params.set('temperature', String(opts.temperature));
  if (opts.top_p !== undefined) params.set('top_p', String(opts.top_p));

  const xhr = new XMLHttpRequest();
  xhr.open('POST', `${BASE}/conversations/${convId}/chat`);
  xhr.setRequestHeader('Content-Type', 'application/x-www-form-urlencoded');

  let buffer = '';

  xhr.onprogress = () => {
    buffer += xhr.responseText;
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';

    for (const line of lines) {
      if (!line.startsWith('data: ')) continue;

      let data: { type?: string; text?: string; message_id?: string; sources?: unknown[] };
      try {
        data = JSON.parse(line.slice(6));
      } catch (parseError) {
        console.warn(
          '[streamChat] failed to parse SSE chunk:',
          line.slice(0, MAX_LOG_LINE_LENGTH),
          parseError
        );
        continue;
      }

      if (data.type === 'chunk') {
        callbacks.onChunk(data.text ?? '');
      } else if (data.type === 'done') {
        callbacks.onDone(data.message_id ?? '', data.sources ?? []);
      }
    }
  };

  xhr.onload = () => {
    if (xhr.status >= 400) {
      callbacks.onError(new Error('HTTP ' + xhr.status));
    } else if (xhr.status >= 200 && xhr.status < 300) {
      let msgId = '';
      let sources: unknown[] = [];
      for (const line of buffer.split('\n')) {
        if (!line.startsWith('data: ')) continue;
        try {
          const data = JSON.parse(line.slice(6));
          if (data.type === 'done') {
            msgId = data.message_id ?? '';
            sources = data.sources ?? [];
          }
        } catch { /* ignore parse errors */ }
      }
      callbacks.onDone(msgId, sources);
    }
  };
  xhr.onerror = () => callbacks.onError(new Error('Network error'));

  xhr.send(params.toString());
  return () => xhr.abort();
}

// ── Documents ─────────────────────────────────────────────────────────────────

export const getDocuments = () => client.get<Document[]>('/documents');

export const uploadDocuments = (files: File[]) => {
  const fd = new FormData();
  files.forEach(f => fd.append('files', f));
  return client.post('/documents', fd, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
};

export const deleteDocument = (id: string) => client.delete(`/documents/${id}`);
export const rebuildIndex = () => client.post('/knowledge/rebuild');

// ── Knowledge ─────────────────────────────────────────────────────────────────

export const searchKnowledge = (params: {
  query: string;
  top_k: number;
  strategy: string;
}) =>
  client.post<{ results: SearchResult[] }>('/knowledge/search', params);

export const submitFeedback = (chunkId: string, positive: boolean) =>
  client.post('/knowledge/feedback', { chunk_id: chunkId, positive });
