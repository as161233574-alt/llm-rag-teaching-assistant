export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface Message {
  id: string;
  conversation_id: string;
  role: 'user' | 'assistant';
  content: string;
  created_at: string;
  sources?: Source[];
}

export interface Source {
  id: string;
  citation_label: string;
  source_type: string;
  url?: string;
  title?: string;
  snippet?: string;
  score?: number;
}

export interface SystemStatus {
  ok: boolean;
  llm_ready: boolean;
  kb_ready: boolean;
  ocr_ready: boolean;
  document_count: number;
}

export interface SystemStats {
  conversation_count: number;
  document_count: number;
  message_count: number;
}

export interface Document {
  id: string;
  title: string;
  source_type: string;
  status: 'ready' | 'processing' | 'error' | 'pending';
  created_at?: string;
  updated_at?: string;
}

export interface SearchResult {
  id?: string;
  chunk_id?: string;
  title?: string;
  source?: string;
  snippet?: string;
  content?: string;
  text?: string;
  score?: number;
}
