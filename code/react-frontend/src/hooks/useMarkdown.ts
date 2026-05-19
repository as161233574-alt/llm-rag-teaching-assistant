import { useCallback, useRef, useEffect } from 'react';
import { Marked } from 'marked';
import hljs from 'highlight.js';
import DOMPurify from 'dompurify';

const marked = new Marked({ gfm: true, breaks: true });

const renderer = new marked.Renderer();

renderer.code = function({ text, lang }: { text: string; lang?: string }) {
  const language = lang && hljs.getLanguage(lang) ? lang : 'plaintext';
  const highlighted = hljs.highlight(text, { language }).value;
  const lineCount = text.split('\n').length;
  const lineNumbers = Array.from({ length: lineCount }, (_, i) => `<span class="code-line-num">${i + 1}</span>`).join('\n');
  return `<div class="code-block-wrapper">
  <div class="code-block-header">
    <div style="display:flex;align-items:center;gap:10px">
      <span class="code-lang-tag">${language}</span>
      <span class="code-line-count">${lineCount} 行</span>
    </div>
    <button class="code-copy-btn" data-code="${encodeURIComponent(text)}">复制代码</button>
  </div>
  <div class="code-block-body">
    <div class="code-line-nums">${lineNumbers}</div>
    <pre class="code-pre"><code class="hljs language-${language}">${highlighted}</code></pre>
  </div>
</div>`;
};

renderer.codespan = function({ text }: { text: string }) {
  return `<code class="inline-code-plain">${text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')}</code>`;
};

marked.use({ renderer });

// Auto-wrap code-like lines (fallback when model doesn't use markdown blocks)
function autoWrapCode(text: string): string {
  if (text.includes('```')) return text;
  const lines = text.split('\n');
  const codeLike: number[] = [];

  lines.forEach((line, i) => {
    const t = line.trim();
    if (
      /^(function|const|let|var|class|public|private|import|export|def|if|for|while|return|switch|case|try|catch|async|await|interface|type|struct|fn|pub|mod|use|impl|self)\s/.test(t) ||
      /^\s*(if|for|while)\s*\(/.test(t) ||
      /^\s*[a-z_]+\s*\([^)]*\)\s*[{:]/.test(t) ||
      /^=>\s*[{>]/.test(t)
    ) codeLike.push(i);
  });

  if (codeLike.length < 2) return text;

  // Build merged ranges
  const ranges: { start: number; end: number }[] = [];
  let s = codeLike[0], p = codeLike[0];
  for (let i = 1; i < codeLike.length; i++) {
    if (codeLike[i] - p <= 2) { p = codeLike[i]; }
    else { ranges.push({ start: s, end: p }); s = codeLike[i]; p = codeLike[i]; }
  }
  ranges.push({ start: s, end: p });

  // Process from top to avoid index shifting
  for (const { start, end } of ranges) {
    const blockLines = lines.slice(start, end + 1);
    lines.splice(start, end - start + 1, `\`\`\`\n${blockLines.join('\n')}\n\`\`\``);
  }
  return lines.join('\n');
}

export function useMarkdown() {
  const renderMarkdown = useCallback((content: string) => {
    try {
      const raw = marked.parse(autoWrapCode(content)) as string;
      return DOMPurify.sanitize(raw, { ALLOWED_TAGS: ['p','br','strong','em','u','s','a','ul','ol','li','h1','h2','h3','h4','h5','h6','blockquote','code','pre','span','div','table','thead','tbody','tr','th','td','img','button','input'], ALLOWED_ATTR: ['href','target','src','alt','class','data-code','id','type','aria-label'] });
    }
    catch { return content; }
  }, []);
  return { renderMarkdown };
}

// StreamingMarkdown — renders markdown incrementally with typing cursor
// usage: <div dangerouslySetInnerHTML={{ __html: streamingHtml }} />
// Call updateStreamText(text) to update content; pass streaming=true during active streaming
export function useStreamingMarkdown() {
  const htmlRef = useRef('');
  const updateStreamText = useCallback((text: string) => {
    try {
      const raw = marked.parse(autoWrapCode(text)) as string;
      htmlRef.current = DOMPurify.sanitize(raw, { ALLOWED_TAGS: ['p','br','strong','em','u','s','a','ul','ol','li','h1','h2','h3','h4','h5','h6','blockquote','code','pre','span','div','table','thead','tbody','tr','th','td','img','button','input'], ALLOWED_ATTR: ['href','target','src','alt','class','data-code','id','type','aria-label'] });
    }
    catch { htmlRef.current = text; }
  }, []);
  const getHtml = useCallback(() => htmlRef.current, []);
  return { updateStreamText, getHtml };
}