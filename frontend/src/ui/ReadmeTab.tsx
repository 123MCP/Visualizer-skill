import { useEffect, useMemo, useRef, useState } from 'react';

type Doc = { id: string; name: string; path: string; origin: string; size: number };
type Heading = { level: number; text: string; slug: string };

function slug(text: string) { return text.toLowerCase().replace(/[^\w\- ]/g, '').trim().replace(/\s+/g, '-'); }
function inline(text: string) {
  const bits = text.split(/(\[[^\]]+\]\(https?:\/\/[^)]+\)|`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g);
  return bits.map((bit, i) => { const link = /^\[([^\]]+)\]\((https?:\/\/[^)]+)\)$/.exec(bit); return link ? <a key={i} href={link[2]} target="_blank" rel="noopener noreferrer">{link[1]}</a> : bit.startsWith('**') ? <strong key={i}>{bit.slice(2, -2)}</strong> : bit.startsWith('*') ? <em key={i}>{bit.slice(1, -1)}</em> : bit.startsWith('`') ? <code key={i}>{bit.slice(1, -1)}</code> : bit; });
}
function Markdown({ content }: { content: string }) {
  const lines = content.split(/\r?\n/); const out: React.ReactNode[] = []; let i = 0; let list: string[] = [];
  const flush = () => { if (list.length) { out.push(<ul key={`list-${i}`}>{list.map((x, n) => <li key={n}>{inline(x)}</li>)}</ul>); list = []; } };
  while (i < lines.length) {
    const line = lines[i];
    if (/^```/.test(line)) { flush(); const lang = line.slice(3).trim(); const code: string[] = []; i++; while (i < lines.length && !/^```/.test(lines[i])) code.push(lines[i++]); const source = code.join('\n'); out.push(<CodeBlock key={`code-${i}`} language={lang} source={source} />); i++; continue; }
    const h = /^(#{1,4})\s+(.+)$/.exec(line); if (h) { flush(); const text = h[2].replace(/\s+#+\s*$/, ''); const id = slug(text); let end = i + 1; while (end < lines.length) { const next = /^(#{1,4})\s+/.exec(lines[end]); if (next && next[1].length <= h[1].length) break; end++; } out.push(<details open key={`h-${i}`} className="readme-section"><summary><span>{text}</span><a href={`#${id}`} id={id}>§</a></summary><HeadingTag level={h[1].length}>{inline(text)}</HeadingTag><Markdown content={lines.slice(i + 1, end).join('\n')} /></details>); i = end; continue; }
    if (/^\s*\|/.test(line) && i + 1 < lines.length && /^\s*\|?\s*:?-{3,}/.test(lines[i + 1])) { flush(); const rows = [line]; i += 2; while (i < lines.length && /^\s*\|/.test(lines[i])) rows.push(lines[i++]); const cells = (row: string) => row.trim().replace(/^\|/,'').replace(/\|$/,'').split('|').map(x=>x.trim()); const heads = cells(rows[0]); out.push(<table key={`table-${i}`}><thead><tr>{heads.map((c,n)=><th key={n}>{inline(c)}</th>)}</tr></thead><tbody>{rows.slice(1).map((r,n)=><tr key={n}>{cells(r).map((c,j)=><td key={j}>{inline(c)}</td>)}</tr>)}</tbody></table>); continue; }
    if (/^\s*[-*+]\s+/.test(line)) { list.push(line.replace(/^\s*[-*+]\s+/, '')); i++; continue; }
    if (/^\s*\d+[.)]\s+/.test(line)) { const numbered: string[] = []; while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) numbered.push(lines[i++].replace(/^\s*\d+[.)]\s+/, '')); out.push(<ol key={`ordered-${i}`}>{numbered.map((x,n)=><li key={n}>{inline(x)}</li>)}</ol>); continue; }
    flush();
    if (/^\s*>/.test(line)) { out.push(<blockquote key={i}>{inline(line.replace(/^\s*>\s?/, ''))}</blockquote>); i++; continue; }
    if (/^\s*---+\s*$/.test(line)) { out.push(<hr key={i} />); i++; continue; }
    if (line.trim()) out.push(<p key={i}>{inline(line)}</p>); i++;
  }
  flush(); return <div className="markdown-body">{out}</div>;
}
function HeadingTag({ level, children }: { level: number; children: React.ReactNode }) { if (level === 1) return <h1>{children}</h1>; if (level === 2) return <h2>{children}</h2>; if (level === 3) return <h3>{children}</h3>; return <h4>{children}</h4>; }
function CodeBlock({ language, source }: { language: string; source: string }) {
  const [copyStatus, setCopyStatus] = useState<'idle' | 'copied' | 'failed'>('idle');
  const resetTimer = useRef<number | null>(null);
  useEffect(() => () => {
    if (resetTimer.current !== null) window.clearTimeout(resetTimer.current);
  }, []);

  const copySource = async () => {
    if (resetTimer.current !== null) window.clearTimeout(resetTimer.current);
    try {
      if (!navigator.clipboard?.writeText) throw new Error('Clipboard unavailable');
      await navigator.clipboard.writeText(source);
      setCopyStatus('copied');
    } catch {
      setCopyStatus('failed');
    }
    resetTimer.current = window.setTimeout(() => setCopyStatus('idle'), 1500);
  };

  const label = copyStatus === 'copied' ? 'COPIED' : copyStatus === 'failed' ? 'COPY FAILED' : 'COPY';
  return <pre className="readme-code"><header>{language || 'CODE'}<button type="button" onClick={() => void copySource()} aria-live="polite">[ {label} ]</button></header><code>{source}</code></pre>;
}

export default function ReadmeTab() {
  const [docs, setDocs] = useState<Doc[]>([]); const [docId, setDocId] = useState(''); const [content, setContent] = useState(''); const [headings, setHeadings] = useState<Heading[]>([]); const [filter, setFilter] = useState(''); const [error, setError] = useState(''); const [activeSlug, setActiveSlug] = useState(''); const articleRef = useRef<HTMLElement>(null);
  useEffect(() => { void fetch('/api/docs').then(r => r.json()).then(data => { const found = data.docs as Doc[]; setDocs(found); if (found[0]) setDocId(found[0].id); }).catch(() => setError('DOCUMENT INDEX UNAVAILABLE')); }, []);
  useEffect(() => { if (!docId) return; void fetch(`/api/docs/content?id=${encodeURIComponent(docId)}`).then(async r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); }).then(data => { setContent(data.content); setHeadings(data.headings); setError(''); }).catch(e => setError(String(e))); }, [docId]);
  useEffect(() => { const key = (e: KeyboardEvent) => { if (e.key === '/' && !/^(INPUT|TEXTAREA|SELECT)$/.test((e.target as HTMLElement)?.tagName ?? '')) { e.preventDefault(); document.getElementById('readme-filter')?.focus(); } }; window.addEventListener('keydown', key); return () => window.removeEventListener('keydown', key); }, []);
  useEffect(() => { const root = articleRef.current; if (!root || !('IntersectionObserver' in window)) return; const observer = new IntersectionObserver(entries => { const visible = entries.filter(e => e.isIntersecting).sort((a,b)=>a.boundingClientRect.top-b.boundingClientRect.top)[0]; if (visible?.target.id) setActiveSlug(visible.target.id); }, { root, rootMargin: '0px 0px -72% 0px' }); for (const heading of headings) { const target = root.querySelector(`#${CSS.escape(heading.slug)}`); if (target) observer.observe(target); } return () => observer.disconnect(); }, [headings, content]);
  const filtered = useMemo(() => headings.filter(h => h.text.toLowerCase().includes(filter.toLowerCase())), [headings, filter]);
  return <div className="readme-tab"><aside><label>DOCUMENTS</label><nav>{docs.map(d => <button className={d.id === docId ? 'selected' : ''} key={d.id} onClick={() => setDocId(d.id)}>{d.origin === 'skill' ? '[VISUALIZER] ' : ''}{d.name}</button>)}</nav><label>CONTENTS</label><input id="readme-filter" value={filter} onChange={e => setFilter(e.target.value)} placeholder="FILTER /" />{filtered.map(h => <a className={`readme-toc ${activeSlug===h.slug?'current':''}`} style={{ paddingLeft: 8 + h.level * 9 }} key={h.slug} href={`#${h.slug}`}>{h.text}</a>)}</aside><article ref={articleRef}><header><span>[ README ] / {docs.find(d => d.id === docId)?.path ?? 'DOCUMENTATION'}</span><small>{content.length.toLocaleString()} CHARS</small></header>{error ? <p className="empty-inline">{error}</p> : <Markdown content={content} />}</article></div>;
}
