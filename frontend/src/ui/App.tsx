import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  SceneController,
  VisualizerWSClient,
  type AgentEntry,
  type DensityPreset,
  type ErrorRecord,
  type EngineStats,
  type FileEntry,
  type HoveredEntity,
  type ProjectedOverlayFrame,
  type QuotaState,
  type SnapshotMessage,
  type WSConnectionState,
} from '../engine/index.ts';
import ReadmeTab from './ReadmeTab.tsx';
import SwarmBoardTab from './SwarmBoardTab.tsx';

type ViewMode = '3d' | '2d';
type AppTab = '3d' | 'swarm' | 'readme' | '2d';
type FeedItem = { id: number; title: string; detail: string; diff?: string; time: number; tone: string };

const initialStats: EngineStats = {
  fps: 0, zoomPct: 0, totalPoints: 0, anatomyPoints: 0, fileNodePoints: 0, hivePoints: 0,
  agentPoints: 0, synapsePoints: 0, activeFiles: 0, activeAgents: 0,
  drawCalls: 0, density: 'med', mouseReactivity: 'full', useAccents: true, paused: false, autoLod: false,
};

function shortPath(value: string): string {
  const parts = value.replaceAll('\\', '/').split('/');
  return parts.length > 3 ? `…/${parts.slice(-2).join('/')}` : value;
}

function formatAge(timestamp: number): string {
  const seconds = Math.max(0, Math.floor((Date.now() - timestamp * (timestamp < 1e11 ? 1000 : 1)) / 1000));
  if (seconds < 60) return `${seconds}s`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m`;
  return `${Math.floor(seconds / 3600)}h`;
}

function statusClass(status: string): string {
  return `status status-${status}`;
}

export default function App() {
  const stageRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<SceneController | null>(null);
  const wsRef = useRef<VisualizerWSClient | null>(null);
  const leaderRefs = useRef(new Map<string, SVGLineElement>());
  const anchorRefs = useRef(new Map<string, HTMLElement>());
  const agentRefs = useRef(new Map<string, HTMLElement>());
  const [connection, setConnection] = useState<WSConnectionState>('connecting');
  const [snapshot, setSnapshot] = useState<SnapshotMessage | null>(null);
  const [quota, setQuota] = useState<QuotaState | null>(null);
  const [latency, setLatency] = useState<number | null>(null);
  const [stats, setStats] = useState(initialStats);
  const [hovered, setHovered] = useState<HoveredEntity | null>(null);
  const [feed, setFeed] = useState<FeedItem[]>([]);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [quotaOpen, setQuotaOpen] = useState(false);
  const [viewMode, setViewMode] = useState<ViewMode>('3d');
  const [activeTab, setActiveTab] = useState<AppTab>('3d');
  const [lockedTarget, setLockedTarget] = useState<string | null>(null);
  const [zoomSpeed, setZoomSpeed] = useState(1.8);
  const [dprCap, setDprCap] = useState(2);
  const [orbitSpeed, setOrbitSpeed] = useState(1);
  const [autoDrift, setAutoDrift] = useState(true);
  const [leaderLabels, setLeaderLabels] = useState(true);
  const [orbitalRing, setOrbitalRing] = useState(true);
  const [telemetry, setTelemetry] = useState(true);
  const [autoLod, setAutoLod] = useState(true);
  const [density, setDensity] = useState<DensityPreset>('med');
  const [useAccents, setUseAccents] = useState(true);
  const [paused, setPaused] = useState(false);
  const [health, setHealth] = useState<'checking' | 'online' | 'offline'>('checking');
  const [quotaBusy, setQuotaBusy] = useState(false);
  const [quotaMessage, setQuotaMessage] = useState('');
  const [selectedFile, setSelectedFile] = useState<string | null>(null);
  const [selectedAgent, setSelectedAgent] = useState<string | null>(null);
  const [drawerTab, setDrawerTab] = useState<'SWARM' | 'DIFFS' | 'TASKS' | 'ERRORS'>('SWARM');

  const addFeed = useCallback((title: string, detail: string, tone = 'neutral', diff?: string) => {
    setFeed((current) => [{ id: Date.now() + Math.random(), title, detail, diff, time: Date.now(), tone }, ...current].slice(0, 80));
  }, []);

  const onFrameOverlay = useCallback((frame: ProjectedOverlayFrame) => {
    for (const anchor of frame.anchors) {
      const group = anchorRefs.current.get(anchor.id);
      const line = leaderRefs.current.get(anchor.id);
      const stageWidth = stageRef.current?.clientWidth ?? 0;
      const stageHeight = stageRef.current?.clientHeight ?? 0;
      const labelX = anchor.screenX < stageWidth / 2 ? 16 : Math.max(16, stageWidth - 205);
      const labelY = Math.max(38, Math.min(Math.max(38, stageHeight - 55), anchor.screenY - 8));
      if (group) {
        group.style.transform = `translate3d(${labelX}px, ${labelY}px, 0)`;
        group.style.opacity = anchor.visible ? '1' : '0';
      }
      if (line) {
        line.setAttribute('x1', String(anchor.screenX));
        line.setAttribute('y1', String(anchor.screenY));
        line.setAttribute('x2', String(labelX));
        line.setAttribute('y2', String(labelY + 4));
        line.style.opacity = anchor.visible ? '0.52' : '0';
      }
    }
    for (const agent of frame.agents) {
      const group = agentRefs.current.get(agent.id);
      if (group) {
        group.style.transform = `translate3d(${agent.screenX}px, ${agent.screenY}px, 0)`;
        group.style.opacity = agent.visible ? '1' : '0';
      }
    }
  }, []);

  useEffect(() => {
    if (viewMode !== '3d' || !stageRef.current) return;
    let scene: SceneController;
    try {
      scene = new SceneController(stageRef.current, {
        density,
        useAccents,
        onFrameOverlay,
        onStatsTick: setStats,
        onHoverChange: setHovered,
        onSelectEntity: (entity) => {
          if (!entity) { setSelectedFile(null); setSelectedAgent(null); setLockedTarget(null); }
          if (entity?.kind === 'file') { setSelectedFile(entity.path); setLockedTarget(entity.path); sceneRef.current?.focusFile(entity.path); }
          if (entity?.kind === 'agent') { setSelectedAgent(entity.id); setLockedTarget(entity.name); sceneRef.current?.focusAgent(entity.id); }
          if (entity?.kind === 'hive') { setLockedTarget('MAIN HIVE'); sceneRef.current?.focusHive(); }
          if (entity?.kind === 'error_nexus') { sceneRef.current?.focusErrorNexus(); setLockedTarget('ERROR NEXUS'); setDrawerTab('ERRORS'); }
          if (entity) setDrawerOpen(true);
        },
      });
      sceneRef.current = scene;
      if (snapshot) scene.applySnapshot(snapshot);
      scene.setPaused(paused);
    } catch (error) {
      addFeed('WEBGL INITIALIZATION FAILED', error instanceof Error ? error.message : String(error), 'error');
      setViewMode('2d');
      return;
    }
    return () => {
      scene.destroy();
      if (sceneRef.current === scene) sceneRef.current = null;
    };
  // Scene lifecycle is controlled by view mode; settings are applied below.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [viewMode, onFrameOverlay]);

  useEffect(() => { sceneRef.current?.setDensity(density); }, [density]);
  useEffect(() => { sceneRef.current?.setUseAccents(useAccents); }, [useAccents]);
  useEffect(() => { sceneRef.current?.setPaused(paused); }, [paused]);
  useEffect(() => { sceneRef.current?.setActive(activeTab === '3d' && viewMode === '3d'); }, [activeTab, viewMode]);
  useEffect(() => { try { const raw = localStorage.getItem('visualizer.settings.v2'); if (raw) { const s = JSON.parse(raw); setZoomSpeed(s.zoomSpeed ?? 1.8); setDprCap(s.dprCap ?? 2); setOrbitSpeed(s.orbitSpeed ?? 1); setAutoDrift(s.autoDrift ?? true); setLeaderLabels(s.leaderLabels ?? true); setOrbitalRing(s.orbitalRing ?? true); setTelemetry(s.telemetry ?? true); setAutoLod(s.autoLod ?? true); if (s.density) setDensity(s.density); if (s.useAccents !== undefined) setUseAccents(s.useAccents); } } catch { /* ignore malformed local preferences */ } }, []);
  useEffect(() => { const settings = { zoomSpeed,dprCap,orbitSpeed,autoDrift,leaderLabels,orbitalRing,telemetry,autoLod,density,useAccents }; try { localStorage.setItem('visualizer.settings.v2', JSON.stringify(settings)); } catch { /* storage may be disabled */ } }, [zoomSpeed,dprCap,orbitSpeed,autoDrift,leaderLabels,orbitalRing,telemetry,autoLod,density,useAccents]);
  useEffect(() => { sceneRef.current?.setZoomSensitivity(zoomSpeed); sceneRef.current?.setDprCap(dprCap); sceneRef.current?.setOrbitSensitivity(orbitSpeed); sceneRef.current?.setAutoLod(autoLod); sceneRef.current?.setAmbientDrift(autoDrift); sceneRef.current?.setOrbitalRingVisible(orbitalRing); }, [zoomSpeed,dprCap,orbitSpeed,autoLod,autoDrift,orbitalRing,activeTab]);

  useEffect(() => {
    const ws = new VisualizerWSClient({
      onStatusChange: setConnection,
      onLatency: setLatency,
      onSnapshot: (msg) => {
        setSnapshot(msg);
        setQuota(msg.quota);
        sceneRef.current?.applySnapshot(msg);
        addFeed('LIVE SNAPSHOT RECEIVED', `${msg.files.length} files / ${msg.agents.length} agents`, 'good');
      },
      onFileEvent: (msg) => {
        if (msg.type === 'file_added') sceneRef.current?.handleFileAdded(msg);
        if (msg.type === 'file_modified') sceneRef.current?.handleFileModified(msg);
        if (msg.type === 'file_removed') sceneRef.current?.handleFileRemoved(msg);
        setSnapshot((current) => {
          if (!current) return current;
          const before = current.files.find((file) => file.path === msg.path);
          let nextFiles = current.files.filter((file) => file.path !== msg.path);
          if (msg.type !== 'file_removed') {
            nextFiles = [...nextFiles, {
              path: msg.path,
              spaceId: msg.spaceId,
              size: before?.size ?? 0,
              zone: msg.zone,
              status: msg.type === 'file_added' ? 'added' : 'modified',
            }];
          }
          const delta = (msg.type === 'file_added' && !before ? 1 : 0) - (msg.type === 'file_removed' && before ? 1 : 0);
          const spaces = delta === 0 ? current.spaces : current.spaces.map((space) => space.id === msg.spaceId ? {
            ...space,
            fileCount: Math.max(0, space.fileCount + delta),
            nodeCount: Math.max(space.fileCount + delta, space.nodeCount + delta),
          } : space);
          return { ...current, files: nextFiles, spaces };
        });
        addFeed(msg.type.replace('file_', 'FILE ').toUpperCase(), `${shortPath(msg.path)}  +${msg.linesAdded} / −${msg.linesRemoved}`, msg.type === 'file_removed' ? 'warn' : 'good', msg.diff);
      },
      onAgentUpdate: (msg) => {
        sceneRef.current?.handleAgentUpdate(msg);
        setSnapshot((current) => current ? {
          ...current,
          agents: [...current.agents.filter((agent) => agent.id !== msg.id), { ...msg, updatedAt: msg.timestamp }],
        } : current);
        addFeed(`AGENT ${msg.status.toUpperCase()}`, `${msg.name} // ${msg.task}`, msg.status === 'error' ? 'error' : 'neutral');
      },
      onProcessUpdate: (msg) => {
        sceneRef.current?.handleProcessUpdate(msg);
        setSnapshot((current) => current ? { ...current, processes: msg.processes } : current);
      },
      onQuotaUpdate: (msg) => setQuota(msg.quota),
      onErrorEvent: (msg) => {
        if (msg.type === 'error_added') {
          sceneRef.current?.handleErrorAdded(msg.error);
          setSnapshot((current) => current ? { ...current, errors: [...(current.errors ?? []).filter((error) => error.id !== msg.error.id), msg.error] } : current);
          addFeed('ERROR CAPTURED', `${msg.error.source.toUpperCase()} // ${msg.error.title}`, 'error');
        } else if (msg.type === 'error_resolved') {
          sceneRef.current?.handleErrorResolved(msg.id);
          setSnapshot((current) => current ? { ...current, errors: (current.errors ?? []).filter((error) => error.id !== msg.id) } : current);
        } else {
          sceneRef.current?.handleErrorsCleared();
          setSnapshot((current) => current ? { ...current, errors: [] } : current);
        }
      },
    });
    wsRef.current = ws;
    ws.connect();
    return () => { ws.destroy(); wsRef.current = null; };
  }, [addFeed]);

  useEffect(() => {
    let active = true;
    const checkHealth = async () => {
      try {
        const response = await fetch('/api/health');
        if (!response.ok) throw new Error('backend unavailable');
        if (active) setHealth('online');
      } catch {
        if (active) setHealth('offline');
      }
    };
    void checkHealth();
    const interval = window.setInterval(() => void checkHealth(), 5000);
    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, []);

  useEffect(() => { if (snapshot) sceneRef.current?.applySnapshot(snapshot); }, [snapshot]);

  useEffect(() => {
    const closeOnEscape = (event: KeyboardEvent) => {
      const typing = event.target instanceof HTMLElement && (event.target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(event.target.tagName));
      if (!typing && event.code === 'Space' && activeTab === '3d') { event.preventDefault(); setPaused(v => !v); }
      if (!typing && ['1','2','3','4'].includes(event.key)) { const tab: AppTab = ({'1':'3d','2':'swarm','3':'readme','4':'2d'} as const)[event.key as '1'|'2'|'3'|'4']; setActiveTab(tab); if (tab === '2d') setViewMode('2d'); if (tab === '3d') setViewMode('3d'); }
      if (event.key.toLowerCase() === 'r' && !typing) { sceneRef.current?.unlockAndResetCamera(); setSelectedFile(null); setSelectedAgent(null); setLockedTarget(null); }
      if (event.key.toLowerCase() === 'h' && !typing && activeTab === '3d') { sceneRef.current?.focusHive(); setLockedTarget('MAIN HIVE'); }
      if (event.key.toLowerCase() === 'e' && !event.ctrlKey && !event.metaKey && !typing) {
        sceneRef.current?.focusErrorNexus(); setLockedTarget('ERROR NEXUS'); setDrawerTab('ERRORS'); setDrawerOpen(true); return;
      }
      if (event.key !== 'Escape') return;
      setDrawerOpen(false);
      setSettingsOpen(false);
    };
    window.addEventListener('keydown', closeOnEscape);
    return () => window.removeEventListener('keydown', closeOnEscape);
  }, [settingsOpen, drawerOpen, activeTab]);

  const saveQuota = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const payload = {
      model: String(form.get('model') ?? ''),
      weeklyUsed: Number(form.get('weeklyUsed')),
      weeklyLimit: Number(form.get('weeklyLimit')),
      hourlyUsed: Number(form.get('hourlyUsed')),
      hourlyLimit: Number(form.get('hourlyLimit')),
    };
    setQuotaBusy(true); setQuotaMessage('WRITING…');
    try {
      const response = await fetch('/api/quota', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      setQuota(await response.json() as QuotaState);
      setQuotaMessage('SAVED');
      window.setTimeout(() => setQuotaMessage(''), 1800);
    } catch (error) {
      setQuotaMessage(`WRITE FAILED · ${error instanceof Error ? error.message : 'NETWORK ERROR'}`);
    } finally { setQuotaBusy(false); }
  };

  const files = snapshot?.files ?? [];
  const errors = snapshot?.errors ?? [];
  const agents = snapshot?.agents ?? [];
  const activeAgents = useMemo(() => agents.filter((agent) => agent.status === 'working'), [agents]);
  const quotaPct = quota && quota.weeklyLimit > 0 ? Math.min(100, Math.round((quota.weeklyUsed / quota.weeklyLimit) * 100)) : 0;
  const hourlyPct = quota && quota.hourlyLimit > 0 ? Math.min(100, Math.round((quota.hourlyUsed / quota.hourlyLimit) * 100)) : 0;
  const densityChange = (value: string) => setDensity(value as DensityPreset);
  const focusFile = (file: FileEntry) => { setSelectedFile(file.path); setSelectedAgent(null); setLockedTarget(file.path); sceneRef.current?.focusFile(file.path); };
  const focusAgent = (agent: AgentEntry) => { setSelectedAgent(agent.id); setSelectedFile(null); setLockedTarget(agent.name); sceneRef.current?.focusAgent(agent.id); };
  const resolveError = async (id: string) => { await fetch(`/api/errors/${encodeURIComponent(id)}`, { method: 'DELETE' }); };
  const clearErrors = async () => { await fetch('/api/errors', { method: 'DELETE' }); };

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="wordmark" href="#top" aria-label="Monolith home">MONOLITH<span> // SIGNAL</span></a>
        <div className="header-context"><span className="pulse-mark" /> WORKSPACE <b>{snapshot?.workspaceName ?? 'AWAITING STREAM'}</b></div>
        <div className="header-right">
          <button className={`signal-toggle ${useAccents ? 'signal-on' : ''}`} onClick={() => setUseAccents((v) => !v)} aria-pressed={useAccents}>[ MONO | SIGNAL: {useAccents ? 'ON' : 'OFF'} ]</button>
          <span className={`connection connection-${connection}`}><i />{connection.replace('_', ' ').toUpperCase()}</span>
          <button className="icon-button" onClick={() => setSettingsOpen((v) => !v)} aria-expanded={settingsOpen} aria-label="Open settings">[ + ]</button>
        </div>
      </header>

      <nav className="mode-switcher" aria-label="Main views">{([['3d','3D FIELD'],['swarm','SWARM'],['readme','README'],['2d','2D']] as [AppTab,string][]).map(([tab,label],i)=><button key={tab} className={activeTab===tab?'active':''} onClick={()=>{setActiveTab(tab); if(tab==='3d')setViewMode('3d');if(tab==='2d')setViewMode('2d');}}>[{i+1}: {label}{tab==='swarm'&&workingCount(snapshot)?<i className="nav-live"/>:tab==='swarm'&&(snapshot?.errors.length??0)>0?<i className="nav-error"/>:null}]</button>)}</nav>
      {activeTab === 'swarm' && <SwarmBoardTab snapshot={snapshot} feed={feed} onFocusFile={f=>{setActiveTab('3d');setViewMode('3d');window.setTimeout(()=>focusFile(f),50);}} onFocusAgent={a=>{setActiveTab('3d');setViewMode('3d');window.setTimeout(()=>focusAgent(a),50);}} onResolve={id=>void resolveError(id)}/>}
      {activeTab === 'readme' && <ReadmeTab/>}
      <>

      <section id="top" className="hero-grid">
        <div className="hero-copy"><p className="eyebrow">SYSTEMS OBSERVABILITY / 01—04</p><h1>THE WORKSPACE<br /><span>IN MOTION.</span></h1><p className="hero-sub">A live spatial model of files, agents, and process activity.</p></div>
        <div className="hero-readout"><span>UPLINK</span><b className={`readout-status ${health}`}>{health === 'online' ? 'NOMINAL' : health === 'offline' ? 'NO SIGNAL' : 'SYNCING'}</b><span>ROUND TRIP</span><b>{latency === null ? '—' : `${latency} MS`}</b><span>LAST FRAME</span><b>{snapshot ? 'LIVE' : 'WAITING'}</b></div>
      </section>

      <section className={`workbench ${viewMode === '2d' || activeTab === '2d' ? 'mode-2d' : ''}`} aria-label="Workspace visualization">
        <div className="stage-heading"><div><span className="eyebrow">01 / SPATIAL FIELD</span><h2>{viewMode === '3d' ? 'POINT CLOUD / LIVE' : 'ACCESSIBLE MAP / 2D'}</h2></div><div className="stage-actions"><button className={viewMode === '3d' ? 'active' : ''} onClick={() => setViewMode('3d')}>3D FIELD</button><button className={viewMode === '2d' ? 'active' : ''} onClick={() => setViewMode('2d')}>2D ACCESS</button><button onClick={() => setPaused((value) => !value)}>{paused ? 'RESUME' : 'PAUSE'}</button><button onClick={() => sceneRef.current?.resetCamera()}>RESET VIEW</button></div></div>
        <div className="scene-frame">
          {viewMode === '3d' && activeTab === '3d' && <div className="webgl-stage" ref={stageRef} aria-label="Interactive 3D workspace. Drag to orbit, scroll to zoom." />}
          {viewMode === '2d' && <AccessibleMap files={files} agents={agents} errors={errors} onFile={focusFile} onAgent={focusAgent} onResolveError={resolveError} onClearErrors={clearErrors} onExit={() => setViewMode('3d')} />}
          {viewMode === '3d' && leaderLabels && <svg className="leader-overlay" aria-hidden="true"><g className="leaders">{['anchor-medulla','anchor-cervical','anchor-thoracic','anchor-cauda','anchor-hive','anchor-error-nexus'].map((id) => <line key={id} ref={(node) => { if (node) leaderRefs.current.set(id, node); else leaderRefs.current.delete(id); }} className="leader-line" />)}</g></svg>}
          {viewMode === '3d' && leaderLabels && <div className="anchor-overlay" aria-hidden="true">{[
            ['anchor-medulla', 'CEREBRAL CORTEX', 'medulla'],
            ['anchor-cervical', 'CERVICAL / CLAVICLE', 'cervical_clavicle'],
            ['anchor-thoracic', 'THORACIC', 'thoracic'],
            ['anchor-cauda', 'CAUDA EQUINA', 'cauda_equina'],
            ['anchor-hive', 'SWARM HIVE', 'hive'],
            ['anchor-error-nexus', 'ERROR NEXUS', 'error_nexus'],
          ].map(([id, label, zone]) => <div key={id} ref={(node) => { if (node) anchorRefs.current.set(id, node); else anchorRefs.current.delete(id); }} className="anchor-label"><span>{label}</span><b>{zone === 'hive' ? `${activeAgents.length} ACTIVE` : zone === 'error_nexus' ? `[ERROR_NEXUS • ${errors.length}]` : `${snapshot?.spaces.find((space) => space.zone === zone)?.fileCount ?? 0} FILES`}</b></div>)}</div>}
          {viewMode === '3d' && <div className="agent-overlay" aria-hidden="true">{agents.filter((agent) => agent.status === 'working').map((agent) => <div key={agent.id} className="agent-projection" ref={(node) => { if (node) agentRefs.current.set(agent.id, node); else agentRefs.current.delete(agent.id); }}><span>{agent.name}<small>{agent.task}</small></span></div>)}</div>}
          <div className="scene-corner scene-tl">[MONOLITH // SIGNAL]<br />{snapshot?.workspacePath ?? 'LOCAL WORKSPACE'}</div>
          {telemetry && <div className="scene-corner scene-tr">{stats.totalPoints.toLocaleString()} PTS<br />{stats.fps.toFixed(0)} FPS / {stats.drawCalls} CALLS {stats.autoLod && <b>AUTO-LOD</b>}</div>}
          {hovered && <div className="hover-hud"><span>{hovered.kind.toUpperCase()} / SELECTED</span><b>{hovered.kind === 'file' ? shortPath(hovered.path) : hovered.name}</b></div>}
          {!snapshot && <div className="empty-signal"><span>◌</span><b>WAITING FOR BACKEND SNAPSHOT</b><small>Confirm the local service is running on port 4173.</small></div>}
        </div>
        <div className="stage-footer"><span><i className="legend-dot" /> ANATOMY / STRUCTURE</span><span><i className="legend-ring" /> AGENT / ACTIVE</span><span><i className="legend-square" /> FILE NODE</span><span className="mono-data">{stats.activeFiles} NODES · {stats.activeAgents} AGENTS</span></div>
      </section>

      {viewMode === '3d' && activeTab === '3d' && <>
        <aside className="uplink-hud" aria-label="Live connection status">
          <span>UPLINK: {connection === 'connected' ? 'LIVE' : 'RECONNECTING'}</span>
          <button className={errors.length ? 'has-errors' : ''} onClick={() => { sceneRef.current?.focusErrorNexus(); setLockedTarget('ERROR NEXUS'); setDrawerTab('ERRORS'); setDrawerOpen(true); }}>[ ERRORS: {errors.length} ]</button>
          <span>[ SWARM: {activeAgents.length}/{agents.length} ]</span>
        </aside>
        <aside className="corpus-hud hud-panel"><b>{snapshot?.workspaceName ?? 'WORKSPACE'} • WORKSPACE</b><div className="corpus-row"><button onClick={() => { const space = snapshot?.spaces[0]; if (space) {sceneRef.current?.focusZone(space.zone);setLockedTarget(space.zone.toUpperCase());} }}>SPACES <strong>{snapshot?.spaces.length ?? 0}</strong></button><button onClick={() => {sceneRef.current?.focusZone('thoracic');setLockedTarget('THORACIC');}}>NODES <strong>{files.length}</strong></button><button onClick={() => {sceneRef.current?.focusZone('cauda_equina');setLockedTarget('CAUDA EQUINA');}}>RECORDS <strong>{files.length}</strong></button></div><small>TOTAL POINTS <strong>{stats.totalPoints.toLocaleString()}</strong></small></aside>
        <aside className="control-hud"><span>3D POINT CLOUD • FIRST-PERSON</span><button onClick={() => { setDrawerTab('SWARM'); setDrawerOpen(true); }}>[ DRAWER: {drawerOpen ? 'OPEN' : 'TAB'} ]</button><button onClick={() => { sceneRef.current?.focusErrorNexus(); setDrawerTab('ERRORS'); setDrawerOpen(true); }}>[ ERRORS: {errors.length} ]</button><button onClick={() => setSettingsOpen(true)}>[ SETTINGS ]</button><button onClick={() => setViewMode('2d')}>[ 2D ]</button></aside>
      </>}

      {telemetry && <section className="telemetry-grid">
        <div className="telemetry-block"><div className="block-heading"><span>02 / QUOTA LEDGER</span><button onClick={() => setQuotaOpen((v) => !v)} aria-expanded={quotaOpen}>{quotaOpen ? 'CLOSE −' : 'EDIT +'}</button></div>
          {quota ? <><div className="quota-model"><b>{quota.model} • ACTIVE</b></div><div className="usage-row"><span>WEEKLY USAGE</span><b>{quota.weeklyUsed}/{quota.weeklyLimit} REQS ({quotaPct}%)</b></div><div className="quota-segments" aria-label={`Weekly usage ${quotaPct}%`}>{Array.from({ length: 12 }, (_, i) => <i key={i} className={i < Math.round(quotaPct / 100 * 12) ? 'filled' : ''} />)}</div><div className="usage-row"><span>HOURLY USAGE</span><b>{quota.hourlyUsed}/{quota.hourlyLimit} REQS ({hourlyPct}%)</b></div><div className="quota-segments" aria-label={`Hourly usage ${hourlyPct}%`}>{Array.from({ length: 12 }, (_, i) => <i key={i} className={i < Math.round(hourlyPct / 100 * 12) ? 'filled' : ''} />)}</div><div className="quota-meta"><span>SYS: {stats.fps.toFixed(0)} FPS</span><span>LATENCY: {latency?.toFixed(0) ?? '—'}ms • ZOOM: {stats.zoomPct}%</span></div></> : <div className="empty-inline">QUOTA STATE NOT RECEIVED</div>}
          {quotaOpen && quota && <form className="quota-form" onSubmit={saveQuota}><label>MODEL<input name="model" required defaultValue={quota.model} /></label><div className="quota-fields">{(['weeklyUsed','weeklyLimit','hourlyUsed','hourlyLimit'] as const).map((key) => <label key={key}>{key.replace(/([A-Z])/g,' $1').toUpperCase()}<input name={key} type="number" min="0" step="1" required defaultValue={quota[key]} /></label>)}</div><button className="solid-button" disabled={quotaBusy}>SAVE QUOTA ↗</button>{quotaMessage && <small role="status">{quotaMessage}</small>}</form>}</div>
        <div className="telemetry-block"><div className="block-heading"><span>03 / AGENT SWARM</span><button onClick={() => setDrawerOpen(true)}>OPEN DRAWER +</button></div><div className="agent-summary"><b>{String(activeAgents.length).padStart(2,'0')}</b><span>ACTIVE<br />WORKERS</span><div className="mini-bars" aria-hidden="true">{agents.slice(0,12).map((agent) => <i key={agent.id} className={`bar-${agent.status}`} title={agent.status} />)}</div></div><div className="agent-chips">{agents.slice(0,5).map((agent) => <button key={agent.id} onClick={() => focusAgent(agent)}><i className={statusClass(agent.status)} />{agent.name}</button>)}{agents.length === 0 && <span className="empty-inline">NO AGENT EVENTS RECEIVED</span>}</div></div>
        <div className="telemetry-block"><div className="block-heading"><span>04 / ENGINE LOAD</span><span className="live-tag">{stats.paused ? 'PAUSED' : 'LIVE'}</span></div><div className="metric-pair"><div><b>{stats.totalPoints.toLocaleString()}</b><span>POINTS</span></div><div><b>{stats.fps.toFixed(0)}</b><span>FPS</span></div></div><div className="metric-lines"><span>FILE NODES <b>{stats.activeFiles}</b></span><span>AGENT NODES <b>{stats.activeAgents}</b></span><span>DENSITY <b>{stats.density.toUpperCase()}</b></span></div></div>
      </section>}

      <section className="activity-section"><div className="activity-title"><span className="eyebrow">05 / EVENT TRACE</span><h2>RECENT SIGNAL</h2><button onClick={() => setDrawerOpen(true)}>DIFF & TASKS ↗</button></div><div className="event-list">{feed.slice(0,5).map((item) => <div className={`event-row tone-${item.tone}`} key={item.id}><time>{new Date(item.time).toLocaleTimeString([], { hour12:false })}</time><b>{item.title}</b><span>{item.detail}</span></div>)}{feed.length === 0 && <p className="empty-inline">EVENT TRACE WILL POPULATE FROM THE LIVE STREAM</p>}</div></section>

      <footer className="site-footer"><span>MONOLITH / WORKSPACE SIGNAL TERMINAL</span><span>{snapshot?.stackTags.join(' · ') || 'STACK AWAITING DETECTION'}</span><span>CONTRACT 1.0.0</span></footer>

      {settingsOpen && <div className="settings-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) setSettingsOpen(false); }}><section className="settings-popover" role="dialog" aria-modal="true" aria-labelledby="settings-title"><div className="block-heading"><b id="settings-title">ENGINE SETTINGS</b><button onClick={() => setSettingsOpen(false)} aria-label="Close settings">×</button></div><label>DENSITY<select value={density} onChange={(event) => densityChange(event.target.value)}><option value="low">LOW / 24K</option><option value="med">MED / 60K</option><option value="high">HIGH / 105K</option></select></label><label>POINTER RESPONSE<select value={stats.mouseReactivity} onChange={(event) => sceneRef.current?.setMouseReactivity(event.target.value as 'off'|'subtle'|'full')}><option value="off">OFF</option><option value="subtle">SUBTLE</option><option value="full">FULL</option></select></label><label>ZOOM SPEED <b>{zoomSpeed.toFixed(1)}X</b><input type="range" min="0.5" max="3" step="0.1" value={zoomSpeed} onChange={e=>setZoomSpeed(Number(e.target.value))}/></label><label>ORBIT SENSITIVITY <b>{orbitSpeed.toFixed(1)}X</b><input type="range" min="0.5" max="2" step="0.1" value={orbitSpeed} onChange={e=>setOrbitSpeed(Number(e.target.value))}/></label><label>RESOLUTION<select value={dprCap} onChange={e=>setDprCap(Number(e.target.value))}><option value="1">ECO / 1.0X</option><option value="1.5">BALANCED / 1.5X</option><option value="2">CRISP / 2.0X</option></select></label><button className="settings-row" onClick={() => setAutoLod(v=>!v)}>ADAPTIVE FPS GUARD <b>{autoLod?'ON':'OFF'}</b></button><button className="settings-row" onClick={() => setUseAccents((v) => !v)}>DARK ACCENTS / MICRO-DOTS <b>{useAccents ? 'ON' : 'PURE B&W'}</b></button><button className="settings-row" onClick={() => setAutoDrift(v=>!v)}>AMBIENT DRIFT <b>{autoDrift?'ON':'OFF'}</b></button><button className="settings-row" onClick={() => setLeaderLabels(v=>!v)}>LEADER LABELS <b>{leaderLabels?'ON':'OFF'}</b></button><button className="settings-row" onClick={() => setOrbitalRing(v=>!v)}>ORBITAL RING <b>{orbitalRing?'ON':'OFF'}</b></button><button className="settings-row" onClick={() => setTelemetry(v=>!v)}>TELEMETRY STATS <b>{telemetry?'ON':'OFF'}</b></button><button className="settings-row" onClick={() => setPaused(v=>!v)}>PAUSE MOTION [SPACE] <b>{paused?'PAUSED':'RUNNING'}</b></button><button className="settings-row" onClick={() => {sceneRef.current?.unlockAndResetCamera();setLockedTarget(null);setSelectedFile(null);setSelectedAgent(null);}}>RESET VIEW [R] <b>HOME</b></button><button className="settings-row" onClick={() => {setDensity('med');setZoomSpeed(1.8);setDprCap(2);setOrbitSpeed(1);setAutoDrift(true);setLeaderLabels(true);setOrbitalRing(true);setTelemetry(true);setAutoLod(true);setUseAccents(true);}}>RESET DEFAULTS <b>↺</b></button></section></div>}
      {drawerOpen && <div className="drawer-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) setDrawerOpen(false); }}><aside className="task-drawer" role="dialog" aria-modal="true" aria-labelledby="drawer-title"><div className="drawer-head"><div><span className="eyebrow">WORKSPACE STREAM</span><h2 id="drawer-title">INSPECTOR / {drawerTab}</h2></div><button onClick={() => setDrawerOpen(false)} aria-label="Close drawer">[ × ]</button></div><div className="drawer-tabs">{(['SWARM','DIFFS','TASKS','ERRORS'] as const).map((tab) => <button className={drawerTab === tab ? 'selected' : ''} key={tab} onClick={() => setDrawerTab(tab)}>{tab}{tab === 'ERRORS' ? ` (${errors.length})` : ''}</button>)}</div><div className="drawer-content">{drawerTab === 'ERRORS' ? <section><h3>ACTIVE ERRORS <button onClick={() => void clearErrors()}>[ CLEAR ALL ]</button></h3>{errors.length === 0 ? <p className="empty-inline">NO ACTIVE ERRORS</p> : errors.map((error: ErrorRecord) => <article className="error-row" key={error.id}><b>[{error.source.toUpperCase()}] {error.title}</b><small>{error.filePath ?? 'SYSTEM'}{error.line ? `:${error.line}` : ''} · {new Date(error.timestamp * (error.timestamp < 1e11 ? 1000 : 1)).toLocaleTimeString()}</small><p>{error.message}</p><button onClick={() => void resolveError(error.id)}>[ RESOLVE ]</button></article>)}</section> : <><section><h3>FILE LEDGER <span>{files.length} TRACKED</span></h3>{files.length === 0 ? <p className="empty-inline">WAITING FOR A LIVE FILE SNAPSHOT</p> : files.map((file) => <button className={`drawer-row ${selectedFile === file.path ? 'selected' : ''}`} key={file.path} onClick={() => focusFile(file)}><i className={`file-state file-${file.status}`} /><span><b>{file.path}</b><small>{file.zone.replace('_',' ').toUpperCase()} · {(file.size / 1024).toFixed(1)} KB</small></span><em>{file.status.toUpperCase()}</em></button>)}</section><section><h3>AGENT TASKS <span>{agents.length} TRACKED</span></h3>{agents.map((agent) => <button className={`task-row ${selectedAgent === agent.id ? 'selected' : ''}`} key={agent.id} onClick={() => focusAgent(agent)}><span className={statusClass(agent.status)} /><span><b>{agent.name} / {agent.role.toUpperCase()}</b><small>{agent.task || 'NO TASK DESCRIPTION'}</small>{agent.targetFile && <small className="target-file">↳ {agent.targetFile}</small>}</span><time>{formatAge(agent.updatedAt)}</time></button>)}</section><section><h3>EVENT DIFFS</h3>{feed.filter((item) => item.title.startsWith('FILE')).map((item) => <article className="diff-item" key={item.id}><b>{item.title}</b><time>{new Date(item.time).toLocaleTimeString([], { hour12:false })}</time><code>{item.diff || item.detail}</code></article>)}</section></>}</div></aside></div>}
      {lockedTarget && activeTab === '3d' && <button className="lock-indicator" onClick={()=>{sceneRef.current?.unlockAndResetCamera();setLockedTarget(null);setSelectedAgent(null);setSelectedFile(null);}}>LOCKED: {lockedTarget} · [R] RESET VIEW</button>}
      </>
    </main>
  );
}

function workingCount(snapshot: SnapshotMessage | null) { return snapshot?.agents.filter(a=>a.status==='working').length ?? 0; }

function AccessibleMap({ files, agents, errors, onFile, onAgent, onResolveError, onClearErrors, onExit }: { files: FileEntry[]; agents: AgentEntry[]; errors: ErrorRecord[]; onFile: (file: FileEntry) => void; onAgent: (agent: AgentEntry) => void; onResolveError: (id: string) => void; onClearErrors: () => void; onExit: () => void }) {
  const zones = ['medulla', 'cervical_clavicle', 'thoracic', 'cauda_equina'] as const;
  const zoneLabels: Record<(typeof zones)[number], string> = { medulla: 'MEDULLA', cervical_clavicle: 'CERVICAL / CLAVICLE', thoracic: 'THORACIC', cauda_equina: 'CAUDA EQUINA' };
  return <div className="accessible-map" aria-label="Accessible two dimensional workspace map"><div className="map-intro"><b>WORKSPACE TOPOLOGY / KEYBOARD ACCESS</b><span>Select a file or agent to focus the 3D stage when available.</span><button onClick={onExit}>RETURN TO 3D VIEW</button></div><div className="map-zones">{zones.map((zone) => { const zoneFiles = files.filter((file) => file.zone === zone); return <section className="map-zone" key={zone}><div className="map-zone-head"><b>{zoneLabels[zone]}</b><span>{zoneFiles.length} FILES</span></div><div className="map-node-list">{zoneFiles.length ? zoneFiles.slice(0,32).map((file) => <button className={`map-node file-node ${file.status}`} key={file.path} onClick={() => onFile(file)}><i />{file.path}</button>) : <span className="map-empty">NO NODES IN ZONE</span>}</div></section>; })}</div><section className="map-agents"><div className="map-zone-head"><b>AGENT SWARM / RUNNING TASKS</b><span>{agents.length} AGENTS</span></div><div className="map-node-list">{agents.length ? agents.map((agent) => <button className="map-node agent-node" key={agent.id} onClick={() => onAgent(agent)}><i className={statusClass(agent.status)} /><span>{agent.name}</span><small>{agent.task || agent.status.toUpperCase()}</small></button>) : <span className="map-empty">NO AGENTS RECEIVED</span>}</div></section><section className="map-agents"><div className="map-zone-head"><b>ACTIVE ERRORS</b><button onClick={onClearErrors}>[ CLEAR ALL ]</button></div><div className="map-node-list">{errors.length ? errors.map((error) => <article className="map-error" key={error.id}><b>{error.title}</b><small>{error.filePath ?? error.source.toUpperCase()}{error.line ? `:${error.line}` : ''} — {error.message}</small><button onClick={() => onResolveError(error.id)}>[ RESOLVE ]</button></article>) : <span className="map-empty">NO ACTIVE ERRORS</span>}</div></section></div>;
}
