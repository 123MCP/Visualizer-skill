import type {
  AgentUpdateEvent,
  FileEvent,
  PingMessage,
  PongMessage,
  ProcessUpdateEvent,
  QuotaUpdateEvent,
  SnapshotMessage,
  VisualizerWSHandlers,
  WSConnectionState,
} from './types.ts';

const DEFAULT_FALLBACK_WS_URL = 'ws://localhost:4173/ws';
const BASE_RECONNECT_DELAY_MS = 500;
const MAX_RECONNECT_DELAY_MS = 15_000;
const PING_INTERVAL_MS = 5_000;

function nowMonotonicMs(): number {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

/**
 * Resolves the WebSocket endpoint from the current browser origin, falling back
 * to the local visualizer backend URL when running headlessly (e.g. Node 26).
 */
export function resolveDefaultWSUrl(): string {
  if (typeof window !== 'undefined' && window.location && window.location.host) {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${protocol}//${window.location.host}/ws`;
  }
  return DEFAULT_FALLBACK_WS_URL;
}

/**
 * Resilient WebSocket client for the visualizer backend with exponential backoff
 * reconnection, 5-second ping/pong latency measurement, and idempotent cleanup.
 */
export class VisualizerWSClient {
  private handlers: VisualizerWSHandlers;
  private readonly url: string;
  private ws: WebSocket | null = null;
  private status: WSConnectionState = 'disconnected';
  private destroyed = false;
  private manualDisconnect = false;
  private reconnectAttempts = 0;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private pingTimer: ReturnType<typeof setInterval> | null = null;
  private pendingPingClientTs: number | null = null;
  private pendingPingPerfMs = 0;

  constructor(handlers: VisualizerWSHandlers = {}, url?: string) {
    this.handlers = handlers;
    this.url = url && url.trim().length > 0 ? url.trim() : resolveDefaultWSUrl();
  }

  public getStatus(): WSConnectionState {
    return this.status;
  }

  public getUrl(): string {
    return this.url;
  }

  public connect(): void {
    if (this.destroyed) {
      return;
    }

    this.manualDisconnect = false;
    this.clearReconnectTimer();

    if (typeof WebSocket === 'undefined') {
      this.setStatus('disconnected');
      return;
    }

    const readyConnecting = typeof WebSocket.CONNECTING === 'number' ? WebSocket.CONNECTING : 0;
    const readyOpen = typeof WebSocket.OPEN === 'number' ? WebSocket.OPEN : 1;

    if (this.ws && (this.ws.readyState === readyConnecting || this.ws.readyState === readyOpen)) {
      return;
    }

    this.setStatus(this.reconnectAttempts > 0 ? 'reconnecting' : 'connecting');

    let socket: WebSocket;
    try {
      socket = new WebSocket(this.url);
    } catch {
      this.scheduleReconnect();
      return;
    }

    this.ws = socket;

    socket.onopen = (): void => {
      if (this.ws !== socket || this.destroyed || this.manualDisconnect) {
        return;
      }
      this.reconnectAttempts = 0;
      this.setStatus('connected');
      this.startPingLoop();
      this.sendPing();
    };

    socket.onmessage = (event: MessageEvent): void => {
      if (this.ws !== socket || this.destroyed) {
        return;
      }
      if (typeof event.data !== 'string') {
        return;
      }
      let parsed: unknown;
      try {
        parsed = JSON.parse(event.data);
      } catch {
        return;
      }
      this.dispatchMessage(parsed);
    };

    socket.onerror = (): void => {
      if (this.ws !== socket || this.destroyed) {
        return;
      }
      // Browser WebSocket transitions to onclose after error; if a minimal mock does not,
      // avoid duplicate reconnect timers by letting onclose drive scheduling.
    };

    socket.onclose = (): void => {
      if (this.ws !== socket) {
        return;
      }
      this.stopPingLoop();
      this.ws = null;
      this.pendingPingClientTs = null;

      if (this.destroyed || this.manualDisconnect) {
        this.setStatus('disconnected');
        return;
      }

      this.scheduleReconnect();
    };
  }

  public disconnect(): void {
    this.manualDisconnect = true;
    this.reconnectAttempts = 0;
    this.pendingPingClientTs = null;
    this.clearTimers();

    const socket = this.ws;
    this.ws = null;
    if (socket) {
      socket.onopen = null;
      socket.onmessage = null;
      socket.onerror = null;
      socket.onclose = null;
      const readyConnecting = typeof WebSocket !== 'undefined' && typeof WebSocket.CONNECTING === 'number' ? WebSocket.CONNECTING : 0;
      const readyOpen = typeof WebSocket !== 'undefined' && typeof WebSocket.OPEN === 'number' ? WebSocket.OPEN : 1;
      try {
        if (socket.readyState === readyConnecting || socket.readyState === readyOpen) {
          socket.close(1000, 'client_disconnect');
        }
      } catch {
        // Ignore close failures during teardown
      }
    }

    this.setStatus('disconnected');
  }

  public destroy(): void {
    if (this.destroyed) {
      return;
    }
    this.destroyed = true;
    this.disconnect();
    this.handlers = {};
  }

  public sendPing(): void {
    if (this.destroyed || !this.ws) {
      return;
    }
    const readyOpen = typeof WebSocket !== 'undefined' && typeof WebSocket.OPEN === 'number' ? WebSocket.OPEN : 1;
    if (this.ws.readyState !== readyOpen) {
      return;
    }

    const clientTs = Date.now();
    this.pendingPingClientTs = clientTs;
    this.pendingPingPerfMs = nowMonotonicMs();

    const payload: PingMessage = {
      type: 'ping',
      clientTs,
    };

    try {
      this.ws.send(JSON.stringify(payload));
    } catch {
      // Ignore transient socket send failures; onclose will handle reconnect
    }
  }

  private setStatus(next: WSConnectionState): void {
    if (this.status === next) {
      return;
    }
    this.status = next;
    this.handlers.onStatusChange?.(next);
  }

  private startPingLoop(): void {
    this.stopPingLoop();
    this.pingTimer = setInterval(() => {
      this.sendPing();
    }, PING_INTERVAL_MS);
  }

  private stopPingLoop(): void {
    if (this.pingTimer !== null) {
      clearInterval(this.pingTimer);
      this.pingTimer = null;
    }
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private clearTimers(): void {
    this.clearReconnectTimer();
    this.stopPingLoop();
  }

  private scheduleReconnect(): void {
    this.clearReconnectTimer();
    if (this.destroyed || this.manualDisconnect) {
      this.setStatus('disconnected');
      return;
    }

    this.setStatus('reconnecting');
    const exp = Math.min(this.reconnectAttempts, 10);
    const delayMs = Math.min(BASE_RECONNECT_DELAY_MS * Math.pow(2, exp), MAX_RECONNECT_DELAY_MS);
    this.reconnectAttempts += 1;

    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (!this.destroyed && !this.manualDisconnect) {
        this.connect();
      }
    }, delayMs);
  }

  private dispatchMessage(raw: unknown): void {
    if (!isRecord(raw) || typeof raw.type !== 'string') {
      return;
    }

    switch (raw.type) {
      case 'snapshot': {
        this.handlers.onSnapshot?.(raw as unknown as SnapshotMessage);
        break;
      }
      case 'file_added':
      case 'file_modified':
      case 'file_removed': {
        this.handlers.onFileEvent?.(raw as unknown as FileEvent);
        break;
      }
      case 'agent_update': {
        this.handlers.onAgentUpdate?.(raw as unknown as AgentUpdateEvent);
        break;
      }
      case 'process_update': {
        this.handlers.onProcessUpdate?.(raw as unknown as ProcessUpdateEvent);
        break;
      }
      case 'quota_update': {
        this.handlers.onQuotaUpdate?.(raw as unknown as QuotaUpdateEvent);
        break;
      }
      case 'error_added':
      case 'error_resolved':
      case 'errors_cleared': {
        this.handlers.onErrorEvent?.(raw as Parameters<NonNullable<VisualizerWSHandlers['onErrorEvent']>>[0]);
        break;
      }
      case 'pong': {
        const pong = raw as unknown as PongMessage;
        if (typeof pong.clientTs === 'number' && Number.isFinite(pong.clientTs)) {
          let latencyMs: number;
          if (this.pendingPingClientTs !== null && pong.clientTs === this.pendingPingClientTs) {
            latencyMs = Math.max(0, Math.round(nowMonotonicMs() - this.pendingPingPerfMs));
          } else {
            latencyMs = Math.max(0, Math.round(Date.now() - pong.clientTs));
          }
          this.pendingPingClientTs = null;
          this.handlers.onLatency?.(latencyMs);
        }
        break;
      }
      default:
        break;
    }
  }
}
