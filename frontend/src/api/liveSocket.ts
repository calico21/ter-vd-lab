/**
 * src/api/liveSocket.ts
 *
 * Dual-mode WebSocket manager for /api/v1/live/ws:
 * - Mock mode: controlled interval replay of live_sample frames (Play/Pause).
 * - Live API mode: native WebSocket connection to VITE_WS_URL or window.location /api/v1/live/ws.
 */

import type { LapSummary, LiveTelemetryPacket, LiveWsMessage } from '../types/api.ts';
import { getMockStore, isMockMode } from './client.ts';

export interface LiveSocketCallbacks {
  onFrame: (pkt: LiveTelemetryPacket) => void;
  onLapCompleted?: (lap: LapSummary) => void;
  onStatusChange?: (connected: boolean) => void;
}

export class LiveTelemetrySocket {
  private ws: WebSocket | null = null;
  private mockTimer: number | null = null;
  private callbacks: LiveSocketCallbacks;
  private mockPlaying = false;
  private closed = false;

  constructor(callbacks: LiveSocketCallbacks) {
    this.callbacks = callbacks;
  }

  private getWsUrl(): string {
    const envUrl = (import.meta.env.VITE_WS_URL as string | undefined)?.trim();
    if (envUrl) return envUrl;
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${proto}//${window.location.host}/api/v1/live/ws`;
  }

  connect(autoPlayMock = false): void {
    this.disconnect();
    this.closed = false;

    if (isMockMode()) {
      this.callbacks.onStatusChange?.(true);
      this.mockPlaying = autoPlayMock;
      if (autoPlayMock) {
        this.startMockTimer();
      }
      return;
    }

    try {
      const ws = new WebSocket(this.getWsUrl());
      this.ws = ws;
      ws.onopen = () => {
        if (!this.closed) this.callbacks.onStatusChange?.(true);
      };
      ws.onclose = () => {
        if (!this.closed) this.callbacks.onStatusChange?.(false);
      };
      ws.onerror = () => {
        if (!this.closed) this.callbacks.onStatusChange?.(false);
      };
      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(String(evt.data)) as LiveWsMessage;
          if (msg.type === 'frame' && msg.data) {
            this.callbacks.onFrame(msg.data);
          } else if (msg.type === 'lap_completed' && msg.data) {
            this.callbacks.onLapCompleted?.(msg.data);
          }
        } catch {
          // Ignore malformed WS packets
        }
      };
    } catch {
      this.callbacks.onStatusChange?.(false);
    }
  }

  setMockPlaying(playing: boolean): void {
    this.mockPlaying = playing;
    if (!isMockMode()) return;
    if (playing) {
      this.startMockTimer();
    } else if (this.mockTimer !== null) {
      window.clearInterval(this.mockTimer);
      this.mockTimer = null;
    }
  }

  isMockPlaying(): boolean {
    return this.mockPlaying;
  }

  private startMockTimer(): void {
    if (this.mockTimer !== null) return;
    // Controlled 12 Hz preview cadence so UI & software WebGL stay crisp and smooth
    this.mockTimer = window.setInterval(async () => {
      if (this.closed || !this.mockPlaying) return;
      try {
        const store = await getMockStore();
        const pkt = store.nextMockLiveFrame();
        this.callbacks.onFrame(pkt);
      } catch {
        // ignore
      }
    }, 85);
  }

  disconnect(): void {
    this.closed = true;
    this.mockPlaying = false;
    if (this.mockTimer !== null) {
      window.clearInterval(this.mockTimer);
      this.mockTimer = null;
    }
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // ignore
      }
      this.ws = null;
    }
  }
}
