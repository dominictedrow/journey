import { useEffect, useRef, useState } from "react";
import type { LogEntry } from "../types";

export function useLogStream(maxLines = 400) {
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [connected, setConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    let alive = true;
    let timer: number | null = null;
    let delayMs = 2000;
    const cap = Math.max(1, maxLines);

    const connect = () => {
      if (!alive) return;
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${proto}//${window.location.host}/ws/logs`);
      wsRef.current = ws;

      ws.onopen = () => {
        if (!alive) return;
        delayMs = 2000;
        setConnected(true);
      };
      ws.onmessage = (ev) => {
        if (!alive) return;
        try {
          const payload = JSON.parse(ev.data) as { type: string; entries?: LogEntry[] };
          if (!Array.isArray(payload.entries)) return;
          if (payload.type === "backlog") {
            setLogs(payload.entries.slice(-cap));
          } else if (payload.type === "append") {
            setLogs((prev) => [...prev, ...payload.entries!].slice(-cap));
          }
        } catch {
          // ignore malformed messages
        }
      };
      ws.onclose = () => {
        if (!alive) return;
        setConnected(false);
        const wait = delayMs;
        delayMs = Math.min(delayMs * 2, 15_000);
        timer = window.setTimeout(connect, wait);
      };
      ws.onerror = () => {
        ws.close();
      };
    };

    connect();
    return () => {
      alive = false;
      if (timer != null) window.clearTimeout(timer);
      wsRef.current?.close();
    };
  }, [maxLines]);

  return { logs, connected };
}
