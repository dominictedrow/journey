import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { HealthSummary, TabId, TradingMode } from "./types";
import { useLogStream } from "./hooks/useLogStream";
import { TopBar } from "./components/TopBar";
import { HomeView } from "./views/HomeView";
import { PortfolioView } from "./views/PortfolioView";
import { HealthView } from "./views/HealthView";
import { QuantModelsView } from "./views/QuantModelsView";

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>("home");
  const [mode, setMode] = useState<TradingMode>("portfolio");
  const modeManualRef = useRef(false);
  const [health, setHealth] = useState<HealthSummary | null>(null);
  const [profile, setProfile] = useState<string>("paper");
  const [layoutVersion, setLayoutVersion] = useState<number>(0);
  const { logs, connected } = useLogStream(400);

  const handleToggleMode = useCallback((next: TradingMode) => {
    modeManualRef.current = true;
    setMode(next);
  }, []);

  const handleResetLayout = useCallback(() => {
    try {
      const toRemove: string[] = [];
      for (let i = 0; i < window.localStorage.length; i++) {
        const key = window.localStorage.key(i);
        if (key && key.includes("qt-layout-")) {
          toRemove.push(key);
        }
      }
      toRemove.forEach((k) => window.localStorage.removeItem(k));
    } catch {
      // ignore storage errors
    }
    setLayoutVersion((v) => v + 1);
  }, []);

  const refreshHealth = useCallback(() => {
    api
      .healthSummary()
      .then((res) => setHealth(res))
      .catch(() => {});
  }, []);

  useEffect(() => {
    let active = true;
    refreshHealth();
    api
      .portfolioSummary()
      .then((res) => {
        if (!active) return;
        if (res.profile) setProfile(res.profile);
        if (!modeManualRef.current && res.mode === "day_trading") {
          setMode("day_trading");
        }
      })
      .catch(() => {});

    const id = window.setInterval(refreshHealth, 12000);
    return () => {
      active = false;
      window.clearInterval(id);
    };
  }, [refreshHealth]);

  return (
    <div className="h-screen w-screen flex flex-col bg-[#030508] text-[#E2E8F0] overflow-hidden">
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        mode={mode}
        onToggleMode={handleToggleMode}
        health={health}
        profile={profile}
        onResetLayout={handleResetLayout}
      />

      <main key={layoutVersion} className="flex-1 min-h-0 overflow-hidden">
        {activeTab === "home" && <HomeView logs={logs} wsConnected={connected} />}
        {activeTab === "portfolio" && <PortfolioView mode={mode} />}
        {activeTab === "health" && (
          <HealthView
            logs={logs}
            connected={connected}
            health={health}
            onRefreshHealth={refreshHealth}
          />
        )}
        {activeTab === "models" && <QuantModelsView />}
      </main>
    </div>
  );
}

export default App;
