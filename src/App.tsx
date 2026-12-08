import React, { useEffect, useState } from 'react';
import { ArchitectureSection } from './components/ArchitectureSection';
import { DataEvalSection } from './components/DataEvalSection';
import { OverviewSection, type OverviewData } from './components/OverviewSection';
import { RepoExplorerSection } from './components/RepoExplorerSection';
import type { LicenseMode, PresetKey } from './lib/nulzorMath';

type TabKey = 'overview' | 'architecture' | 'data' | 'repo';

interface LoadedFile {
  path: string;
  content: string;
  bytes: number;
  lines: number;
  sha256: string;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('overview');
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [verifying, setVerifying] = useState(false);
  const [verifyResult, setVerifyResult] = useState<{
    ok: boolean;
    durationMs?: number;
    testStdout?: string;
    testStderr?: string;
    error?: string;
  } | null>(null);

  const [activeFile, setActiveFile] = useState<LoadedFile | null>(null);
  const [loadingFile, setLoadingFile] = useState(false);

  const fetchOverview = async () => {
    try {
      const res = await fetch('/api/overview');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = (await res.json()) as OverviewData;
      setOverview(json);
      setLoadError(null);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Failed to load repository state');
    }
  };

  const fetchFile = async (relPath: string) => {
    setLoadingFile(true);
    try {
      const res = await fetch(`/api/file?path=${encodeURIComponent(relPath)}`);
      if (!res.ok) throw new Error(`Failed to load ${relPath}`);
      const json = (await res.json()) as LoadedFile;
      setActiveFile(json);
    } finally {
      setLoadingFile(false);
    }
  };

  useEffect(() => {
    fetchOverview();
    fetchFile('modeling_nulzor.py');
  }, []);

  const handleRunStaticVerify = async () => {
    setVerifying(true);
    try {
      const res = await fetch('/api/verify-static', { method: 'POST' });
      const json = await res.json();
      setVerifyResult(json);
    } catch (err) {
      setVerifyResult({
        ok: false,
        error: err instanceof Error ? err.message : 'Verification request failed',
      });
    } finally {
      setVerifying(false);
    }
  };

  const handleUpdateGate = async (patch: { licenseMode?: LicenseMode; preset?: PresetKey }) => {
    const res = await fetch('/api/gate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    });
    if (res.ok) {
      const json = await res.json();
      setOverview((prev) => (prev ? { ...prev, progress: json.progress } : prev));
    }
  };

  const handleOpenRepoFile = (relPath: string) => {
    setActiveTab('repo');
    fetchFile(relPath);
  };

  const navItems: Array<{ key: TabKey; label: string }> = [
    { key: 'overview', label: 'Overview' },
    { key: 'architecture', label: 'Architecture' },
    { key: 'data', label: 'Data & Eval' },
    { key: 'repo', label: 'Repository' },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-[#FAFAFA] text-slate-900">
      {/* Three-Zone Top Bar Contract */}
      <header className="sticky top-0 z-20 bg-white/95 backdrop-blur border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4 md:gap-8">
          <a
            href="#overview"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('overview');
            }}
            className="font-display text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            Nulzor-3M
          </a>

          <nav aria-label="Primary Navigation" className="hidden md:flex items-center gap-6">
            {navItems.map((item) => (
              <button
                key={item.key}
                type="button"
                onClick={() => setActiveTab(item.key)}
                className={`py-2 text-sm font-medium transition-colors cursor-pointer whitespace-nowrap shrink-0 border-b-2 ${
                  activeTab === item.key
                    ? 'text-slate-900 border-blue-600'
                    : 'text-slate-600 border-transparent hover:text-slate-900'
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>

          <div className="shrink-0">
            <a
              href="/api/download/bundle"
              className="inline-flex items-center justify-center px-4 py-2 text-xs font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
            >
              Download Bundle
            </a>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6 sm:py-8">
        <nav aria-label="Mobile Navigation" className="grid grid-cols-4 gap-1 p-1 bg-slate-100 rounded-lg mb-6 md:hidden">
          {navItems.map((item) => (
            <button
              key={item.key}
              type="button"
              onClick={() => setActiveTab(item.key)}
              className={`min-h-[40px] px-2 py-2 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap text-center ${
                activeTab === item.key
                  ? 'bg-white text-slate-900 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {item.label}
            </button>
          ))}
        </nav>
        {loadError && (
          <div className="bg-red-50 border border-red-200 text-red-800 rounded-xl p-4 text-sm">
            Unable to load Nulzor-3M repository metadata: {loadError}
          </div>
        )}

        {!overview && !loadError && (
          <div className="space-y-4">
            <div className="h-8 w-72 bg-slate-200 rounded animate-pulse" />
            <div className="h-44 w-full bg-slate-100 rounded-xl animate-pulse" />
          </div>
        )}

        {overview && activeTab === 'overview' && (
          <OverviewSection
            data={overview}
            verifying={verifying}
            verifyResult={verifyResult}
            onRunStaticVerify={handleRunStaticVerify}
            onUpdateGate={handleUpdateGate}
            onOpenRepoFile={handleOpenRepoFile}
          />
        )}

        {overview && activeTab === 'architecture' && <ArchitectureSection />}

        {overview && activeTab === 'data' && (
          <DataEvalSection
            initialPreset={overview.progress.preset}
            initialLicenseMode={overview.progress.license_mode}
            onUpdateGate={handleUpdateGate}
          />
        )}

        {overview && activeTab === 'repo' && (
          <RepoExplorerSection
            files={overview.files}
            activeFile={activeFile}
            loadingFile={loadingFile}
            onSelectFile={fetchFile}
          />
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="max-w-7xl mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <span>Nulzor-3M · Raw PyTorch Sub-3M SLM Repository</span>
          <span className="font-mono tabular-nums">
            2,995,326 shipped params · Colab T4 sm75 target
          </span>
        </div>
      </footer>
    </div>
  );
}
