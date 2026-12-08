import React, { useMemo, useState } from 'react';
import { Check, Copy, Download, FileCode2, Search } from 'lucide-react';

interface RepoFileMeta {
  path: string;
  sizeBytes: number;
  lines: number;
  sha256: string;
}

interface LoadedFile {
  path: string;
  content: string;
  bytes: number;
  lines: number;
  sha256: string;
}

interface Props {
  files: RepoFileMeta[];
  activeFile: LoadedFile | null;
  loadingFile: boolean;
  onSelectFile: (path: string) => void;
}

export const RepoExplorerSection: React.FC<Props> = ({
  files,
  activeFile,
  loadingFile,
  onSelectFile,
}) => {
  const [query, setQuery] = useState('');
  const [copied, setCopied] = useState(false);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return files;
    return files.filter((f) => f.path.toLowerCase().includes(q));
  }, [files, query]);

  const handleCopy = async () => {
    if (!activeFile) return;
    await navigator.clipboard.writeText(activeFile.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const handleDownloadCurrent = () => {
    if (!activeFile) return;
    const blob = new Blob([activeFile.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = activeFile.path.split('/').pop() || 'file.txt';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Nulzor-3M Repository & Colab Launchpad
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Browse all {files.length} files on disk with live SHA256 digests, or download the complete <code className="font-mono text-xs">nulzor-3m-repo.tar.gz</code> archive for Colab T4.
          </p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <a
            href="/api/download/colab"
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            colab_run.ipynb
          </a>
          <a
            href="/api/download/bundle"
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            nulzor-3m-repo.tar.gz
          </a>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* File List */}
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="p-3 border-b border-slate-200">
            <label htmlFor="repo-search" className="sr-only">
              Filter repository files
            </label>
            <div className="relative">
              <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                id="repo-search"
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter files (e.g. gdn2, train, test)..."
                className="w-full pl-9 pr-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
              />
            </div>
          </div>
          <div className="max-h-[600px] overflow-y-auto divide-y divide-slate-100">
            {filtered.map((f) => {
              const selected = activeFile?.path === f.path;
              return (
                <button
                  key={f.path}
                  type="button"
                  onClick={() => onSelectFile(f.path)}
                  className={`w-full text-left px-4 py-2.5 flex items-center justify-between gap-3 transition-colors cursor-pointer ${
                    selected ? 'bg-blue-50 text-blue-900' : 'hover:bg-slate-50 text-slate-800'
                  }`}
                >
                  <div className="min-w-0 flex items-center gap-2">
                    <FileCode2 className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                    <span className="font-mono text-xs truncate">{f.path}</span>
                  </div>
                  <span className="font-mono text-[11px] tabular-nums text-slate-400 shrink-0">
                    {f.lines}L
                  </span>
                </button>
              );
            })}
            {filtered.length === 0 && (
              <div className="p-6 text-center text-xs text-slate-500">No files match "{query}".</div>
            )}
          </div>
        </div>

        {/* File Viewer */}
        <div className="lg:col-span-8 bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3 bg-slate-50">
            <div className="min-w-0">
              <div className="font-mono text-xs font-semibold text-slate-900 truncate">
                {activeFile ? `nulzor/${activeFile.path}` : 'Select a file'}
              </div>
              {activeFile && (
                <div className="font-mono text-[11px] tabular-nums text-slate-500 mt-0.5 truncate">
                  {activeFile.lines} lines · {activeFile.bytes.toLocaleString()} bytes · sha256 {activeFile.sha256.slice(0, 16)}…
                </div>
              )}
            </div>
            {activeFile && (
              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={handleCopy}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-100 cursor-pointer whitespace-nowrap"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                  {copied ? 'Copied' : 'Copy'}
                </button>
                <button
                  type="button"
                  onClick={handleDownloadCurrent}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-100 cursor-pointer whitespace-nowrap"
                >
                  <Download className="w-3.5 h-3.5" />
                  Save File
                </button>
              </div>
            )}
          </div>
          <div className="max-h-[600px] overflow-auto bg-slate-950 text-slate-100">
            {loadingFile ? (
              <div className="p-6 text-xs font-mono text-slate-400">Loading file contents...</div>
            ) : activeFile ? (
              <pre className="p-5 text-xs font-mono leading-relaxed whitespace-pre">
                {activeFile.content}
              </pre>
            ) : (
              <div className="p-6 text-xs font-mono text-slate-400">Select a repository file to inspect.</div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
