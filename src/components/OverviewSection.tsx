import React from 'react';
import { CheckCircle2, Clock, Play, Terminal } from 'lucide-react';
import type { LicenseMode, PresetKey } from '../lib/nulzorMath';

export interface OverviewData {
  progress: {
    project: string;
    license_mode: LicenseMode;
    weights_license: string;
    preset: PresetKey;
    token_budget: number;
    shipped_params_exact: number;
    environment_note: string;
    human_gates: Record<string, { status: string; note: string; selected_mode?: string }>;
    milestones: Record<string, { name: string; status: string; verification: string }>;
  };
  files: Array<{ path: string; sizeBytes: number; lines: number; sha256: string }>;
}

interface Props {
  data: OverviewData;
  verifying: boolean;
  verifyResult: { ok: boolean; durationMs?: number; testStdout?: string; testStderr?: string; error?: string } | null;
  onRunStaticVerify: () => void;
  onUpdateGate: (patch: { licenseMode?: LicenseMode; preset?: PresetKey }) => void;
  onOpenRepoFile: (path: string) => void;
}

const ACCEPTANCE_TESTS = [
  { id: 1, name: 'param_count', milestone: 'M3', localStatus: 'Unit-tested (pure math)', colabStatus: 'Pending PyTorch T4', criterion: 'Stripped model == 2,995,326 (< 3M), 0 MTP/SPAB tensors' },
  { id: 2, name: 'gradcheck', milestone: 'M3', localStatus: 'Implemented', colabStatus: 'Pending PyTorch T4', criterion: 'Per custom module fp64 finite-diff rel err <= 1e-5' },
  { id: 3, name: 'gdn2_parity', milestone: 'M3', localStatus: 'Implemented', colabStatus: 'Pending PyTorch T4', criterion: 'Sequential vs chunked <= 1e-4 (fp32), <= 5e-3 (fp16)' },
  { id: 4, name: 'doc_isolation', milestone: 'M3', localStatus: 'Implemented', colabStatus: 'Pending PyTorch T4', criterion: 'Mutate doc1: doc2 max diff <= 1e-6; EOS->BOS loss mask == 0' },
  { id: 5, name: 'decode_cache_parity', milestone: 'M3', localStatus: 'Implemented', colabStatus: 'Pending PyTorch T4', criterion: 'Prefill + stepwise decode vs full forward <= 1e-5' },
  { id: 6, name: 'overfit', milestone: 'M4', localStatus: 'Implemented', colabStatus: 'Pending PyTorch T4', criterion: 'Fixed tiny batch loss < 0.05 within 300 steps' },
  { id: 7, name: 'muon_fp16_safety', milestone: 'M4', localStatus: 'Implemented', colabStatus: 'Pending PyTorch T4', criterion: '200 fp16 steps 0 NaN/Inf; inf-grad skips both optimizers' },
  { id: 8, name: 'tokenizer', milestone: 'M1', localStatus: 'Implemented', colabStatus: 'Pending Colab Run', criterion: 'Roundtrip; digits 0..9 isolated with/without leading space' },
  { id: 9, name: 'decontam', milestone: 'M1', localStatus: 'Unit-tested (stdlib)', colabStatus: 'Pending Full Corpus', criterion: '100% coverage; positive-control detected; >2% alarm' },
  { id: 10, name: 'resume_equivalence', milestone: 'M4', localStatus: 'Implemented', colabStatus: 'Pending PyTorch T4', criterion: 'CPU bitwise exact; T4 <= 1e-5 with exact offset & RNG' },
  { id: 11, name: 'ablation_smoke', milestone: 'M3', localStatus: 'Implemented', colabStatus: 'Pending PyTorch T4', criterion: 'Every NulzorConfig toggle builds & runs finite steps' },
  { id: 12, name: 'export_eval_publish', milestone: 'M5/M7', localStatus: 'Unit-tested (secret_scan)', colabStatus: 'Pending HF Dry-Run', criterion: 'trust_remote_code reload, clean-room pull, secret_scan clean' },
  { id: 13, name: 'init_sanity', milestone: 'M3', localStatus: 'Implemented', colabStatus: 'Pending PyTorch T4', criterion: 'Initial CE within +-0.1 of ln(4096) = 8.3178' },
  { id: 14, name: 'batch_invariance', milestone: 'M3/M7', localStatus: 'Implemented', colabStatus: 'Pending PyTorch T4', criterion: 'Batched padded vs unbatched loglikelihood <= 1e-4' },
];

export const OverviewSection: React.FC<Props> = ({
  data,
  verifying,
  verifyResult,
  onRunStaticVerify,
  onUpdateGate,
  onOpenRepoFile,
}) => {
  const { progress, files } = data;
  const milestoneEntries = Object.entries(progress.milestones);

  return (
    <div className="space-y-10">
      {/* Hero Summary */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        <div className="lg:col-span-8 space-y-4">
          <div className="text-xs font-medium text-slate-500 flex flex-wrap items-center gap-2">
            <span>Sub-3M Hybrid Decoder</span>
            <span aria-hidden="true">·</span>
            <span>Raw PyTorch</span>
            <span aria-hidden="true">·</span>
            <span>Colab T4 (sm75, fp16)</span>
            <span aria-hidden="true">·</span>
            <span className="font-mono tabular-nums">{files.length} repository files</span>
          </div>
          <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 max-w-2xl text-balance">
            Nulzor-3M Engineering & Verification Workbench
          </h1>
          <p className="text-[15px] leading-relaxed text-slate-600 max-w-2xl">
            Complete raw-PyTorch implementation of the 8-layer hybrid Gated DeltaNet-2 and Gated-GQA decoder
            with Full Attention Residuals, CoPE, XSA, Abacus, BigramHash, SmearGate, Muon, and SPAB distillation.
            Local verification covers specification audits, exact parameter math, and pure-Python logic; GPU and
            full-corpus milestones execute directly via <code className="text-xs bg-slate-100 px-1.5 py-0.5 rounded">colab_run.ipynb</code>.
          </p>
          <div className="flex flex-wrap items-center gap-3 pt-2">
            <button
              type="button"
              onClick={onRunStaticVerify}
              disabled={verifying}
              className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 disabled:opacity-60 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <Play className="w-4 h-4" />
              {verifying ? 'Running Python Checks...' : 'Run Static Verification'}
            </button>
            <a
              href="/api/download/colab"
              className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
            >
              Download colab_run.ipynb
            </a>
            <button
              type="button"
              onClick={() => onOpenRepoFile('SPEC_AUDIT.md')}
              className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              Read SPEC_AUDIT.md
            </button>
          </div>
        </div>

        {/* Key Invariants Summary */}
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <h2 className="text-sm font-semibold text-slate-900">Baseline Invariants</h2>
          <dl className="divide-y divide-slate-100 text-sm">
            <div className="py-2.5 flex items-center justify-between gap-4">
              <dt className="text-slate-500">Shipped Parameters</dt>
              <dd className="font-mono font-semibold tabular-nums text-slate-900">
                {progress.shipped_params_exact.toLocaleString()}
              </dd>
            </div>
            <div className="py-2.5 flex items-center justify-between gap-4">
              <dt className="text-slate-500">Active Preset</dt>
              <dd className="font-mono tabular-nums text-slate-900">
                {progress.preset} ({(progress.token_budget / 1e9).toFixed(2)}B)
              </dd>
            </div>
            <div className="py-2.5 flex items-center justify-between gap-4">
              <dt className="text-slate-500">Weights License (H3)</dt>
              <dd className="font-mono text-slate-900">{progress.weights_license}</dd>
            </div>
            <div className="py-2.5 flex items-center justify-between gap-4">
              <dt className="text-slate-500">T4 Compute Status</dt>
              <dd className="text-amber-700 font-medium">Awaiting Colab T4</dd>
            </div>
          </dl>
        </div>
      </section>

      {/* Live Verification Output Drawer */}
      {verifyResult && (
        <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
          <div className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
              <Terminal className="w-4 h-4 text-slate-600" />
              <span>
                Static Python Verification {verifyResult.ok ? 'Passed' : 'Failed'}
                {verifyResult.durationMs ? ` (${verifyResult.durationMs} ms)` : ''}
              </span>
            </div>
            <span className={`text-xs font-medium ${verifyResult.ok ? 'text-emerald-700' : 'text-red-700'}`}>
              {verifyResult.ok ? 'Unit-tested · py_compile + 5 stdlib tests' : 'Failed'}
            </span>
          </div>
          <pre className="text-xs font-mono bg-slate-950 text-slate-100 p-4 rounded-lg overflow-x-auto leading-relaxed">
            {(verifyResult.testStderr || verifyResult.testStdout || verifyResult.error || '').trim()}
          </pre>
        </section>
      )}

      {/* Human Gates (H1-H4) */}
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="p-6 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">Human Gate Controls (H1–H4)</h2>
            <p className="text-sm text-slate-500">
              Decisions persist directly to <code className="font-mono text-xs">nulzor/PROGRESS.json</code>.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg self-start">
            <button
              type="button"
              onClick={() => onUpdateGate({ licenseMode: 'full' })}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                progress.license_mode === 'full'
                  ? 'bg-white text-slate-900 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              H3: full (CC BY-NC-SA 4.0)
            </button>
            <button
              type="button"
              onClick={() => onUpdateGate({ licenseMode: 'clean' })}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                progress.license_mode === 'clean'
                  ? 'bg-white text-slate-900 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              H3: clean (Apache-2.0)
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 divide-y md:divide-y-0 md:divide-x divide-slate-200">
          {Object.entries(progress.human_gates).map(([gate, info]) => (
            <div key={gate} className="p-5 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-semibold text-slate-900">Gate {gate}</span>
                <span className="text-xs font-medium text-slate-500">{info.status.replace(/_/g, ' ')}</span>
              </div>
              <p className="text-xs text-slate-600 leading-relaxed">{info.note}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Milestones M0-M8 */}
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">Milestone Ledger (M0–M8)</h2>
            <p className="text-sm text-slate-500">Honest reporting per INV-08: local static checks vs Colab T4 GPU execution.</p>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
                <th className="py-3 px-6">Milestone</th>
                <th className="py-3 px-4">Scope</th>
                <th className="py-3 px-4">Current Status</th>
                <th className="py-3 px-6">Verification Evidence</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {milestoneEntries.map(([id, m]) => {
                const isDoneCpu = m.status === 'completed_cpu' || m.status === 'completed_static' || m.status === 'unit_tested';
                const isCpuPassedPendingT4 = m.status === 'cpu_passed_pending_t4' || m.status === 'unit_tested_pending_full_run';
                const isImpl = m.status.startsWith('implemented');
                const badgeClass = isDoneCpu
                  ? 'text-emerald-700'
                  : isCpuPassedPendingT4
                  ? 'text-blue-700'
                  : isImpl
                  ? 'text-blue-700'
                  : 'text-amber-700';
                const label =
                  m.status === 'completed_cpu'
                    ? 'Completed (CPU)'
                    : m.status === 'unit_tested'
                    ? 'Unit-Tested (CPU)'
                    : m.status === 'cpu_passed_pending_t4'
                    ? 'CPU Passed · Pending T4'
                    : m.status === 'unit_tested_pending_full_run'
                    ? 'Unit-Tested · Pending T4 Run'
                    : isImpl
                    ? 'Implemented'
                    : 'Pending T4 GPU';
                return (
                  <tr key={id} className="hover:bg-slate-50/70">
                    <td className="py-3 px-6 font-mono font-semibold text-slate-900 whitespace-nowrap">{id}</td>
                    <td className="py-3 px-4 font-medium text-slate-900">{m.name}</td>
                    <td className="py-3 px-4 whitespace-nowrap">
                      <span className={`inline-flex items-center gap-1.5 text-xs font-medium ${badgeClass}`}>
                        {isDoneCpu || isCpuPassedPendingT4 ? (
                          <CheckCircle2 className="w-3.5 h-3.5" />
                        ) : (
                          <Clock className="w-3.5 h-3.5" />
                        )}
                        {label}
                      </span>
                    </td>
                    <td className="py-3 px-6 text-slate-600 text-xs leading-relaxed">{m.verification}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Acceptance Tests 1-14 */}
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">Acceptance Test Suite (Tests 1–14)</h2>
            <p className="text-sm text-slate-500">
              Implemented in <code className="font-mono text-xs">nulzor/tests/test_nulzor.py</code> and{' '}
              <code className="font-mono text-xs">test_static_pure_py.py</code>.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onOpenRepoFile('tests/test_nulzor.py')}
            className="text-xs font-medium text-blue-600 hover:underline cursor-pointer whitespace-nowrap"
          >
            Inspect test_nulzor.py
          </button>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
                <th className="py-2.5 px-6">#</th>
                <th className="py-2.5 px-4">Test</th>
                <th className="py-2.5 px-4">Gate</th>
                <th className="py-2.5 px-4">Local Status</th>
                <th className="py-2.5 px-4">Colab T4 Status</th>
                <th className="py-2.5 px-6">Pass Criterion</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-xs">
              {ACCEPTANCE_TESTS.map((t) => (
                <tr key={t.id} className="hover:bg-slate-50/70">
                  <td className="py-2.5 px-6 font-mono tabular-nums text-slate-500">{t.id}</td>
                  <td className="py-2.5 px-4 font-mono font-medium text-slate-900">{t.name}</td>
                  <td className="py-2.5 px-4 font-mono text-slate-600">{t.milestone}</td>
                  <td className="py-2.5 px-4 font-medium text-emerald-700 whitespace-nowrap">{t.localStatus}</td>
                  <td className="py-2.5 px-4 text-amber-700 whitespace-nowrap">{t.colabStatus}</td>
                  <td className="py-2.5 px-6 text-slate-600">{t.criterion}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
