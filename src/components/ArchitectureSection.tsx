import React, { useMemo, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import {
  DEFAULT_TOGGLES,
  calculateParamBudget,
  type ArchitectureToggles,
} from '../lib/nulzorMath';

const TOGGLE_LABELS: Array<{ key: keyof ArchitectureToggles; label: string; note: string }> = [
  { key: 'use_gdn2', label: 'GDN-2 Hybrid (6 GDN2 + 2 GQA)', note: 'Off converts all 8 layers to GQA' },
  { key: 'use_attn_res', label: 'Full Attention Residuals', note: '17 learned softmax depth aggregations' },
  { key: 'use_unet', label: 'U-Net Skips (0→6, 1→7)', note: '288 gated residual params' },
  { key: 'use_smear', label: 'SmearGate', note: '144 doc-masked shift gate' },
  { key: 'use_bigram', label: 'BigramHash', note: '1,024×16 → 144 (18,688)' },
  { key: 'use_abacus', label: 'Abacus Digit-Run', note: '32×16 → 144 at digit tokens (2,816)' },
  { key: 'use_cope', label: 'CoPE Partial RoPE', note: '144 → 3 gates on GQA layers (864)' },
  { key: 'use_xsa', label: 'Exclusive Self Attention (XSA)', note: 'Parameter-free orthogonal value projection' },
  { key: 'use_vres', label: 'Value Residuals', note: '8 layer scalars (init 0.0)' },
  { key: 'use_x0_lambda', label: 'x0 Residual Lambdas', note: '16 block scalars (init 0.0)' },
  { key: 'use_qk_gain', label: 'QK-Gain', note: '6 Q-head multipliers (init 5.0)' },
  { key: 'gdn_decay_bias', label: 'GDN-2 Decay Bias (H1 off)', note: '+864 params; requires H1 approval' },
  { key: 'use_mtp', label: 'MTP-2 Head (train-only)', note: '+20,736 during Phase 1–2; stripped at export' },
  { key: 'use_spab', label: 'SPAB 4M PMI (train-only)', note: '+6 scales + 4M fp16 buffer; stripped at export' },
];

const LAYER_SEQUENCE = [
  { idx: 0, type: 'GDN-2', note: 'v0 source · U-Net y0 source' },
  { idx: 1, type: 'GDN-2', note: 'v0 residual · U-Net y1 source' },
  { idx: 2, type: 'GDN-2', note: 'v0 residual' },
  { idx: 3, type: 'Gated GQA', note: 'CoPE + XSA · v3 source' },
  { idx: 4, type: 'GDN-2', note: 'v0 residual' },
  { idx: 5, type: 'GDN-2', note: 'v0 residual' },
  { idx: 6, type: 'GDN-2', note: 'v0 residual · receives U-Net y0' },
  { idx: 7, type: 'Gated GQA', note: 'CoPE + XSA · v3 residual · receives U-Net y1' },
];

export const ArchitectureSection: React.FC = () => {
  const [toggles, setToggles] = useState<ArchitectureToggles>(DEFAULT_TOGGLES);
  const budget = useMemo(() => calculateParamBudget(toggles), [toggles]);

  const toggleKey = (key: keyof ArchitectureToggles) => {
    setToggles((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const budgetPct = Math.min(100, (budget.shippedTotal / 3_000_000) * 100);

  return (
    <div className="space-y-8">
      <section className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Architecture & Parameter Budget Verifier
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Interactive mirror of <code className="font-mono text-xs">NulzorConfig.expected_param_breakdown()</code>.
            Enforces INV-01 (&lt; 3,000,000 shipped, exactly 2,995,326 under default config).
          </p>
        </div>
        <button
          type="button"
          onClick={() => setToggles(DEFAULT_TOGGLES)}
          className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 cursor-pointer whitespace-nowrap shrink-0 self-start"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          Reset Default Config
        </button>
      </section>

      {/* Budget Summary Strip */}
      <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div>
            <div className="text-xs text-slate-500">Shipped Inference Parameters</div>
            <div className="text-3xl font-bold font-mono tabular-nums text-slate-900 mt-1">
              {budget.shippedTotal.toLocaleString()}
            </div>
            <div className={`text-xs font-medium mt-1 ${budget.underBudget ? 'text-emerald-700' : 'text-red-700'}`}>
              {budget.exactDefaultMatch
                ? 'INV-01 Exact Match (2,995,326)'
                : budget.underBudget
                  ? `Under 3,000,000 cap (${(3_000_000 - budget.shippedTotal).toLocaleString()} headroom)`
                  : 'Exceeds 3,000,000 shipped budget'}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Training-Only Parameters (Stripped)</div>
            <div className="text-3xl font-bold font-mono tabular-nums text-slate-900 mt-1">
              {budget.trainOnlyTotal.toLocaleString()}
            </div>
            <div className="text-xs text-slate-500 mt-1">
              0 shipped at export (MTP-2 + SPAB stripped in Phase 3)
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Backbone Geometry</div>
            <div className="text-sm font-mono tabular-nums text-slate-900 mt-2">
              d=144 · L=8 · ctx=1024 · vocab=4096 · FFN=352
            </div>
            <div className="text-xs text-slate-500 mt-1">
              GDN2 3×48 · GQA 3Q:1KV×48 · Partial RoPE 24/48 · Softcap 15
            </div>
          </div>
        </div>

        <div className="w-full bg-slate-100 h-2 rounded-full overflow-hidden">
          <div
            className={`h-full transition-all duration-200 ${budget.underBudget ? 'bg-blue-600' : 'bg-red-600'}`}
            style={{ width: `${budgetPct}%` }}
          />
        </div>
      </section>

      {/* 8-Layer Block Sequence */}
      <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
        <h2 className="text-base font-semibold text-slate-900">Decoder Layer Topology ([GDN2, GDN2, GDN2, GQA] × 2)</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {LAYER_SEQUENCE.map((layer) => {
            const effectiveType = !toggles.use_gdn2 && layer.type === 'GDN-2' ? 'Gated GQA (ablated)' : layer.type;
            return (
              <div key={layer.idx} className="border border-slate-200 rounded-lg p-3.5 bg-slate-50/40">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs font-semibold text-slate-500">Block {layer.idx}</span>
                  <span className={`text-xs font-semibold ${
                    layer.type === 'Gated GQA' ? 'text-blue-700' : 'text-slate-800'
                  }`}>
                    {effectiveType}
                  </span>
                </div>
                <div className="text-xs text-slate-600 mt-1.5">{layer.note}</div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Interactive Toggle Grid + Manifest Table */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <h2 className="text-base font-semibold text-slate-900">NulzorConfig Ablation Toggles</h2>
          <div className="divide-y divide-slate-100">
            {TOGGLE_LABELS.map((item) => {
              const checked = toggles[item.key];
              return (
                <label
                  key={item.key}
                  className="py-2.5 flex items-start justify-between gap-4 cursor-pointer"
                >
                  <div>
                    <div className="text-sm font-medium text-slate-900">{item.label}</div>
                    <div className="text-xs text-slate-500">{item.note}</div>
                  </div>
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => toggleKey(item.key)}
                    aria-label={item.label}
                    className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                  />
                </label>
              );
            })}
          </div>
        </div>

        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between">
            <h2 className="text-base font-semibold text-slate-900">Per-Group Parameter Manifest</h2>
            <span className="font-mono text-xs tabular-nums text-slate-500">
              {budget.shippedTotal.toLocaleString()} shipped
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
                  <th className="py-2.5 px-5">Component</th>
                  <th className="py-2.5 px-4">Derivation</th>
                  <th className="py-2.5 px-5 text-right">Parameters</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs">
                {budget.rows.map((row) => (
                  <tr key={row.key} className={!row.shipped ? 'bg-slate-50/70 text-slate-500' : ''}>
                    <td className="py-2.5 px-5 font-medium text-slate-900">{row.label}</td>
                    <td className="py-2.5 px-4 font-mono text-slate-600">{row.formula}</td>
                    <td className="py-2.5 px-5 text-right font-mono tabular-nums font-semibold text-slate-900">
                      {row.params.toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
};
