import React, { useMemo, useState } from 'react';
import {
  PRESET_TOKENS,
  calculateDataMix,
  computeLeaderboardIndices,
  type LicenseMode,
  type PresetKey,
} from '../lib/nulzorMath';

interface Props {
  initialPreset: PresetKey;
  initialLicenseMode: LicenseMode;
  onUpdateGate: (patch: { licenseMode?: LicenseMode; preset?: PresetKey }) => void;
}

export const DataEvalSection: React.FC<Props> = ({
  initialPreset,
  initialLicenseMode,
  onUpdateGate,
}) => {
  const [preset, setPreset] = useState<PresetKey>(initialPreset);
  const [licenseMode, setLicenseMode] = useState<LicenseMode>(initialLicenseMode);

  // Interactive Open SLM Leaderboard N(x,k) reference calculator (pre-seeded with published GPT-S3.1-3M baseline)
  const [hs, setHs] = useState('28.25');
  const [arcE, setArcE] = useState('38.09');
  const [arcC, setArcC] = useState('22.61');
  const [piqa, setPiqa] = useState('59.19');
  const [arith, setArith] = useState('24.53');

  const mix = useMemo(() => calculateDataMix(preset, licenseMode), [preset, licenseMode]);

  const idx = useMemo(() => {
    const parse = (v: string) => (Number.isFinite(Number(v)) ? Number(v) : 0);
    return computeLeaderboardIndices({
      hellaswag: parse(hs),
      arcEasy: parse(arcE),
      arcChallenge: parse(arcC),
      piqa: parse(piqa),
      arithmark: parse(arith),
    });
  }, [hs, arcE, arcC, piqa, arith]);

  const handlePresetChange = (next: PresetKey) => {
    setPreset(next);
    onUpdateGate({ preset: next });
  };

  const handleLicenseChange = (next: LicenseMode) => {
    setLicenseMode(next);
    onUpdateGate({ licenseMode: next });
  };

  return (
    <div className="space-y-8">
      <section>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Dataset Mix, Licensing & Evaluation Specification
        </h1>
        <p className="text-sm text-slate-600 mt-1">
          All 19 Hugging Face datasets verified HTTP 200 in M0. Phase ratios locked at 75.47% Stable / 22.64% Decay / 1.89% Distill.
        </p>
      </section>

      {/* Preset & License Controls */}
      <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="space-y-1.5">
            <div className="text-xs font-medium text-slate-500">Compute Track Preset (262,144 tok/step)</div>
            <div className="flex flex-wrap gap-1 p-1 bg-slate-100 rounded-lg">
              {(Object.keys(PRESET_TOKENS) as PresetKey[]).map((key) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => handlePresetChange(key)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                    preset === key ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {PRESET_TOKENS[key].label}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="text-xs font-medium text-slate-500">License Mode (Gate H3)</div>
            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg self-start">
              <button
                type="button"
                onClick={() => handleLicenseChange('full')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                  licenseMode === 'full' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                full · CC-BY-NC-SA-4.0
              </button>
              <button
                type="button"
                onClick={() => handleLicenseChange('clean')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                  licenseMode === 'clean' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                clean · Apache-2.0
              </button>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 border-t border-slate-100 pt-5">
          <div>
            <div className="text-xs text-slate-500">Total Token Budget</div>
            <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-0.5">
              {mix.totalTokens.toLocaleString()}
            </div>
            <div className="text-xs font-mono tabular-nums text-slate-500">
              ~{mix.totalSteps.toLocaleString()} steps · {mix.declaredWeightsLicense}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Phase 1: Stable (75.47%)</div>
            <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-0.5">
              {mix.phases.stableTokens.toLocaleString()}
            </div>
            <div className="text-xs font-mono tabular-nums text-slate-500">
              {mix.phases.stableSteps.toLocaleString()} steps · SPAB ON · MTP-2 0.2
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Phase 2: Decay (22.64%)</div>
            <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-0.5">
              {mix.phases.decayTokens.toLocaleString()}
            </div>
            <div className="text-xs font-mono tabular-nums text-slate-500">
              {mix.phases.decaySteps.toLocaleString()} steps · LR 1.0→0.1 · SPAB ON
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Phase 3: SPAB-Distill (1.89%)</div>
            <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-0.5">
              {mix.phases.distillTokens.toLocaleString()}
            </div>
            <div className="text-xs font-mono tabular-nums text-slate-500">
              {mix.phases.distillSteps.toLocaleString()} steps · KL T=2.0 · SPAB OFF
            </div>
          </div>
        </div>
      </section>

      {/* Stable & Decay Source Tables */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {[
          { title: 'Phase 1: Stable Mix (75.47%)', items: mix.stableSources, total: mix.phases.stableTokens },
          { title: 'Phase 2/3: Decay & Distill Mix (22.64% + 1.89%)', items: mix.decaySources, total: mix.phases.decayTokens },
        ].map((group) => (
          <div key={group.title} className="bg-white border border-slate-200 rounded-xl overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900">{group.title}</h2>
              <span className="font-mono text-xs tabular-nums text-slate-500">
                {group.total.toLocaleString()} tok
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                    <th className="py-2 px-4">Dataset</th>
                    <th className="py-2 px-3">License</th>
                    <th className="py-2 px-3 text-right">Share</th>
                    <th className="py-2 px-4 text-right">Tokens</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {group.items.map((s) => (
                    <tr key={s.name} className={s.effectiveWeight === 0 ? 'opacity-45 bg-slate-50' : ''}>
                      <td className="py-2 px-4">
                        <div className="font-mono text-slate-900">{s.repoId}</div>
                        <div className="text-slate-500">{s.config}</div>
                      </td>
                      <td className="py-2 px-3 font-mono text-slate-700 whitespace-nowrap">{s.license}</td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-900">
                        {(s.effectiveWeight * 100).toFixed(2)}%
                      </td>
                      <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-700">
                        {Math.round(group.total * s.effectiveWeight).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ))}
      </section>

      {/* Open SLM Leaderboard N(x,k) Reference Calculator */}
      <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Open SLM Leaderboard N(x, k) Reference Calculator
          </h2>
          <p className="text-xs text-slate-600 mt-1">
            Audited directly from <code className="font-mono">AxiomicLabs/Open_SLM_Leaderboard</code>:{' '}
            <code className="font-mono">N(score, chance) = 100 * (score - chance) / (100 - chance)</code>.
            Pre-filled with published <code className="font-mono">AxiomicLabs/GPT-S3.1-3M</code> target baseline (not Nulzor-3M results).
          </p>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-5 gap-4">
          {[
            { id: 'calc-hs', label: 'HellaSwag (chance 25)', val: hs, set: setHs },
            { id: 'calc-arce', label: 'ARC-Easy (chance 25)', val: arcE, set: setArcE },
            { id: 'calc-arcc', label: 'ARC-Challenge (chance 25)', val: arcC, set: setArcC },
            { id: 'calc-piqa', label: 'PIQA (chance 50)', val: piqa, set: setPiqa },
            { id: 'calc-am', label: 'ArithMark-3/4 (chance 25)', val: arith, set: setArith },
          ].map((f) => (
            <div key={f.id}>
              <label htmlFor={f.id} className="block text-xs font-medium text-slate-600 mb-1">
                {f.label}
              </label>
              <input
                id={f.id}
                type="number"
                step="0.01"
                value={f.val}
                onChange={(e) => f.set(e.target.value)}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums border border-slate-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
              />
            </div>
          ))}
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-6 gap-4 pt-3 border-t border-slate-100 text-xs">
          <div>
            <div className="text-slate-500">N(HellaSwag, 25)</div>
            <div className="text-base font-mono tabular-nums font-semibold text-slate-900">{idx.nHs.toFixed(2)}</div>
          </div>
          <div>
            <div className="text-slate-500">N(Mean ARC, 25)</div>
            <div className="text-base font-mono tabular-nums font-semibold text-slate-900">{idx.nArc.toFixed(2)}</div>
          </div>
          <div>
            <div className="text-slate-500">N(PIQA, 50)</div>
            <div className="text-base font-mono tabular-nums font-semibold text-slate-900">{idx.nPiqa.toFixed(2)}</div>
          </div>
          <div>
            <div className="text-slate-500">N(ArithMark, 25)</div>
            <div className="text-base font-mono tabular-nums font-semibold text-slate-900">{idx.nArith.toFixed(2)}</div>
          </div>
          <div>
            <div className="text-slate-500">3-Bench II</div>
            <div className="text-base font-mono tabular-nums font-semibold text-slate-900">{idx.threeBenchII.toFixed(2)}</div>
          </div>
          <div>
            <div className="text-slate-500">Weighted II (0.75×AM)</div>
            <div className="text-base font-mono tabular-nums font-bold text-blue-700">{idx.weightedII.toFixed(2)}</div>
          </div>
        </div>
      </section>
    </div>
  );
};
