export interface ArchitectureToggles {
  use_gdn2: boolean;
  use_attn_res: boolean;
  use_unet: boolean;
  use_smear: boolean;
  use_bigram: boolean;
  use_abacus: boolean;
  use_cope: boolean;
  use_xsa: boolean;
  use_vres: boolean;
  use_x0_lambda: boolean;
  use_qk_gain: boolean;
  gdn_decay_bias: boolean;
  use_mtp: boolean;
  use_spab: boolean;
}

export const DEFAULT_TOGGLES: ArchitectureToggles = {
  use_gdn2: true,
  use_attn_res: true,
  use_unet: true,
  use_smear: true,
  use_bigram: true,
  use_abacus: true,
  use_cope: true,
  use_xsa: true,
  use_vres: true,
  use_x0_lambda: true,
  use_qk_gain: true,
  gdn_decay_bias: false,
  use_mtp: false,
  use_spab: false,
};

export interface ParamBreakdownRow {
  key: string;
  label: string;
  formula: string;
  params: number;
  shipped: boolean;
}

export function calculateParamBudget(toggles: ArchitectureToggles): {
  rows: ParamBreakdownRow[];
  shippedTotal: number;
  trainOnlyTotal: number;
  underBudget: boolean;
  exactDefaultMatch: boolean;
} {
  const d = 144;
  const vocab = 4096;
  const layers = 8;
  const ffn = 352;
  const nGdn = toggles.use_gdn2 ? 6 : 0;
  const nGqa = toggles.use_gdn2 ? 2 : 8;

  const perGdn = 8 * d * d + 3 * d * 4 + d + (toggles.gdn_decay_bias ? d : 0);
  const perGqa = d * 144 + 2 * d * 48 + 2 * d * d + 2 * 48;

  const rows: ParamBreakdownRow[] = [
    {
      key: 'emb',
      label: 'Token Embeddings (tied LM head)',
      formula: '4,096 × 144 (counted once)',
      params: vocab * d,
      shipped: true,
    },
    {
      key: 'gdn2',
      label: `${nGdn}× Gated DeltaNet-2`,
      formula: toggles.gdn_decay_bias
        ? `${nGdn} × (8×144² + 3×144×4 + 144 + 144 bias)`
        : `${nGdn} × (8×144² + 3×144×4 + 144)`,
      params: nGdn * perGdn,
      shipped: true,
    },
    {
      key: 'gqa',
      label: `${nGqa}× Gated GQA (3Q:1KV)`,
      formula: `${nGqa} × (144² + 2×144×48 + 2×144² + 96 QK-norm)`,
      params: nGqa * perGqa,
      shipped: true,
    },
    {
      key: 'swiglu',
      label: '8× SwiGLU MLPs',
      formula: '8 × (3 × 144 × 352)',
      params: layers * 3 * d * ffn,
      shipped: true,
    },
    {
      key: 'rmsnorm',
      label: 'RMSNorm (16 block + 1 final)',
      formula: '17 × 144 (fp32)',
      params: (2 * layers + 1) * d,
      shipped: true,
    },
    {
      key: 'attn_res',
      label: 'Full Attention Residuals',
      formula: '17 × (144 query + 144 key gamma)',
      params: toggles.use_attn_res ? 17 * 2 * d : 0,
      shipped: true,
    },
    {
      key: 'unet',
      label: 'U-Net Cross-Layer Skips',
      formula: '2 × 144 (0→6, 1→7)',
      params: toggles.use_unet ? 2 * d : 0,
      shipped: true,
    },
    {
      key: 'smear',
      label: 'SmearGate',
      formula: '144 (init -3.0)',
      params: toggles.use_smear ? d : 0,
      shipped: true,
    },
    {
      key: 'bigram',
      label: 'BigramHash',
      formula: '1,024×16 + 16×144',
      params: toggles.use_bigram ? 1024 * 16 + 16 * d : 0,
      shipped: true,
    },
    {
      key: 'abacus',
      label: 'Abacus Digit-Run',
      formula: '32×16 + 16×144',
      params: toggles.use_abacus ? 32 * 16 + 16 * d : 0,
      shipped: true,
    },
    {
      key: 'cope',
      label: `CoPE (${nGqa} GQA layers)`,
      formula: `${nGqa} × (144 × 3)`,
      params: toggles.use_cope ? nGqa * d * 3 : 0,
      shipped: true,
    },
    {
      key: 'vres',
      label: 'Value Residuals',
      formula: '8 scalars (init 0.0)',
      params: toggles.use_vres ? layers : 0,
      shipped: true,
    },
    {
      key: 'qkgain',
      label: 'QK-Gain',
      formula: `${nGqa} × 3 Q-heads (init 5.0)`,
      params: toggles.use_qk_gain ? nGqa * 3 : 0,
      shipped: true,
    },
    {
      key: 'x0',
      label: 'x0 Residual Lambdas',
      formula: '8 blocks × 2 scalars (init 0.0)',
      params: toggles.use_x0_lambda ? 2 * layers : 0,
      shipped: true,
    },
    {
      key: 'mtp',
      label: 'MTP-2 Adapter (training-only, stripped)',
      formula: '144 × 144',
      params: toggles.use_mtp ? d * d : 0,
      shipped: false,
    },
    {
      key: 'spab',
      label: 'SPAB Per-Head Scales + 4M fp16 PMI Buffer (stripped)',
      formula: `${nGqa} × 3 scales (table frozen non-param)`,
      params: toggles.use_spab ? nGqa * 3 : 0,
      shipped: false,
    },
  ];

  const shippedTotal = rows.filter((r) => r.shipped).reduce((acc, r) => acc + r.params, 0);
  const trainOnlyTotal = rows.filter((r) => !r.shipped).reduce((acc, r) => acc + r.params, 0);

  return {
    rows,
    shippedTotal,
    trainOnlyTotal,
    underBudget: shippedTotal < 3_000_000,
    exactDefaultMatch: shippedTotal === 2_995_326,
  };
}

export type PresetKey = 'smoke' | 'colab-fast-500m' | 'colab-fast' | 'colab' | 'record';
export type LicenseMode = 'full' | 'clean';

export interface DataSourceItem {
  name: string;
  phase: 'stable' | 'decay';
  repoId: string;
  config: string;
  weight: number;
  license: string;
  restricted: boolean;
}

export const PRESET_TOKENS: Record<PresetKey, { label: string; tokens: number; note: string }> = {
  smoke: { label: 'smoke (50M)', tokens: 50_000_000, note: 'M5 smoke run & end-to-end verify' },
  'colab-fast-500m': { label: 'colab-fast (0.5B)', tokens: 500_000_000, note: 'Fast fallback preset' },
  'colab-fast': { label: 'colab-fast (1B)', tokens: 1_000_000_000, note: 'Single-day Colab preset' },
  colab: { label: 'colab (3B default)', tokens: 3_000_000_000, note: 'Default Colab T4 preset' },
  record: { label: 'record (26.5B doc-only)', tokens: 26_500_000_000, note: 'Documentation-only multi-GPU track' },
};

const BASE_STABLE: DataSourceItem[] = [
  { name: 'climbmix', phase: 'stable', repoId: 'karpathy/climbmix-400b-shuffle', config: 'default', weight: 0.30, license: 'MIT', restricted: false },
  { name: 'txt360_v2', phase: 'stable', repoId: 'IFM/TxT360-v2', config: 'web-high-medium', weight: 0.20, license: 'CC-BY-4.0', restricted: false },
  { name: 'cosmopedia_v2', phase: 'stable', repoId: 'HuggingFaceTB/smollm-corpus', config: 'cosmopedia-v2', weight: 0.12, license: 'ODC-By-1.0', restricted: false },
  { name: 'fineweb_edu', phase: 'stable', repoId: 'HuggingFaceFW/fineweb-edu', config: 'sample-10BT (score>=3)', weight: 0.10, license: 'ODC-By-1.0', restricted: false },
  { name: 'ultra_fineweb', phase: 'stable', repoId: 'openbmb/Ultra-FineWeb', config: 'default', weight: 0.08, license: 'Apache-2.0', restricted: false },
  { name: 'finemath_4plus', phase: 'stable', repoId: 'HuggingFaceTB/finemath', config: 'finemath-4plus', weight: 0.06, license: 'ODC-By-1.0', restricted: false },
  { name: 'finephrase', phase: 'stable', repoId: 'HuggingFaceFW/finephrase', config: 'all', weight: 0.05, license: 'ODC-By-1.0', restricted: false },
  { name: 'open_web_math', phase: 'stable', repoId: 'open-web-math/open-web-math', config: 'default', weight: 0.03, license: 'ODC-By-1.0', restricted: false },
  { name: 'webinstruct_sub', phase: 'stable', repoId: 'TIGER-Lab/WebInstructSub', config: 'default', weight: 0.02, license: 'Apache-2.0', restricted: false },
  { name: 'tinystories', phase: 'stable', repoId: 'roneneldan/TinyStories', config: 'default', weight: 0.02, license: 'CDLA-Sharing-1.0', restricted: false },
  { name: 'wikipedia_en_lead', phase: 'stable', repoId: 'wikimedia/wikipedia', config: '20231101.en (lead)', weight: 0.02, license: 'CC-BY-SA-3.0', restricted: true },
];

const BASE_DECAY: DataSourceItem[] = [
  { name: 'cosmopedia_wikihow', phase: 'decay', repoId: 'HuggingFaceTB/cosmopedia', config: 'wikihow', weight: 0.20, license: 'Apache-2.0', restricted: false },
  { name: 'openmath_instruct2', phase: 'decay', repoId: 'nvidia/OpenMathInstruct-2', config: 'default', weight: 0.18, license: 'CC-BY-4.0', restricted: false },
  { name: 'cosmopedia_openstax_stanford', phase: 'decay', repoId: 'HuggingFaceTB/cosmopedia', config: 'openstax + stanford', weight: 0.12, license: 'Apache-2.0', restricted: false },
  { name: 'orca_math', phase: 'decay', repoId: 'microsoft/orca-math-word-problems-200k', config: 'default', weight: 0.08, license: 'MIT', restricted: false },
  { name: 'finemath_4plus_decay', phase: 'decay', repoId: 'HuggingFaceTB/finemath', config: 'finemath-4plus', weight: 0.08, license: 'ODC-By-1.0', restricted: false },
  { name: 'synth_digit_arith', phase: 'decay', repoId: 'local/python-verified-arithmetic', config: 'generated', weight: 0.08, license: 'MIT', restricted: false },
  { name: 'ultradata_math', phase: 'decay', repoId: 'openbmb/UltraData-Math', config: 'UltraData-Math-L2-preview', weight: 0.06, license: 'Apache-2.0', restricted: false },
  { name: 'megascience', phase: 'decay', repoId: 'MegaScience/MegaScience', config: 'default', weight: 0.08, license: 'CC-BY-NC-SA-4.0', restricted: true },
  { name: 'fineweb_edu_decay', phase: 'decay', repoId: 'HuggingFaceFW/fineweb-edu', config: 'sample-10BT', weight: 0.06, license: 'ODC-By-1.0', restricted: false },
  { name: 'numina_cot', phase: 'decay', repoId: 'project-numina/NuminaMath-CoT', config: 'default', weight: 0.03, license: 'Apache-2.0', restricted: false },
  { name: 'tinystories_decay', phase: 'decay', repoId: 'roneneldan/TinyStories', config: 'default', weight: 0.03, license: 'CDLA-Sharing-1.0', restricted: false },
];

export function calculateDataMix(preset: PresetKey, licenseMode: LicenseMode) {
  const totalTokens = PRESET_TOKENS[preset].tokens;
  const stableTokens = Math.round(totalTokens * 0.7547);
  const decayTokens = Math.round(totalTokens * 0.2264);
  const distillTokens = totalTokens - stableTokens - decayTokens;
  const totalSteps = Math.ceil(totalTokens / 262_144);

  const normalizeSources = (list: DataSourceItem[]) => {
    const active = licenseMode === 'clean' ? list.filter((s) => !s.restricted) : list;
    const sumW = active.reduce((acc, s) => acc + s.weight, 0);
    return list.map((s) => ({
      ...s,
      effectiveWeight: licenseMode === 'clean' && s.restricted ? 0 : s.weight / sumW,
    }));
  };

  return {
    preset,
    licenseMode,
    declaredWeightsLicense: licenseMode === 'full' ? 'CC-BY-NC-SA-4.0' : 'Apache-2.0',
    totalTokens,
    totalSteps,
    phases: {
      stableTokens,
      decayTokens,
      distillTokens,
      stableSteps: Math.round(totalSteps * 0.7547),
      decaySteps: Math.round(totalSteps * 0.2264),
      distillSteps: totalSteps - Math.round(totalSteps * 0.7547) - Math.round(totalSteps * 0.2264),
    },
    stableSources: normalizeSources(BASE_STABLE),
    decaySources: normalizeSources(BASE_DECAY),
  };
}

export function chanceNormalize(scorePct: number, chancePct: number): number {
  return (100 * (scorePct - chancePct)) / (100 - chancePct);
}

export function computeLeaderboardIndices(scores: {
  hellaswag: number;
  arcEasy: number;
  arcChallenge: number;
  piqa: number;
  arithmark: number;
}) {
  const nHs = chanceNormalize(scores.hellaswag, 25);
  const combinedArc = (scores.arcEasy + scores.arcChallenge) / 2;
  const nArc = chanceNormalize(combinedArc, 25);
  const nPiqa = chanceNormalize(scores.piqa, 50);
  const nArith = chanceNormalize(scores.arithmark, 25);

  const threeBenchII = (nHs + nArc + nPiqa) / 3;
  const weightedII = (nHs + nArc + nPiqa + 0.75 * nArith) / 3.75;

  return {
    nHs,
    nArc,
    nPiqa,
    nArith,
    threeBenchII,
    weightedII,
  };
}
