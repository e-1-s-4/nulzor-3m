import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_TOGGLES,
  calculateDataMix,
  calculateParamBudget,
  computeLeaderboardIndices,
} from './nulzorMath';

test('default configuration yields exact 2,995,326 shipped params and 0 train-only', () => {
  const res = calculateParamBudget(DEFAULT_TOGGLES);
  assert.equal(res.shippedTotal, 2_995_326);
  assert.equal(res.trainOnlyTotal, 0);
  assert.equal(res.underBudget, true);
  assert.equal(res.exactDefaultMatch, true);
});

test('gdn_decay_bias adds exactly 864 params (2,996,190) and MTP adds 20,736 train-only', () => {
  const res = calculateParamBudget({ ...DEFAULT_TOGGLES, gdn_decay_bias: true, use_mtp: true });
  assert.equal(res.shippedTotal, 2_996_190);
  assert.equal(res.trainOnlyTotal, 20_736);
  assert.equal(res.underBudget, true);
});

test('data mix clean mode removes NC/SA sources and sums to 1.0 within each phase', () => {
  const clean = calculateDataMix('colab', 'clean');
  assert.equal(clean.declaredWeightsLicense, 'Apache-2.0');
  const stableSum = clean.stableSources.reduce((a, s) => a + s.effectiveWeight, 0);
  const decaySum = clean.decaySources.reduce((a, s) => a + s.effectiveWeight, 0);
  assert.ok(Math.abs(stableSum - 1.0) < 1e-6);
  assert.ok(Math.abs(decaySum - 1.0) < 1e-6);
  assert.equal(clean.stableSources.find((s) => s.name === 'wikipedia_en_lead')?.effectiveWeight, 0);
  assert.equal(clean.decaySources.find((s) => s.name === 'megascience')?.effectiveWeight, 0);
});

test('Open SLM Leaderboard N(x,k) matches AxiomicLabs/GPT-S3.1-3M published II (7.83)', () => {
  const idx = computeLeaderboardIndices({
    hellaswag: 28.25,
    arcEasy: 38.09,
    arcChallenge: 22.61,
    piqa: 59.19,
    arithmark: 24.53,
  });
  assert.ok(Math.abs(idx.weightedII - 7.8338) < 0.01);
});
