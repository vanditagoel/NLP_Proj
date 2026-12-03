import fs from 'node:fs';
import path from 'node:path';
import Papa from 'papaparse';
import {
  LABELS,
  TRANSFORMER_SPECS,
  downloadHfVocabTokens,
  trainTransformerOnSplits,
} from '../server_transformer.ts';
import type { StanceLabel } from '../server_transformer.ts';

interface SplitRow {
  text?: string;
  label?: string;
  language?: string;
}

function loadSplit(filePath: string): SplitRow[] {
  if (!fs.existsSync(filePath)) {
    throw new Error(`Missing split CSV: ${filePath}`);
  }
  return Papa.parse<SplitRow>(fs.readFileSync(filePath, 'utf-8'), {
    header: true,
    skipEmptyLines: true,
  }).data;
}

async function main() {
  const rootDir = process.cwd();
  const splitsDir = path.join(rootDir, 'data', 'splits');
  const runtimeModelsDir = path.join(rootDir, 'models', 'vercel_runtime');
  const hfVocabCacheDir = path.join(rootDir, 'models', '_hf_vocabs');

  fs.mkdirSync(runtimeModelsDir, { recursive: true });

  const trainRows = loadSplit(path.join(splitsDir, 'climate_train.csv'));
  const valRows = loadSplit(path.join(splitsDir, 'climate_validation.csv'));
  const testRows = loadSplit(path.join(splitsDir, 'climate_test.csv'));

  const trainTexts = trainRows.map((r) => String(r.text || ''));
  const trainLabels = trainRows.map((r) => (r.label as StanceLabel) || 'None');
  const valTexts = valRows.map((r) => String(r.text || ''));
  const valLabels = valRows.map((r) => (r.label as StanceLabel) || 'None');
  const testTexts = testRows.map((r) => String(r.text || ''));
  const testLabels = testRows.map((r) => (r.label as StanceLabel) || 'None');

  const requestedKeys = process.argv.slice(2).filter((k) => k in TRANSFORMER_SPECS);
  const modelKeys = requestedKeys.length > 0 ? requestedKeys : Object.keys(TRANSFORMER_SPECS);

  for (const key of modelKeys) {
    const spec = TRANSFORMER_SPECS[key];
    const outDir = path.join(runtimeModelsDir, key);
    if (
      fs.existsSync(path.join(outDir, 'config.json')) &&
      fs.existsSync(path.join(outDir, 'weights.bin')) &&
      !process.argv.includes('--force')
    ) {
      console.log(`[${key}] Already present in ${outDir}; skipping (pass --force to retrain).`);
      continue;
    }

    console.log(`\nTraining lightweight runtime checkpoint for ${spec.name}...`);
    const hfVocab = await downloadHfVocabTokens(spec, hfVocabCacheDir);
    const res = trainTransformerOnSplits(
      spec,
      hfVocab,
      trainTexts,
      trainLabels,
      valTexts,
      valLabels,
      outDir
    );

    let correct = 0;
    for (let i = 0; i < testTexts.length; i++) {
      const probs = res.model.predictProba(testTexts[i]);
      let best: StanceLabel = 'Favour';
      let bestVal = -1;
      for (const lbl of LABELS) {
        if (probs[lbl] > bestVal) {
          bestVal = probs[lbl];
          best = lbl;
        }
      }
      if (best === testLabels[i]) correct += 1;
    }
    const testAcc = ((correct / Math.max(1, testTexts.length)) * 100).toFixed(2);
    console.log(
      `[${key}] Saved to ${outDir} | val_macro_f1=${res.best_val_macro_f1} | test_acc=${testAcc}% | time=${res.training_seconds}s`
    );
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
