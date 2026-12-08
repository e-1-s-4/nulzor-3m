import express from 'express';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { execFile, spawn } from 'node:child_process';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';

const execFileAsync = promisify(execFile);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = __dirname;
const NULZOR_DIR = path.resolve(ROOT_DIR, 'nulzor');

interface FileEntry {
  path: string;
  sizeBytes: number;
  lines: number;
  sha256: string;
}

function walkNulzorFiles(dir: string, base: string = ''): FileEntry[] {
  if (!fs.existsSync(dir)) return [];
  const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
  const out: FileEntry[] = [];
  for (const ent of entries) {
    if (ent.name === '__pycache__' || ent.name === '.pytest_cache' || ent.name.startsWith('.git')) continue;
    const full = path.join(dir, ent.name);
    const rel = base ? `${base}/${ent.name}` : ent.name;
    if (ent.isDirectory()) {
      out.push(...walkNulzorFiles(full, rel));
    } else if (ent.isFile()) {
      const buf = fs.readFileSync(full);
      const sha256 = crypto.createHash('sha256').update(buf).digest('hex');
      const lines = buf.toString('utf8').split('\n').length;
      out.push({ path: rel, sizeBytes: buf.length, lines, sha256 });
    }
  }
  return out;
}

function resolveSafeNulzorPath(relPath: string): string | null {
  const cleaned = relPath.replace(/^\/+/, '');
  const resolved = path.resolve(NULZOR_DIR, cleaned);
  if (!resolved.startsWith(NULZOR_DIR + path.sep) && resolved !== NULZOR_DIR) {
    return null;
  }
  return resolved;
}

async function createServer() {
  const app = express();
  app.use(express.json());

  app.get('/api/overview', (_req, res) => {
    try {
      const progressPath = path.join(NULZOR_DIR, 'PROGRESS.json');
      const paramPath = path.join(NULZOR_DIR, 'records', 'param_report.json');
      const trainCfgPath = path.join(NULZOR_DIR, 'records', 'training_config.json');

      const progress = fs.existsSync(progressPath) ? JSON.parse(fs.readFileSync(progressPath, 'utf8')) : null;
      const paramReport = fs.existsSync(paramPath) ? JSON.parse(fs.readFileSync(paramPath, 'utf8')) : null;
      const trainingConfig = fs.existsSync(trainCfgPath) ? JSON.parse(fs.readFileSync(trainCfgPath, 'utf8')) : null;
      const files = walkNulzorFiles(NULZOR_DIR);

      res.json({
        progress,
        paramReport,
        trainingConfig,
        files,
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load repository overview' });
    }
  });

  app.get('/api/file', (req, res) => {
    const rel = typeof req.query.path === 'string' ? req.query.path : '';
    const resolved = resolveSafeNulzorPath(rel);
    if (!resolved || !fs.existsSync(resolved) || !fs.statSync(resolved).isFile()) {
      res.status(404).json({ error: 'File not found' });
      return;
    }
    const buf = fs.readFileSync(resolved);
    const content = buf.toString('utf8');
    res.json({
      path: rel,
      content,
      bytes: buf.length,
      lines: content.split('\n').length,
      sha256: crypto.createHash('sha256').update(buf).digest('hex'),
    });
  });

  app.post('/api/gate', (req, res) => {
    try {
      const { licenseMode, preset } = req.body ?? {};
      const progressPath = path.join(NULZOR_DIR, 'PROGRESS.json');
      const progress = JSON.parse(fs.readFileSync(progressPath, 'utf8'));

      if (licenseMode === 'full' || licenseMode === 'clean') {
        progress.license_mode = licenseMode;
        progress.weights_license = licenseMode === 'full' ? 'CC-BY-NC-SA-4.0' : 'Apache-2.0';
        progress.human_gates.H3 = {
          status: 'confirmed_in_workbench',
          selected_mode: licenseMode,
          note:
            licenseMode === 'full'
              ? 'Full prescribed mix selected; weights declared CC BY-NC-SA 4.0.'
              : 'Clean permissive mix selected; NC/SA sources excluded and shares redistributed for Apache-2.0.',
        };
      }

      const presetBudgets: Record<string, number> = {
        smoke: 50_000_000,
        'colab-fast-500m': 500_000_000,
        'colab-fast': 1_000_000_000,
        colab: 3_000_000_000,
        record: 26_500_000_000,
      };
      if (typeof preset === 'string' && preset in presetBudgets) {
        progress.preset = preset;
        progress.token_budget = presetBudgets[preset];
      }

      fs.writeFileSync(progressPath, JSON.stringify(progress, null, 2) + '\n', 'utf8');
      res.json({ ok: true, progress });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to update PROGRESS.json' });
    }
  });

  app.post('/api/verify-static', async (_req, res) => {
    try {
      const start = Date.now();
      const compileRes = await execFileAsync(
        'python3',
        [
          '-c',
          'import compileall, sys; ok = compileall.compile_dir("nulzor", quiet=1); sys.exit(0 if ok else 1)',
        ],
        { cwd: ROOT_DIR, timeout: 15000 }
      );
      const testRes = await execFileAsync(
        'python3',
        ['nulzor/tests/test_static_pure_py.py', '-v'],
        { cwd: ROOT_DIR, timeout: 15000 }
      );
      res.json({
        ok: true,
        durationMs: Date.now() - start,
        compileStdout: compileRes.stdout,
        testStdout: testRes.stdout,
        testStderr: testRes.stderr,
      });
    } catch (err: unknown) {
      const e = err as { message?: string; stdout?: string; stderr?: string };
      res.status(500).json({
        ok: false,
        error: e.message ?? 'Verification failed',
        stdout: e.stdout ?? '',
        stderr: e.stderr ?? '',
      });
    }
  });

  app.get('/api/download/colab', (_req, res) => {
    const nbPath = path.join(NULZOR_DIR, 'colab_run.ipynb');
    if (!fs.existsSync(nbPath)) {
      res.status(404).send('colab_run.ipynb not found');
      return;
    }
    res.download(nbPath, 'colab_run.ipynb');
  });

  app.get('/api/download/bundle', (_req, res) => {
    res.setHeader('Content-Type', 'application/gzip');
    res.setHeader('Content-Disposition', 'attachment; filename="nulzor-3m-repo.tar.gz"');
    const tar = spawn('tar', ['--exclude=__pycache__', '--exclude=.pytest_cache', '-czf', '-', 'nulzor'], {
      cwd: ROOT_DIR,
    });
    tar.stdout.pipe(res);
    tar.stderr.on('data', (chunk) => {
      console.error('tar stderr:', chunk.toString());
    });
    tar.on('error', () => {
      if (!res.headersSent) res.status(500).end('Archive error');
    });
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(ROOT_DIR, 'dist');
    app.use(express.static(distDir));
    app.get('/{*splat}', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const port = Number(process.env.PORT) || 3000;
  app.listen(port, '0.0.0.0', () => {
    console.log(`Nulzor-3M workbench listening on http://localhost:${port}`);
  });
}

createServer();
