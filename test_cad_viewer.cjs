// Exercise the real local CAD import and reconstruction UI using an isolated library.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { spawn, execFileSync } = require('node:child_process');
const { chromium } = require('playwright-core');

(async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'axis-cad-test-'));
  const python = process.env.PYTHON || path.join(__dirname, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  const source = path.join(root, 'pipe.ifc');
  let server, browser;
  try {
    execFileSync(python, ['-c', 'from test_cad_catalog import write_pipe; import sys; write_pipe(sys.argv[1])', source], { cwd: __dirname });
    server = spawn(python, ['app.py', '--port', '0', '--catalog', path.join(root, 'catalog')],
      { cwd: __dirname, env: { ...process.env, OMP_NUM_THREADS: '2', OPENBLAS_NUM_THREADS: '2' } });
    server.stderr.on('data', data => process.stderr.write(data));
    const address = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('Server did not start')), 20000);
      server.stdout.on('data', data => {
        const match = /http:\/\/127\.0\.0\.1:\d+/.exec(data.toString());
        if (match) { clearTimeout(timer); resolve(match[0]); }
      });
      server.on('error', error => { clearTimeout(timer); reject(error); });
      server.on('exit', code => { clearTimeout(timer); reject(new Error('Server exited: '+code)); });
    });
    browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, args: ['--enable-unsafe-swiftshader'] });
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(address + '/?import=1');
    await page.click('#cadPanel summary');
    await page.setInputFiles('#cadFile', source);
    await page.waitForFunction(() => document.getElementById('cadCount').textContent.includes('1'));
    assert.match(await page.innerText('#cadParts'), /Hollow test pipe/);
    await page.click('#workshop');
    await page.waitForFunction(() => document.getElementById('jobState').textContent === 'Готово', { }, { timeout: 120000 });
    const result = await page.evaluate(() => {
      const object = data.objects.find(o => o.cad);
      if (!object) throw Error('No catalog part in reconstruction');
      select(object.id);
      return { matched: data.catalog.matched, neural: data.neural, vertices: objectVertices(object).length,
        triangles: object.cad.faces.length };
    });
    assert.ok(result.matched >= 2);
    assert.ok(result.neural);
    assert.equal(result.vertices, result.triangles * 12);
    assert.ok(await page.evaluate(() => drawables.some(o => o.variant === 'edges' && o.count > 0)));
    await page.click('[data-panel="layerSection"]');
    await page.selectOption('#appearanceMode', 'classes');
    assert.ok(await page.evaluate(() => document.body.classList.contains('class-colors')));
    await page.selectOption('#appearanceMode', 'edges');
    assert.match(await page.innerText('#info'), /CAD · Hollow test pipe/);
    assert.match(await page.innerText('#jobStatus'), /CAD · /);
    assert.deepEqual(errors, []);
    console.log('CAD viewer checks passed');
  } finally {
    if (browser) await browser.close();
    if (server) {
      server.kill();
      if (server.exitCode === null) await new Promise(resolve => server.once('exit', resolve));
    }
    await fs.rm(root, { recursive: true, force: true });
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
