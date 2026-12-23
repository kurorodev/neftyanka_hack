// Optional browser smoke test. Run with Node.js and playwright-core, see README.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const { chromium } = require('playwright-core');

async function checkViewer(browser) {
  const page = await browser.newPage({
    viewport: { width: 1280, height: 720 },
    hasTouch: true,
    reducedMotion: 'reduce',
  });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.setDefaultTimeout(7000);
  const click = selector => page.click(selector);
  const tab = name => click('[data-panel="' + name + '"]');
  const escape = () => page.keyboard.press('Escape');
  // The fixture is generated in memory from the same model data as the app.
  const template = await fs.readFile(path.join(__dirname, 'workspace.ui'), 'utf8');
  const config = execFileSync(process.env.OSBIM_PYTHON||'python3',['-B','-c',`
from pathlib import Path
import numpy as np, laspy, json
from scan_to_bim import scene_config
from semantics import assign
from scan_context import appearance
d=json.loads(Path('Sample-workshop.json').read_text())
p=laspy.read('Sample-workshop.laz').xyz-d['origin']
_,labels,_=assign(p,d['objects'],np.array(d['basis']))
print(json.dumps(scene_config(d,p,Path('Sample-workshop.ifc'),labels=labels,patches=appearance(p))))
`],{maxBuffer:32*1024*1024}).toString().trim();
  await page.route('http://localhost:8765/',r=>r.fulfill({contentType:'text/html',body:template.replace('/*CONFIG*/null',config)}));
  await page.goto('http://localhost:8765/');
  await page.waitForSelector('#busy', { state: 'hidden' });

  // Desktop docking, visibility and context actions.
  await click('#menus summary');
  await page.keyboard.press('ArrowDown');
  assert.equal(await page.getAttribute('#menus :focus', 'data-command'), 'upload');
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.innerText('#menus details[open] summary'), 'Вид');
  await escape();
  assert.ok(await page.isVisible('#menus summary:focus'));
  const view = () => page.evaluate(() => viewpoint());
  const initial = await view();
  const canvasWidth = await page.locator('#view').evaluate(el => el.clientWidth);
  await page.keyboard.press('F4');
  assert.ok(await page.locator('#view').evaluate(el => el.clientWidth) > canvasWidth);
  await page.keyboard.press('F4');
  await click('[data-group="pipe"] .eye');
  assert.equal(await page.isChecked('[data-kind="pipe"]'), false);
  await click('[data-group="pipe"] .eye');
  await click('#viewCube [aria-label="Сверху"] polygon');
  assert.equal(await page.getAttribute('#top', 'aria-pressed'), 'true');
  const fromAbove = await view();
  const pipeCenter = await page.evaluate(() => {
    const pipe = data.objects.find(o => o.id === 1);
    const [x, y] = project(pipe.center, camera(), 0);
    const rect = canvas.getBoundingClientRect();
    return [rect.left + x, rect.top + y];
  });
  assert.equal(await page.inputValue('#visualStyle'), 'edges');
  for (const style of ['solid', 'wire', 'edges']) {
    await page.selectOption('#visualStyle', style);
    await page.mouse.click(...pipeCenter);
    assert.equal(await page.evaluate(() => selected), 1, style);
    assert.deepEqual(await view(), fromAbove);
    assert.equal(await page.evaluate(() => gl.getError()), 0);
    await escape();
  }
  await page.locator('#items [data-id="1"]').click({ button: 'right' });
  assert.match(await page.innerText('#selectionSlot'), /340 мм/);
  await page.locator('#objectMenu').getByText('Изолировать').click();
  assert.ok(await page.isVisible('#backRoute'));
  assert.ok(await page.isDisabled('#undo'));
  await click('#front');
  await escape();
  assert.deepEqual(await view(), fromAbove);
  assert.ok(await page.isVisible('#info'));
  await click('#undo');
  assert.deepEqual(await view(), initial);
  await click('#compareDetail');
  assert.match(await page.innerText('#toolPrompt'), /Труба № 1/);
  assert.ok((await view()).span < initial.span);
  await escape();
  assert.deepEqual(await view(), initial);
  await page.keyboard.press('/');
  assert.ok(await page.evaluate(() => document.activeElement.id === 'search'));
  await click('#home');
  await page.keyboard.press('g');
  assert.equal(await page.getAttribute('#grid', 'aria-pressed'), 'false');
  await page.keyboard.press('g');

  async function download(id, count) {
    await click('#export');
    assert.match(await page.innerText(id), new RegExp('· ' + count + '$'));
    const [file] = await Promise.all([page.waitForEvent('download'), click(id)]);
    return fs.readFile(await file.path());
  }
  const ifc = await download('#ifc', 22);
  assert.deepEqual(ifc, await fs.readFile(path.join(__dirname, 'Sample-workshop.ifc')));
  for (const [view, count] of [['envelope', 23], ['points', 0], ['model', 27]]) {
    await click('[data-view="' + view + '"]');
    assert.equal(JSON.parse(await download('#save', count)).objects.length, count);
  }

  await tab('objects');
  for (const [query, count] of [['Трубы', 6], ['Ø 340', 3], ['⌀340 мм', 3]]) {
    await page.fill('#search', query);
    assert.equal(await page.innerText('#total'), count + ' из 27');
    assert.equal(await page.locator('#items button:visible').count(), count);
  }
  for (const q of ['1', '#1', 'труба 1', 'Труба № 1']) {
    await page.fill('#search', q);
    assert.equal(await page.locator('#items button:visible').count(), 1);
  }
  await page.press('#search', 'Enter');
  await click('#inspectRoute');
  assert.equal(await page.locator('#items button:visible').count(), 3);
  assert.match(await page.innerText('#docView'), /Трасса/);
  assert.ok(await page.isVisible('#backRoute'));
  await escape();
  assert.equal(await page.inputValue('#search'), 'Труба № 1');
  await click('#items button:visible');
  await click('#hide');
  assert.equal(JSON.parse(await download('#save', 26)).objects.length, 26);
  assert.deepEqual(await download('#ifc', 22), ifc);
  await page.selectOption('#scope', 'hidden');
  assert.equal(await page.innerText('#total'), '1 из 27');
  await click('#restoreHidden');
  assert.equal(await page.innerText('#total'), '0 из 27');
  assert.ok(await page.isHidden('#restoreHidden'));
  await click('#clearFind');
  assert.equal(JSON.parse(await download('#save', 27)).objects.length, 27);
  await click('#home');
  await tab('layerSection');
  await click('#frameOnly');
  await click('#frameOnly');
  assert.match(await page.innerText('#docView'), /Здание/);
  await page.locator('#slice').press('Home');
  await click('#sliceNotice');
  assert.equal(await page.inputValue('#slice'), '1000');
  await click('#glass');
  await click('[data-kind=pipe]');
  await page.reload();
  await tab('layerSection');
  assert.equal(await page.isChecked('[data-kind=pipe]'), false);
  assert.ok(await page.isChecked('#glass'));
  await click('#home');
  await tab('scene');
  const beforeTools = await view();
  await click('#compare');
  assert.ok(await page.isVisible('#divider:focus'));
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.inputValue('#divider'), '51');
  await escape();

  assert.deepEqual(await view(), beforeTools);
  await click('#pan');
  await click('#measure');
  // Project two actual samples using the current camera, then click them.
  const positions = await page.evaluate(() => [200, 400].map(i => {
    const [x, y] = project(points.slice(i * 3, i * 3 + 3), camera(), 0);
    const rect = canvas.getBoundingClientRect();
    return [rect.left + x, rect.top + y];
  }));
  for (const [x, y] of positions) await page.mouse.click(x, y);
  assert.ok(await page.isVisible('#markers line'));
  assert.match(await page.innerText('#toolPrompt'), /≈ .* м/);
  await click('#clearMeasure');
  assert.ok(await page.isHidden('#markers line'));
  await escape();
  assert.equal(await page.getAttribute('#pan', 'aria-pressed'), 'true');
  assert.deepEqual(await view(), beforeTools);
  await click('#pointer');
  await click('#present');
  for (let i = 1; i <= 5; i++) {
    assert.equal(await page.innerText('#step'), 'Этап ' + i + ' / 5');
    await click('#next');
  }
  assert.ok(await page.isHidden('#tour'));

  await click('#plus');
  const zoomed = await view();
  await page.setViewportSize({ width: 375, height: 667 });
  await page.waitForSelector('#bar', { state: 'hidden' });
  assert.deepEqual(await view(), zoomed);
  await page.reload();
  const cdp = await page.context().newCDPSession(page);
  const touch = (type, xs) => cdp.send('Input.dispatchTouchEvent', {
    type, touchPoints: xs.map((x, id) => ({ x, y: 240, id })),
  });
  const initialSpan = await page.evaluate(() => span);
  await touch('touchStart', [150, 230]);
  await touch('touchMove', [110, 270]);
  await touch('touchEnd', []);
  assert.ok(await page.evaluate(() => span) < initialSpan);
  assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  assert.deepEqual(errors, []);
}

// Exercise the streamed import UI without starting the Python reconstruction pipeline.
async function checkImport(browser) {
  const page = await browser.newPage({ reducedMotion: 'reduce' });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const template = await fs.readFile(path.join(__dirname, 'workspace.ui'), 'utf8');
  const html = template.replace('/*CONFIG*/null', JSON.stringify({
    local: true, workshop: true, stations: {},
  }));
  const points = new Float32Array([0, 0, 0, 1, 1, 1, 0, 1, 0]);
  const scene = {
    name: 'xyz', stations: ['sample'], raw: true, origin: [0, 0, 0], objects: [],
    sampled: 3, records: 3, points: Buffer.from(points.buffer).toString('base64'),
  };
  const preview = { stage: 'preview', scene };
  const done = { stage: 'done', scene, archive: 'AA==' };
  const failure = { stage: 'error', message: 'Ошибка проверки IFC.' };
  let events = [preview, done];
  let release;
  const firstRequest = new Promise(resolve => { release = resolve; });
  await page.route('http://localhost:8765/**', async route => {
    if (route.request().method() === 'POST') {
      await firstRequest;
      return route.fulfill({
        contentType: 'application/x-ndjson',
        body: events.map(event => JSON.stringify(event) + '\n').join(''),
      });
    }
    return route.fulfill({ contentType: 'text/html', body: html });
  });
  const run = async stream => {
    events = stream;
    await page.click('#workshop');
    await page.waitForSelector('#upload:enabled');
  };
  await page.goto('http://localhost:8765/');
  assert.deepEqual(await page.evaluate(() => [59.99,3601.2].map(durationText)), ['01:00,0','1:00:01,2']);
  await page.click('#workshop');
  await page.waitForFunction(() => /^00:0[0-9],[1-9]$/.test(document.querySelector('#jobClock').textContent));
  assert.ok(await page.isVisible('#jobClock'));
  release();
  await page.waitForSelector('#upload:enabled');
  assert.ok(await page.isVisible('#archive'));
  const time = await page.innerText('#jobClock');
  await page.waitForTimeout(220);
  assert.equal(await page.innerText('#jobClock'), time);
  assert.equal(await page.innerText('#fileClock'), 'Импорт · '+time);
  await page.click('#upload');
  await run([failure]);
  assert.equal(await page.innerText('#jobClock'), time);
  assert.equal(await page.innerText('#fileClock'), 'Импорт · '+time);
  assert.match(await page.innerText('#fileError'), /Ошибка проверки/);
  await page.keyboard.press('Escape');
  assert.ok(await page.isVisible('#archive'));
  await page.click('#leftToggle');
  await page.click('#upload');
  await run([preview, failure]);
  assert.ok(await page.isVisible('#jobStatus'));
  assert.equal(await page.innerText('#state'), 'Ошибка импорта');
  assert.ok(await page.isDisabled('#export'));
  assert.ok(await page.isHidden('#archive'));
  await page.click('#retryImport');
  await run([preview]);
  assert.match(await page.innerText('#jobStatus'), /Соединение прервано/);
  await page.click('#retryImport');
  await run([preview, done]);
  assert.ok(await page.isEnabled('#export'));
  assert.ok(await page.isVisible('#archive'));
  assert.ok(await page.isHidden('#retryImport'));
  assert.deepEqual(errors, []);
  await page.close();
}

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
    args: ['--enable-unsafe-swiftshader'],
  });
  try {
    await checkViewer(browser);
    await checkImport(browser);
    console.log('Viewer checks passed');
  } finally {
    await browser.close();
  }
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
