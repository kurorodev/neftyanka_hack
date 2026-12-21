// Optional browser smoke test. Run with Node.js and playwright-core, see README.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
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
  const demo = pathToFileURL(path.join(__dirname, 'Sample-workshop.html')).href;
  await page.goto(demo);
  await page.waitForSelector('#busy', { state: 'hidden' });

  assert.equal(await page.innerText('#totals .dial'), '81%');
  assert.equal(await page.evaluate(() => reveal), 1);
  await click('#totals .dial');
  assert.ok(await page.isVisible('#downloads'));
  await escape();
  await click('#plus');
  assert.equal(await page.getAttribute('#collapse', 'aria-expanded'), 'false');
  await click('#fit');
  assert.equal(await page.getAttribute('#collapse', 'aria-expanded'), 'true');
  assert.equal(await page.evaluate(() => gl.getError()), 0);

  async function download(id, count) {
    await click('#export');
    assert.match(await page.innerText(id), new RegExp('· ' + count + '$'));
    const [file] = await Promise.all([page.waitForEvent('download'), click(id)]);
    return fs.readFile(await file.path());
  }
  // Drag the glass selector without also activating the original button.
  async function dragSegment(source, destination) {
    const start = await page.locator(source).boundingBox();
    const end = await page.locator(destination).boundingBox();
    await page.mouse.move(start.x + start.width / 2, start.y + start.height / 2);
    await page.mouse.down();
    await page.mouse.move(end.x + end.width / 2, end.y + end.height / 2, { steps: 4 });
    await page.mouse.up();
    assert.equal(await page.getAttribute(destination, 'aria-pressed'), 'true');
  }
  await dragSegment('[data-panel="scene"]', '[data-panel="layerSection"]');
  await tab('scene');
  await dragSegment('#iso', '#top');
  await click('#iso');
  assert.equal(await page.evaluate(() => document.getAnimations().filter(
    a => a.effect?.target?.classList.contains('lens')).length), 0);
  const ifc = await download('#ifc', 22);
  assert.deepEqual(ifc, await fs.readFile(path.join(__dirname, 'Sample-workshop.ifc')));
  for (const [view, count] of [['envelope', 23], ['points', 0], ['model', 27]]) {
    await click('[data-view="' + view + '"]');
    assert.equal(JSON.parse(await download('#save', count)).objects.length, count);
  }

  await tab('objects');
  for (const q of ['1', '#1', 'труба 1', 'Труба № 1']) {
    await page.fill('#search', q);
    assert.equal(await page.locator('#items button:visible').count(), 1);
  }
  await click('#items button:visible');
  await click('#inspectRoute');
  assert.equal(await page.locator('#items button:visible').count(), 3);
  assert.ok(await page.isVisible('#backRoute'));
  await escape();
  assert.equal(await page.inputValue('#search'), 'Труба № 1');
  await click('#items button:visible');
  await click('#hide');
  assert.equal(JSON.parse(await download('#save', 26)).objects.length, 26);
  assert.deepEqual(await download('#ifc', 22), ifc);
  await click('#home');
  await tab('layerSection');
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
  const before = await page.evaluate(() => span);
  await click('#compare');
  await page.locator('#divider').press('ArrowRight');
  assert.equal(await page.inputValue('#divider'), '51');
  await escape();

  assert.ok(Math.abs(await page.evaluate(() => span) - before) < 1e-6);
  await click('#measure');
  // Project two actual samples using the current camera, then click them.
  const positions = await page.evaluate(() => [200, 400].map(i => {
    const [x, y] = project(points.slice(i * 3, i * 3 + 3), camera(), 0);
    const rect = canvas.getBoundingClientRect();
    return [rect.left + x, rect.top + y];
  }));
  for (const [x, y] of positions) await page.mouse.click(x, y);
  assert.ok(await page.isVisible('#markers line'));
  assert.match(await page.innerText('#stopTool'), /≈ .* м/);
  await escape();
  await click('#present');
  for (let i = 1; i <= 5; i++) {
    assert.equal(await page.innerText('#step'), 'Этап ' + i + ' / 5');
    await click('#next');
  }
  assert.ok(await page.isHidden('#tour'));

  await page.setViewportSize({ width: 375, height: 667 });
  await page.reload();
  const cdp = await page.context().newCDPSession(page);
  const touch = (type, xs) => cdp.send('Input.dispatchTouchEvent', {
    type, touchPoints: xs.map((x, id) => ({ x, y: 240, id })),
  });
  assert.ok(await page.isVisible('#present span'));
  const initialSpan = await page.evaluate(() => span);
  await touch('touchStart', [150, 230]);
  await touch('touchMove', [110, 270]);
  await touch('touchEnd', []);
  assert.ok(await page.evaluate(() => span) < initialSpan);
  assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  assert.deepEqual(errors, []);
}

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
    args: ['--enable-unsafe-swiftshader'],
  });
  try {
    await checkViewer(browser);
    console.log('Viewer checks passed');
  } finally {
    await browser.close();
  }
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
