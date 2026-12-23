// Run with the local Track 2 server and Playwright's Chromium.
const { chromium } = require('playwright-core')
const assert = require('node:assert/strict')
const fs = require('node:fs/promises')

async function check() {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
    args: ['--enable-unsafe-swiftshader']
  })
  try {
    const page = await browser.newPage({ viewport: { width: 1366, height: 800 } })
    const errors = []
    page.on('pageerror', e => errors.push(e.message))
    page.on('dialog', d => d.accept())
    page.setDefaultTimeout(15000)
    await page.goto(process.env.DRAWING_URL || 'http://127.0.0.1:8766/')
    await page.click('#demo')
    await page.waitForFunction(() => document.querySelector('#counts').textContent.includes('455'))
    await fs.mkdir('build/track2', { recursive: true })
    async function download(name) {
      const [file] = await Promise.all([page.waitForEvent('download'), page.click('#export')])
      await file.saveAs('build/track2/' + name + '.zip')
    }
    await page.setInputFiles('#drawing', 'drawings/Review-plan.dxf')
    await page.click('#reviewLink')
    assert.equal(await page.locator('#auditBlock .bad').count(), 1)
    await page.click('#acceptNotes')
    assert.match(await page.textContent('#counts'), /^4 эл/)
    await page.click('#elevation summary')
    await page.setInputFiles('#elevationFile', 'drawings/Review-front.dxf')
    await page.waitForSelector('#applyElevation')
    assert.equal(await page.textContent('#matchSummary'), 'Предложено 4')
    await page.click('#applyElevation')
    assert.equal(await page.textContent('#matchSummary'), 'Совпадает 4')
    await download('projected')
    await page.click('#undo')
    assert.equal(await page.textContent('#matchSummary'), 'Предложено 4')

    await page.setInputFiles('#drawing', 'drawings/KU02.pdf')
    await page.click('#pdfTools button')
    await page.click('[data-layout=paper]')
    await page.check('#vectorMode')
    await page.click('[data-mode=pipe]')
    async function pick(x, y) {
      const pos = await page.locator('#plan').evaluate((node, coords) => {
        const p = new DOMPoint(...coords).matrixTransform(node.getScreenCTM())
        return [p.x, p.y]
      }, [x, y])
      await page.mouse.click(...pos)
    }
    await pick(550, 832.32264)
    assert.match(await page.textContent('#source'), /11350.0/)
    await page.click('[data-mode=select]')
    await page.locator('[data-pdf="1"]').click()
    await page.click('#suggest button')
    assert.match(await page.textContent('#source'), /11150.0/)
    await page.click('#zero')
    await pick(274.7474, 1183.838)
    assert.match(await page.textContent('#coords'), /X -650 +Y 4350 +Z 1450/)
    await download('pdf-result')
    await page.click('#undo')
    await page.click('#undo')
    assert.match(await page.textContent('#source'), /11350.0/)
    assert.deepEqual(errors, [])
    console.log('DXF and PDF workflows passed')
  } finally {
    await browser.close()
  }
}

check().catch(error => { console.error(error); process.exitCode = 1 })
