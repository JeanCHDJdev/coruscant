// Headless-browser check of one page (coruscant.pages.tools.browser): load it, wait for MathJax and Plotly, record
// console / page errors, count rendered maths, plots and explorer consistency lines, click every tab button (nested
// groups: the panes holding it are opened first), sort a table, zoom a figure, open a schematic detail and an anchored
// fold (visible elements only), load at a phone width; save screenshots.
// Prints one JSON report on stdout.
//   NODE_PATH=<env>/lib/node_modules node browser_check.cjs <page.html> <out_prefix> <width>
const { chromium } = require('playwright');
const path = require('path');

(async () => {
  const [page_path, prefix, width] = process.argv.slice(2);
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: parseInt(width || '1400', 10), height: 900 }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
  page.on('pageerror', (e) => errors.push('page: ' + e.message));
  page.on('requestfailed', (r) => errors.push('request: ' + r.url().slice(0, 120) + ' ' + (r.failure() || {}).errorText));
  const url = 'file://' + path.resolve(page_path);
  await page.goto(url, { waitUntil: 'load', timeout: 60000 });
  await page.waitForTimeout(500);
  await page.evaluate(async () => { if (window.MathJax && MathJax.startup) await MathJax.startup.promise; });
  await page.waitForTimeout(800);
  const report = await page.evaluate(async () => {
    await document.fonts.ready;
    const q = (s) => document.querySelectorAll(s).length;
    return {
      title: document.title,
      mathjax: q('mjx-container'),
      mathjax_errors: q('mjx-merror'),
      plots: q('.js-plotly-plot'),
      explorer_ok: q('.knob .ok, .xpl .ok'),
      explorer_warn: Array.from(document.querySelectorAll('.knob .warn, .xpl .warn')).map((e) => e.textContent.trim()),
      tabs: q('.tabbar button'),
      toc: q('.crs-toc a'),
      font_loaded: document.fonts.check('16px "Coruscant CM Serif"') &&
        Array.from(document.fonts).some((f) => f.family.replace(/"/g, '') === 'Coruscant CM Serif' && f.status === 'loaded'),
      body_font: getComputedStyle(document.body).fontFamily.split(',')[0],
      images_broken: Array.from(document.images).filter((i) => i.complete && i.naturalWidth === 0).map((i) => i.getAttribute('src').slice(0, 80)),
      width: document.documentElement.scrollWidth,
      height: document.documentElement.scrollHeight,
    };
  });
  await page.screenshot({ path: prefix + '.png', fullPage: true });
  await page.screenshot({ path: prefix + '-top.png', fullPage: false });
  // every tab button: the group switches and the URL keeps the choice
  const clicks = [];
  const n = await page.locator('.tabbar button').count();
  const skipped = [];
  for (let i = 0; i < n; i++) {
    const b = page.locator('.tabbar button').nth(i);
    // nested groups: open the panes that hold this button first, outermost first
    await b.evaluate((el) => {
      const panes = [];
      for (let p = el.closest('.tabpane'); p; p = p.parentElement ? p.parentElement.closest('.tabpane') : null) panes.unshift(p);
      for (const p of panes) {
        if (!p.hidden) continue;
        const tabs = p.closest('.tabs');
        const sel = `.tabbar button[data-tab="${p.getAttribute('data-tab')}"]`;
        const btn = tabs && (tabs.querySelector(':scope > ' + sel) || tabs.querySelector(sel));
        if (btn) btn.click();
      }
    });
    await page.waitForTimeout(100);
    if (!(await b.isVisible())) { skipped.push(await b.getAttribute('data-tab')); continue; }
    await b.click();
    await page.waitForTimeout(150);
    clicks.push(await b.evaluate((el) => ({
      tab: el.getAttribute('data-tab'), on: el.classList.contains('on'), url: location.search,
      visible: Array.from(el.closest('.tabs').querySelectorAll(':scope > .tabpane')).filter((p) => !p.hidden).map((p) => p.getAttribute('data-tab')),
    })));
  }
  report.clicks = clicks;
  report.tabs_skipped = skipped;
  // other interactions: sortable header, figure zoom, schematic detail, anchor into a fold
  const it = {};
  if (await page.locator('table.sortable th:visible').count()) {
    const th = page.locator('table.sortable:visible').first().locator('th').nth(1);
    const first = () => th.evaluate((el) => { const r = el.closest('table').tBodies[0].rows[0]; return r ? r.textContent : ''; });
    const before = await first();
    await th.click();
    await th.click();
    it.sort = { classed: await th.evaluate((el) => el.classList.contains('asc') || el.classList.contains('desc')), changed: (await first()) !== before };
  }
  if (await page.locator('figure img:visible').count()) {
    await page.locator('figure img:visible').first().click();
    const opened = (await page.locator('.crs-lb').count()) === 1;
    await page.keyboard.press('Escape');
    it.zoom = { opened, closed: (await page.locator('.crs-lb').count()) === 0 };
  }
  if (await page.locator('.crs-flow .box:visible').count()) {
    const box = page.locator('.crs-flow .box:visible').first();
    await box.click();
    it.flow = { shown: await page.evaluate(() => Array.from(document.querySelectorAll('.crs-flow-d')).some((d) => !d.hidden)) };
  }
  const anchor = await page.evaluate(() => { const d = document.querySelector('details[id]'); return d ? d.id : null; });
  if (anchor) {
    await page.evaluate((id) => { document.getElementById(id).open = false; location.hash = id; }, anchor);
    await page.waitForTimeout(200);
    it.anchor = { open: await page.evaluate((id) => document.getElementById(id).open, anchor) };
  }
  report.interactions = it;
  // narrow screen: nothing wider than the viewport
  await page.setViewportSize({ width: 420, height: 900 });
  await page.waitForTimeout(400);
  report.narrow_overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  await page.screenshot({ path: prefix + '-narrow.png', fullPage: false });
  report.errors = errors;
  console.log(JSON.stringify(report));
  await browser.close();
})().catch((e) => { console.log(JSON.stringify({ fatal: String(e) })); process.exit(1); });
