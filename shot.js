const puppeteer = require('puppeteer-core');
const pages = [
  ['Executive Overview', 'executive-overview'],
  ['Supplier Intelligence', 'supplier-intelligence'],
  ['Shipment Monitoring', 'shipment-monitoring'],
  ['Inventory Intelligence', 'inventory-intelligence'],
  ['Anomaly Monitoring', 'anomaly-monitoring'],
  ['Decision & Optimization', 'decision-optimization'],
  ['AI Supply Chain Assistant', 'assistant'],
  ['Model Performance', 'model-performance'],
];
(async () => {
  const browser = await puppeteer.launch({
    executablePath: '/usr/bin/google-chrome',
    args: ['--no-sandbox', '--disable-gpu', '--hide-scrollbars', '--window-size=1680,1200'],
    defaultViewport: { width: 1680, height: 1200, deviceScaleFactor: 1 },
  });
  const page = await browser.newPage();
  for (const [name, slug] of pages) {
    await page.goto('http://localhost:8599/?page=' + encodeURIComponent(name), { waitUntil: 'networkidle2', timeout: 60000 });
    await page.waitForSelector('.stApp', { timeout: 30000 });
    await new Promise(r => setTimeout(r, 6000));
    const out = '/workspace/SupplyChain-Sentinel-AI/docs/screenshots/' + slug + '.png';
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({ path: out, fullPage: false });
    console.log('captured', slug);
  }
  await browser.close();
})();
