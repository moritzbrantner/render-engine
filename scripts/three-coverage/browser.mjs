// Bun and Node preloader. Playwright forwards Chromium page and worker console messages
// through the context. Keep only the probes belonging to this audit.
import { chromium } from 'playwright';
const launch = chromium.launch.bind(chromium);
chromium.launch = async (...options) => {
  const browser = await launch(...options);
  const newContext = browser.newContext.bind(browser);
  browser.newContext = async (...args) => {
    const context = await newContext(...args);
    context.on('console', message => {
      const text = message.text();
      if (text.startsWith(process.env.THREE_TRACE_MARKER + ' ')) console.log(text);
    });
    return context;
  };
  return browser;
};
