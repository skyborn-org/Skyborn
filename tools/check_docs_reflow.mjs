#!/usr/bin/env node
/**
 * Automated WCAG 2.2 SC 1.4.10 (Reflow) and SC 1.4.12 (Text Spacing) audit
 * for all Skyborn static documentation pages.
 *
 * Serves docs/ over a local HTTP server and asserts that every HTML page
 * maintains `document.documentElement.scrollWidth <= 320` at a 320x256px
 * viewport under both default spacing and WCAG 2.2 SC 1.4.12 text-spacing
 * overrides. Also verifies scrollable code/table containers and accessible
 * MathJax assistive MathML markup.
 *
 * Dependencies: `playwright` (or `playwright-core`) resolvable via standard
 * Node resolution or `NODE_PATH`.
 */

import fs from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const DOCS_DIR = path.join(REPO_ROOT, "docs");
const VIEWPORT = { width: 320, height: 256 };
const MAX_SCROLL_WIDTH = 320;

const WCAG_TEXT_SPACING_CSS = `
* {
  line-height: 1.5 !important;
  letter-spacing: 0.12em !important;
  word-spacing: 0.16em !important;
}
p {
  margin-bottom: 2em !important;
}
`;

const MODES = [
  { name: "default", injectTextSpacing: false },
  { name: "wcag-1.4.12", injectTextSpacing: true },
];

const MIME_TYPES = {
  ".css": "text/css; charset=utf-8",
  ".gif": "image/gif",
  ".html": "text/html; charset=utf-8",
  ".ico": "image/x-icon",
  ".jpeg": "image/jpeg",
  ".jpg": "image/jpeg",
  ".js": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".txt": "text/plain; charset=utf-8",
  ".webp": "image/webp",
  ".woff": "font/woff",
  ".woff2": "font/woff2",
};

function resolveDependency(names) {
  const candidates = Array.isArray(names) ? names : [names];
  const searchPaths = [
    ...(process.env.NODE_PATH
      ? process.env.NODE_PATH.split(path.delimiter).filter(Boolean)
      : []),
    path.join(REPO_ROOT, "node_modules"),
    process.cwd(),
  ];
  const require = createRequire(import.meta.url);
  for (const name of candidates) {
    try {
      const resolved = require.resolve(name, { paths: searchPaths });
      return { name, resolved, mod: require(resolved) };
    } catch {
      // Try next candidate
    }
  }
  throw new Error(
    `Could not resolve any of [${candidates.join(", ")}]. ` +
      "Install them or set NODE_PATH to their node_modules directory."
  );
}

function collectHtmlFiles(dir, baseDir = dir) {
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  const files = [];
  for (const entry of entries) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      files.push(...collectHtmlFiles(fullPath, baseDir));
    } else if (entry.isFile() && entry.name.endsWith(".html")) {
      files.push(path.relative(baseDir, fullPath).split(path.sep).join("/"));
    }
  }
  return files.sort();
}

function startStaticServer(rootDir) {
  const resolvedRoot = path.resolve(rootDir);
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const urlPath = decodeURIComponent((req.url || "/").split("?")[0]);
      const relPath =
        urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
      const filePath = path.resolve(resolvedRoot, relPath);

      if (
        filePath !== resolvedRoot &&
        !filePath.startsWith(resolvedRoot + path.sep)
      ) {
        res.writeHead(403, { "Content-Type": "text/plain; charset=utf-8" });
        res.end("Forbidden");
        return;
      }

      fs.readFile(filePath, (err, data) => {
        if (err) {
          res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
          res.end("Not Found");
          return;
        }
        const ext = path.extname(filePath).toLowerCase();
        res.writeHead(200, {
          "Content-Type": MIME_TYPES[ext] || "application/octet-stream",
        });
        res.end(data);
      });
    });

    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

async function waitForLayoutAndMathJax(page) {
  await page.evaluate(async () => {
    if (window.MathJax && window.MathJax.startup && window.MathJax.startup.promise) {
      try {
        await window.MathJax.startup.promise;
      } catch {
        // Ignore MathJax network/startup errors when offline
      }
    }
    await new Promise((resolve) =>
      requestAnimationFrame(() => requestAnimationFrame(resolve))
    );
  });
}

async function main() {
  const htmlFiles = collectHtmlFiles(DOCS_DIR);
  if (htmlFiles.length === 0) {
    throw new Error(`No HTML files found under ${DOCS_DIR}`);
  }

  const { mod: playwright } = resolveDependency([
    "playwright",
    "playwright-core",
  ]);

  const { server, port } = await startStaticServer(DOCS_DIR);
  const launchOptions = { headless: true };
  if (process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH) {
    launchOptions.executablePath =
      process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
    launchOptions.args = ["--no-sandbox"];
  }

  const browser = await playwright.chromium.launch(launchOptions);
  const failures = [];

  try {
    for (const mode of MODES) {
      const context = await browser.newContext({ viewport: VIEWPORT });
      const page = await context.newPage();

      for (const relFile of htmlFiles) {
        const url = `http://127.0.0.1:${port}/${relFile}`;
        await page.goto(url, { waitUntil: "networkidle" });
        await waitForLayoutAndMathJax(page);

        if (mode.injectTextSpacing) {
          await page.addStyleTag({ content: WCAG_TEXT_SPACING_CSS });
          await page.evaluate(
            () =>
              new Promise((resolve) =>
                requestAnimationFrame(() => requestAnimationFrame(resolve))
              )
          );
        }

        const report = await page.evaluate((maxWidth) => {
          const scrollWidth = document.documentElement.scrollWidth;
          const clientWidth = document.documentElement.clientWidth;

          const containerIssues = [];
          for (const sel of [
            ".code-pre",
            ".install-alt__pre",
            ".nb-out",
            ".param-table-wrap",
          ]) {
            const el = document.querySelector(sel);
            if (!el) continue;
            const cs = getComputedStyle(el);
            if (cs.overflowX !== "auto" && cs.overflowX !== "scroll") {
              containerIssues.push(`${sel} overflow-x=${cs.overflowX}`);
            }
            if (cs.overflowWrap !== "normal") {
              containerIssues.push(`${sel} overflow-wrap=${cs.overflowWrap}`);
            }
          }

          const hiddenAssistiveMml = [];
          for (const el of document.querySelectorAll("mjx-assistive-mml")) {
            const cs = getComputedStyle(el);
            if (cs.display === "none" || cs.visibility === "hidden") {
              hiddenAssistiveMml.push(
                `display=${cs.display}, visibility=${cs.visibility}`
              );
            }
          }

          const overflowing = [];
          if (scrollWidth > maxWidth) {
            for (const el of document.querySelectorAll("*")) {
              const r = el.getBoundingClientRect();
              if (r.right > maxWidth + 0.5) {
                overflowing.push({
                  tag: el.tagName.toLowerCase(),
                  cls: typeof el.className === "string" ? el.className : "",
                  right: Math.round(r.right * 10) / 10,
                });
              }
            }
            overflowing.sort((a, b) => b.right - a.right);
          }

          return {
            scrollWidth,
            clientWidth,
            containerIssues,
            hiddenAssistiveMml,
            overflowing: overflowing.slice(0, 5),
          };
        }, MAX_SCROLL_WIDTH);

        const ok =
          report.scrollWidth <= MAX_SCROLL_WIDTH &&
          report.containerIssues.length === 0 &&
          report.hiddenAssistiveMml.length === 0;

        const status = ok ? "PASS" : "FAIL";
        console.log(
          `[${status}] mode=${mode.name.padEnd(11)} page=${relFile.padEnd(42)} scrollWidth=${report.scrollWidth}/${MAX_SCROLL_WIDTH}`
        );

        if (!ok) {
          failures.push({
            mode: mode.name,
            page: relFile,
            ...report,
          });
        }
      }

      await context.close();
    }
  } finally {
    await browser.close();
    await new Promise((resolve) => server.close(resolve));
  }

  console.log(
    `\nChecked ${htmlFiles.length} pages across ${MODES.length} modes (${htmlFiles.length * MODES.length} audits) at ${VIEWPORT.width}x${VIEWPORT.height}px: ` +
      `${failures.length} failure(s).`
  );

  if (failures.length > 0) {
    console.error("\nReflow audit failures:");
    for (const f of failures) {
      console.error(
        `- [${f.mode}] ${f.page}: scrollWidth=${f.scrollWidth} (clientWidth=${f.clientWidth})`
      );
      if (f.containerIssues.length > 0) {
        console.error(`  containerIssues: ${f.containerIssues.join("; ")}`);
      }
      if (f.hiddenAssistiveMml.length > 0) {
        console.error(
          `  hiddenAssistiveMml: ${f.hiddenAssistiveMml.join("; ")}`
        );
      }
      for (const o of f.overflowing) {
        console.error(
          `  overflow: <${o.tag}${o.cls ? ` class="${o.cls}"` : ""}> right=${o.right}`
        );
      }
    }
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
