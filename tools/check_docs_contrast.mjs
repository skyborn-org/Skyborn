#!/usr/bin/env node
/**
 * Automated WCAG color-contrast audit for all Skyborn static documentation pages.
 *
 * Serves docs/ over a local HTTP server and runs axe-core's `color-contrast`
 * rule across every HTML page in both light and dark themes.
 *
 * Dependencies: `playwright` (or `playwright-core`) and `axe-core` resolvable
 * via standard Node resolution or `NODE_PATH`.
 */

import fs from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const DOCS_DIR = path.join(REPO_ROOT, "docs");
const THEMES = ["light", "dark"];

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
    ...(process.env.NODE_PATH ? process.env.NODE_PATH.split(path.delimiter).filter(Boolean) : []),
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
      const relPath = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
      const filePath = path.resolve(resolvedRoot, relPath);

      if (filePath !== resolvedRoot && !filePath.startsWith(resolvedRoot + path.sep)) {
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

async function main() {
  const htmlFiles = collectHtmlFiles(DOCS_DIR);
  if (htmlFiles.length === 0) {
    throw new Error(`No HTML files found under ${DOCS_DIR}`);
  }

  const { mod: playwright } = resolveDependency(["playwright", "playwright-core"]);
  const { resolved: axePath } = resolveDependency("axe-core");

  const { server, port } = await startStaticServer(DOCS_DIR);
  const launchOptions = { headless: true };
  if (process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH) {
    launchOptions.executablePath = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
    launchOptions.args = ["--no-sandbox"];
  }

  const browser = await playwright.chromium.launch(launchOptions);
  const failures = [];
  let totalViolations = 0;

  try {
    for (const theme of THEMES) {
      const context = await browser.newContext({
        viewport: { width: 1440, height: 900 },
        colorScheme: theme,
        reducedMotion: "reduce",
      });
      await context.addInitScript((selectedTheme) => {
        try {
          window.localStorage.setItem("skyborn-theme", selectedTheme);
        } catch {
          // Ignore storage errors
        }
        document.documentElement.setAttribute("data-theme", selectedTheme);
      }, theme);

      const page = await context.newPage();

      for (const relFile of htmlFiles) {
        const url = `http://127.0.0.1:${port}/${relFile}`;
        await page.goto(url, { waitUntil: "load" });
        await page.evaluate(async (selectedTheme) => {
          document.documentElement.setAttribute("data-theme", selectedTheme);
          if (document.fonts && document.fonts.ready) {
            await document.fonts.ready;
          }
          if (typeof document.getAnimations === "function") {
            const finiteAnimations = document
              .getAnimations()
              .filter((anim) => anim.effect?.getComputedTiming?.().iterations !== Infinity);
            await Promise.all(finiteAnimations.map((anim) => anim.finished.catch(() => {})));
          }
        }, theme);
        await page.addScriptTag({ path: axePath });

        const results = await page.evaluate(async () => {
          return window.axe.run(document, {
            runOnly: { type: "rule", values: ["color-contrast"] },
          });
        });

        const contrastViolations = results.violations.filter(
          (v) => v.id === "color-contrast"
        );
        const nodeCount = contrastViolations.reduce(
          (sum, v) => sum + v.nodes.length,
          0
        );
        totalViolations += nodeCount;

        const status = nodeCount === 0 ? "PASS" : "FAIL";
        console.log(
          `[${status}] theme=${theme.padEnd(5)} page=${relFile} color-contrast-violations=${nodeCount}`
        );

        if (nodeCount > 0) {
          for (const v of contrastViolations) {
            for (const node of v.nodes) {
              failures.push({
                theme,
                page: relFile,
                target: node.target.join(" "),
                summary: node.failureSummary || v.help,
              });
            }
          }
        }
      }

      await context.close();
    }
  } finally {
    await browser.close();
    await new Promise((resolve) => server.close(resolve));
  }

  console.log(
    `\nChecked ${htmlFiles.length} pages across ${THEMES.length} themes (${htmlFiles.length * THEMES.length} audits): ` +
      `${totalViolations} total color-contrast violation(s).`
  );

  if (totalViolations > 0) {
    console.error("\nSample color-contrast violations:");
    for (const f of failures.slice(0, 20)) {
      console.error(`- [${f.theme}] ${f.page} :: ${f.target}\n  ${f.summary.replace(/\n/g, "\n  ")}`);
    }
    if (failures.length > 20) {
      console.error(`... and ${failures.length - 20} more.`);
    }
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
