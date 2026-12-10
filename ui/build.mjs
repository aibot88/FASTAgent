import esbuild from "esbuild";
import fs from "node:fs";
import path from "node:path";

const root = path.dirname(new URL(import.meta.url).pathname);
const outDir = path.join(root, "dist");
fs.mkdirSync(outDir, { recursive: true });

const built = await esbuild.build({
  entryPoints: [path.join(root, "src", "app.ts")],
  bundle: true,
  format: "esm",
  minify: true,
  write: false,
});

const js = built.outputFiles[0].text;

const css = `
*{box-sizing:border-box}
body{margin:0;padding:10px;background:var(--color-background-primary,#0f1117);color:var(--color-text-primary,#e6e8ef);font-family:var(--font-sans,system-ui,-apple-system,sans-serif);font-size:12px;line-height:1.45}
.app{display:flex;flex-direction:column;gap:8px;max-width:1280px;margin:0 auto}
.topbar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;padding:8px 10px;border:1px solid var(--color-border-primary,#2b3040);border-radius:8px;background:var(--color-background-secondary,#171a23)}
.title{display:flex;align-items:center;gap:6px;font-size:13px}
.dot{width:8px;height:8px;border-radius:50%;background:#6b7280}
.dot.on{background:#22c55e}
.controls{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
select,input{background:var(--color-background-primary,#0f1117);color:var(--color-text-primary,#e6e8ef);border:1px solid var(--color-border-primary,#2b3040);border-radius:6px;padding:4px 7px;font-size:11px}
.btn{background:var(--color-background-tertiary,#232836);color:var(--color-text-primary,#e6e8ef);border:1px solid var(--color-border-primary,#2b3040);border-radius:6px;padding:4px 9px;font-size:11px;cursor:pointer}
.btn:hover:not(:disabled){opacity:0.9}
.btn:disabled{opacity:0.5;cursor:not-allowed}
.btn.small{padding:3px 7px}
.btn.primary{background:#2563eb;color:#fff;border-color:#2563eb}
.btn.active-ok{background:#166534;color:#fff;border-color:#22c55e}
.btn.active-err{background:#7f1d1d;color:#fff;border-color:#ef4444}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:6px}
.kpi{padding:7px 9px;border:1px solid var(--color-border-primary,#2b3040);border-radius:8px;background:var(--color-background-secondary,#171a23)}
.kpi-l{font-size:10px;color:var(--color-text-secondary,#9ca3af)}
.kpi-v{font-size:14px;font-weight:600;margin-top:2px}
.main{display:flex;flex-direction:column;gap:8px}
.runs-panel{border:1px solid var(--color-border-primary,#2b3040);border-radius:8px;background:var(--color-background-secondary,#171a23);max-height:260px;overflow-y:auto}
.run-row{padding:7px 9px;border-bottom:1px solid var(--color-border-primary,#2b3040);cursor:pointer;display:flex;flex-direction:column;gap:5px}
.run-row:last-child{border-bottom:none}
.run-row:hover{background:var(--color-background-tertiary,#1f2430)}
.run-row.selected{background:var(--color-background-tertiary,#252b3b);border-left:3px solid #3b82f6}
.run-top{display:flex;flex-wrap:wrap;align-items:center;gap:5px}
.spacer{flex:1}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px}
.muted{color:var(--color-text-secondary,#9ca3af)}
.badge{padding:1px 6px;border-radius:999px;font-size:10px;font-weight:500;border:1px solid transparent}
.badge.tool{background:rgba(59,130,246,0.15);color:#60a5fa;border-color:rgba(59,130,246,0.3)}
.badge.route{background:rgba(168,85,247,0.15);color:#c084fc;border-color:rgba(168,85,247,0.3)}
.badge.ok{background:rgba(34,197,94,0.15);color:#4ade80;border-color:rgba(34,197,94,0.3)}
.badge.warn{background:rgba(245,158,11,0.15);color:#fbbf24;border-color:rgba(245,158,11,0.3)}
.badge.err{background:rgba(239,68,68,0.15);color:#f87171;border-color:rgba(239,68,68,0.3)}
.badge.info{background:rgba(6,182,212,0.15);color:#22d3ee;border-color:rgba(6,182,212,0.3)}
.badge.fb{background:rgba(255,255,255,0.08)}
.wf{display:flex;height:5px;border-radius:3px;overflow:hidden;background:var(--color-background-primary,#0f1117)}
.wf-io{background:#38bdf8}
.wf-dec{background:#a78bfa}
.wf-think{background:#f59e0b}
.wf-out{background:#22c55e}
.wf-rule{background:#64748b}
.task-line{font-size:11px;color:var(--color-text-primary,#e6e8ef);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.diff-pre{margin:0;padding:6px 8px;border-radius:6px;background:var(--color-background-primary,#0f1117);border:1px solid var(--color-border-primary,#2b3040);font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;max-height:260px;overflow:auto;white-space:pre}
.diff-add{color:#4ade80;background:rgba(34,197,94,0.12);display:block}
.diff-del{color:#f87171;background:rgba(239,68,68,0.12);display:block}
.diff-hunk{color:#38bdf8;display:block}
.diff-hdr{color:var(--color-text-secondary,#9ca3af);font-weight:600;display:block}
.turn-row{display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-size:11px;padding:3px 0;border-bottom:1px dashed var(--color-border-primary,#2b3040)}
.turn-row:last-child{border-bottom:none}
details.step-det{margin-top:4px}
details.step-det summary{cursor:pointer;color:var(--color-text-secondary,#9ca3af);font-size:11px}
.inspector{border:1px solid var(--color-border-primary,#2b3040);border-radius:8px;background:var(--color-background-secondary,#171a23);padding:9px;display:flex;flex-direction:column;gap:8px}
.empty{padding:16px;text-align:center;color:var(--color-text-secondary,#9ca3af)}
.insp-head{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.fb-bar{display:flex;flex-wrap:wrap;gap:5px;align-items:center}
.fb-bar input{flex:1;min-width:140px}
.tabs{display:flex;gap:4px;border-bottom:1px solid var(--color-border-primary,#2b3040);padding-bottom:6px}
.tab{background:transparent;color:var(--color-text-secondary,#9ca3af);border:none;padding:4px 8px;cursor:pointer;border-radius:5px;font-size:11px}
.tab.active{background:var(--color-background-tertiary,#252b3b);color:var(--color-text-primary,#e6e8ef);font-weight:600}
.sec{margin-bottom:8px}
.sec-t{font-size:11px;font-weight:600;margin-bottom:4px;color:var(--color-text-secondary,#9ca3af)}
.code{margin:0;padding:8px;border-radius:6px;background:var(--color-background-primary,#0f1117);border:1px solid var(--color-border-primary,#2b3040);font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;white-space:pre-wrap;word-break:break-word;max-height:240px;overflow:auto}
.chips{display:flex;flex-wrap:wrap;gap:4px}
.chip{background:var(--color-background-primary,#0f1117);border:1px solid var(--color-border-primary,#2b3040);color:var(--color-text-primary,#e6e8ef);border-radius:5px;padding:2px 6px;font-size:11px;cursor:pointer}
.card{padding:6px 8px;border-radius:6px;border:1px solid var(--color-border-primary,#2b3040);background:var(--color-background-primary,#0f1117);margin-bottom:5px}
.cmp-bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.cmp-box{border:1px solid var(--color-border-primary,#2b3040);border-radius:6px;padding:8px;margin-top:6px;background:var(--color-background-primary,#0f1117)}
.cmp-head{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:6px}
.cmp-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px}
.cmp-col{display:flex;flex-direction:column;gap:4px}
.cmp-col-h{font-weight:600;font-size:11px}
.err-box{padding:7px 9px;border-radius:6px;background:rgba(239,68,68,0.12);border:1px solid rgba(239,68,68,0.35);color:#fca5a5}
`;

const html = `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>FASTAgent Monitor</title>
<style>${css}</style>
</head>
<body>
<div id="root"></div>
<script type="module">${js}</script>
</body>
</html>
`;

fs.writeFileSync(path.join(outDir, "monitor.html"), html, "utf-8");
console.log("Built", path.join(outDir, "monitor.html"), "bytes:", Buffer.byteLength(html, "utf-8"));
