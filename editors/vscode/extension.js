// FormaLang v0.4.0 zero-dependency VS Code extension wired to `python3 -m formalang lsp`.
const vscode = require("vscode");
const cp = require("child_process");
const path = require("path");

let lspProc = null;
let reqId = 1;
const pending = new Map();
let recvBuf = Buffer.alloc(0);

function sendLsp(msg) {
  if (!lspProc || !lspProc.stdin.writable) return;
  const payload = Buffer.from(JSON.stringify(msg), "utf8");
  const header = Buffer.from(`Content-Length: ${payload.length}\r\n\r\n`, "utf8");
  lspProc.stdin.write(Buffer.concat([header, payload]));
}

function requestLsp(method, params) {
  return new Promise((resolve) => {
    const id = reqId++;
    pending.set(id, resolve);
    sendLsp({ jsonrpc: "2.0", id, method, params });
  });
}

function activate(context) {
  const python = vscode.workspace.getConfiguration("formalang").get("pythonPath", "python3");
  const diagnostics = vscode.languages.createDiagnosticCollection("formalang");
  context.subscriptions.push(diagnostics);

  lspProc = cp.spawn(python, ["-m", "formalang", "lsp"], { stdio: ["pipe", "pipe", "pipe"] });
  lspProc.stdout.on("data", (chunk) => {
    recvBuf = Buffer.concat([recvBuf, chunk]);
    while (true) {
      const idx = recvBuf.indexOf("\r\n\r\n");
      if (idx === -1) break;
      const head = recvBuf.slice(0, idx).toString("ascii");
      const m = /Content-Length:\s*(\d+)/i.exec(head);
      if (!m) break;
      const len = parseInt(m[1], 10);
      if (recvBuf.length < idx + 4 + len) break;
      const body = recvBuf.slice(idx + 4, idx + 4 + len).toString("utf8");
      recvBuf = recvBuf.slice(idx + 4 + len);
      try {
        const msg = JSON.parse(body);
        if (msg.id && pending.has(msg.id)) {
          pending.get(msg.id)(msg.result);
          pending.delete(msg.id);
        } else if (msg.method === "textDocument/publishDiagnostics" && msg.params) {
          const uri = vscode.Uri.parse(msg.params.uri);
          const diags = (msg.params.diagnostics || []).map((d) => {
            const r = new vscode.Range(
              d.range.start.line, d.range.start.character,
              d.range.end.line, d.range.end.character
            );
            const item = new vscode.Diagnostic(r, d.message, vscode.DiagnosticSeverity.Error);
            item.code = d.code;
            item.source = "formalang";
            return item;
          });
          diagnostics.set(uri, diags);
        }
      } catch (_) {}
    }
  });

  requestLsp("initialize", { processId: process.pid, rootUri: null, capabilities: {} });

  const syncDoc = (doc, method) => {
    if (doc.languageId !== "formalang") return;
    if (method === "didOpen") {
      sendLsp({ jsonrpc: "2.0", method: "textDocument/didOpen", params: { textDocument: { uri: doc.uri.toString(), text: doc.getText() } } });
    } else {
      sendLsp({ jsonrpc: "2.0", method: "textDocument/didChange", params: { textDocument: { uri: doc.uri.toString() }, contentChanges: [{ text: doc.getText() }] } });
    }
  };

  context.subscriptions.push(
    vscode.workspace.onDidOpenTextDocument((doc) => syncDoc(doc, "didOpen")),
    vscode.workspace.onDidChangeTextDocument((e) => syncDoc(e.document, "didChange")),
    vscode.languages.registerHoverProvider("formalang", {
      async provideHover(doc, pos) {
        const res = await requestLsp("textDocument/hover", {
          textDocument: { uri: doc.uri.toString() },
          position: { line: pos.line, character: pos.character }
        });
        if (!res || !res.contents) return null;
        return new vscode.Hover(new vscode.MarkdownString(res.contents.value));
      }
    }),
    vscode.languages.registerCompletionItemProvider("formalang", {
      async provideCompletionItems(doc, pos) {
        const res = await requestLsp("textDocument/completion", {
          textDocument: { uri: doc.uri.toString() },
          position: { line: pos.line, character: pos.character }
        });
        return ((res && res.items) || []).map((i) => {
          const ci = new vscode.CompletionItem(i.label);
          ci.detail = i.detail || "";
          return ci;
        });
      }
    }),
    vscode.languages.registerDocumentFormattingEditProvider("formalang", {
      async provideDocumentFormattingEdits(doc) {
        const res = await requestLsp("textDocument/formatting", { textDocument: { uri: doc.uri.toString() } });
        return (res || []).map((e) => vscode.TextEdit.replace(
          new vscode.Range(e.range.start.line, e.range.start.character, e.range.end.line, e.range.end.character),
          e.newText
        ));
      }
    })
  );

  const runCli = (args) => {
    const editor = vscode.window.activeTextEditor;
    if (!editor) return;
    const term = vscode.window.createTerminal("FormaLang");
    term.show();
    term.sendText(`${python} -m formalang ${args.join(" ")}`);
  };

  context.subscriptions.push(
    vscode.commands.registerCommand("formalang.check", () => {
      const f = vscode.window.activeTextEditor?.document.fileName;
      if (f) runCli(["check", `"${f}"`]);
    }),
    vscode.commands.registerCommand("formalang.exportGlb", () => {
      const f = vscode.window.activeTextEditor?.document.fileName;
      if (f) runCli(["export", `"${f}"`, "--format", "glb", "--out", `"${f.replace(/\.forma$/, ".glb")}"`]);
    }),
    vscode.commands.registerCommand("formalang.exportStep", () => {
      const f = vscode.window.activeTextEditor?.document.fileName;
      if (f) runCli(["export", `"${f}"`, "--format", "step", "--out", `"${f.replace(/\.forma$/, ".step")}"`]);
    }),
    vscode.commands.registerCommand("formalang.openStudio", () => {
      const f = vscode.window.activeTextEditor?.document.fileName;
      if (f) runCli(["studio", `"${f}"`]);
    })
  );
}

function deactivate() {
  if (lspProc) {
    sendLsp({ jsonrpc: "2.0", id: reqId++, method: "shutdown", params: {} });
    sendLsp({ jsonrpc: "2.0", method: "exit", params: {} });
    lspProc.kill();
    lspProc = null;
  }
}

module.exports = { activate, deactivate };
