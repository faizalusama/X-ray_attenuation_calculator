"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {spawnSync} = require("node:child_process");
const {readFileSync} = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

require("../static/guinier-file-import.js");
const {install} = globalThis.WorkbenchGuinierFileImport;
const csv = "q,I\n0.01,0.992\n0.02,0.970\n0.03,0.935\n0.04,0.887\n0.05,0.828\n";
const pdfCsv = "# normalized S(Q) — Å⁻¹\r\nq,S\r\n0,1.8\r\n0.1,1.4\r\n0.2,1.15\r\n0.3,1.05\r\n0.4,1.02\r\n0.5,1.01\r\n0.6,1\r\n";
const limit = 800_000;
const settle = () => new Promise(resolve => setImmediate(resolve));

class FileInput extends EventTarget {
  get files() {
    return this.selected ? [this.selected] : [];
  }

  set value(value) {
    assert.equal(value, "");
    this.selected = null;
  }

  pick(file) {
    if (this.selected === file) return;
    this.selected = file;
    this.dispatchEvent(new Event("change"));
  }
}

function fileControls(arg) {
  const input = new FileInput();
  const textarea = Object.assign(new EventTarget(), {
    value: "previous data", dataset: {arg},
    hasAttribute: () => false,
  });
  const status = {textContent: ""};
  const edits = [];
  textarea.addEventListener("input", event => edits.push([textarea.value, event.bubbles]));
  return {input, textarea, status, edits};
}

function setup(arg = "intensity_data", options) {
  const controls = fileControls(arg);
  install(controls.input, controls.textarea, controls.status, options);
  return controls;
}

function setupPdf() {
  return setup("sq_data", {dataLabel: "S(Q) data"});
}

test("imports UTF-8 text and reports a markup-like filename as text", async () => {
  const {input, textarea, status, edits} = setup();
  const text = "\uFEFF# échantillon\r\n" + csv.replaceAll("\n", "\r\n");
  const name = "<sample&1>.csv";
  input.pick(new File([text], name, {type: "text/csv"}));
  assert.deepEqual(input.files, []);
  await settle();

  assert.equal(textarea.value, text);
  assert.deepEqual(edits, [[text, true]]);
  assert.equal(status.textContent, "Loaded " + name + ".");
});

test("accepts the inclusive byte and text limit and skips reading an oversized file", async () => {
  const {input, textarea, status, edits} = setup();
  const atLimit = csv + "#".repeat(limit - csv.length);
  input.pick(new File([atLimit], "limit.csv"));
  await settle();
  assert.equal(textarea.value, atLimit);
  assert.equal(edits.length, 1);

  let read = false;
  input.pick({name: "large.csv", size: limit + 1, arrayBuffer() { read = true; }});
  await settle();
  assert.equal(read, false);
  assert.match(status.textContent, /large\.csv.*800,000 bytes/);
  assert.equal(textarea.value, atLimit);
  assert.equal(edits.length, 1);
});

test("checks the decoded text length separately from the reported file size", async () => {
  const {input, textarea, status, edits} = setup();
  const file = new File(["#".repeat(limit + 1)], "long.csv");
  input.pick({name: file.name, size: limit, arrayBuffer: () => file.arrayBuffer()});
  await settle();

  assert.equal(status.textContent, "long.csv — Intensity data must be at most 800,000 characters.");
  assert.equal(textarea.value, "previous data");
  assert.deepEqual(edits, []);
});

test("preserves edits on empty, binary, invalid UTF-8 and unreadable files", async () => {
  const {input, textarea, status, edits} = setup();
  for (const [file, message] of [
    [new File([""], "empty.csv"), /no intensity text/],
    [new File([" \t\r\n"], "blank.txt"), /no intensity text/],
    [new File(["q,I\n\u0000"], "binary.csv", {type: "text/csv"}), /plain-text UTF-8/],
    [new File([Uint8Array.of(0xc3, 0x28)], "invalid.csv"), /plain-text UTF-8/],
    [{name: "<unreadable>.csv", size: 12, async arrayBuffer() { throw new Error("Read failed"); }},
      /Could not read this file/],
  ]) {
    input.pick(file);
    await settle();
    assert.ok(status.textContent.startsWith(file.name));
    assert.match(status.textContent, message);
    assert.equal(textarea.value, "previous data");
    assert.deepEqual(edits, []);
    assert.deepEqual(input.files, []);
  }
});

test("ignores stale successes and failures after the newest file loads", async () => {
  const {input, textarea, status, edits} = setup();
  const oldSuccess = Promise.withResolvers();
  const oldFailure = Promise.withResolvers();
  input.pick({name: "old.txt", size: 3, arrayBuffer: () => oldSuccess.promise});
  input.pick({name: "broken.txt", size: 3, arrayBuffer: () => oldFailure.promise});
  input.pick(new File([csv], "latest.csv"));
  await settle();

  oldFailure.reject(new Error("Late read failure"));
  oldSuccess.resolve(new TextEncoder().encode("old").buffer);
  await settle();
  assert.equal(textarea.value, csv);
  assert.equal(status.textContent, "Loaded latest.csv.");
  assert.deepEqual(edits, [[csv, true]]);
});

test("a failed newest selection prevents a pending older file from applying", async () => {
  const {input, textarea, status, edits} = setup();
  const pending = Promise.withResolvers();
  input.pick({name: "older.csv", size: csv.length, arrayBuffer: () => pending.promise});
  input.pick({name: "latest.csv", size: limit + 1});
  pending.resolve(new TextEncoder().encode(csv).buffer);
  await settle();

  assert.match(status.textContent, /latest\.csv.*800,000 bytes/);
  assert.equal(textarea.value, "previous data");
  assert.deepEqual(edits, []);
});

test("the same file can be picked again while a read is pending and after it succeeds", async () => {
  const {input, status, edits} = setup();
  const pending = Promise.withResolvers();
  const file = new File([csv], "repeat.csv");
  let reads = 0;
  const sameFile = {
    name: file.name, size: file.size,
    arrayBuffer: () => ++reads === 1 ? pending.promise : file.arrayBuffer(),
  };
  input.pick(sameFile);
  input.pick(sameFile);
  await settle();
  pending.resolve(await file.arrayBuffer());
  await settle();
  input.pick(sameFile);
  await settle();

  assert.equal(reads, 3);
  assert.deepEqual(edits, [[csv, true], [csv, true]]);
  assert.equal(status.textContent, "Loaded repeat.csv.");
});

test("a manual edit wins over a pending import and the same file can still be reimported", async () => {
  const {input, textarea, status, edits} = setup();
  const pending = Promise.withResolvers();
  const file = new File([csv], "curve.csv");
  let reads = 0;
  const selection = {
    name: file.name, size: file.size,
    arrayBuffer: () => ++reads === 1 ? pending.promise : file.arrayBuffer(),
  };
  input.pick(selection);
  const manualText = "newer manual edit";
  textarea.value = manualText;
  textarea.dispatchEvent(new Event("input", {bubbles: true}));
  pending.resolve(await file.arrayBuffer());
  await settle();

  assert.equal(textarea.value, manualText);
  assert.equal(status.textContent, "");
  assert.deepEqual(edits, [[manualText, true]]);

  input.pick(selection);
  await settle();
  assert.equal(textarea.value, csv);
  assert.equal(status.textContent, "Loaded curve.csv.");
  assert.deepEqual(edits, [[manualText, true], [csv, true]]);
});

test("a text edit clears the loaded filename and a new file choice restores the announcement", async () => {
  const {input, textarea, status, edits} = setup();
  input.pick(new File([csv], "first.csv"));
  await settle();
  assert.equal(status.textContent, "Loaded first.csv.");

  const manualText = "newer manual edit";
  paste(textarea, manualText);
  assert.equal(status.textContent, "");

  input.pick(new File([csv], "replacement.csv"));
  await settle();
  assert.equal(textarea.value, csv);
  assert.equal(status.textContent, "Loaded replacement.csv.");
  assert.deepEqual(edits, [[csv, true], [manualText, true], [csv, true]]);
});

test("demo-equivalent input clears a read error and keeps it clear as older reads finish", async () => {
  const {input, textarea, status, edits} = setupPdf();
  input.pick({name: "unreadable.csv", size: 3, async arrayBuffer() { throw new Error("Read failed"); }});
  await settle();
  assert.equal(status.textContent, "unreadable.csv \u2014 Could not read this file.");

  const oldSuccess = Promise.withResolvers();
  const oldFailure = Promise.withResolvers();
  input.pick({name: "older.csv", size: 3, arrayBuffer: () => oldSuccess.promise});
  input.pick({name: "newer.csv", size: 3, arrayBuffer: () => oldFailure.promise});

  // Keyboard activation of the demo button emits this same textarea input event.
  textarea.value = pdfCsv;
  textarea.dispatchEvent(new Event("input", {bubbles: true}));
  assert.equal(status.textContent, "");

  oldFailure.reject(new Error("Late read failure"));
  await settle();
  assert.equal(status.textContent, "");
  oldSuccess.resolve(new TextEncoder().encode("old").buffer);
  await settle();
  assert.equal(textarea.value, pdfCsv);
  assert.equal(status.textContent, "");
  assert.deepEqual(edits, [[pdfCsv, true]]);
});

test("PDF import uses the shared size limit and reports S(Q) errors", async () => {
  const {input, textarea, status, edits} = setupPdf();
  const atLimit = pdfCsv + "#".repeat(limit - Buffer.byteLength(pdfCsv));
  input.pick(new File([atLimit], "limit.csv"));
  await settle();
  assert.equal(textarea.value, atLimit);

  let read = false;
  input.pick({name: "large.csv", size: limit + 1, arrayBuffer() { read = true; }});
  await settle();
  assert.equal(read, false);
  assert.equal(status.textContent, "large.csv — Choose a file of at most 800,000 bytes.");

  const overlong = new File(["#".repeat(limit + 1)], "long.csv");
  input.pick({name: overlong.name, size: limit, arrayBuffer: () => overlong.arrayBuffer()});
  await settle();
  assert.equal(status.textContent, "long.csv — S(Q) data must be at most 800,000 characters.");

  input.pick(new File([" \t\r\n"], "blank.csv"));
  await settle();
  assert.equal(status.textContent, "blank.csv — The file contains no S(Q) data.");
  assert.equal(textarea.value, atLimit);
  assert.deepEqual(edits, [[atLimit, true]]);
});

test("a pending PDF import yields to a manual edit while the Guinier reader completes independently", async () => {
  const guinier = setup();
  const pdf = setupPdf();
  const pendingGuinier = Promise.withResolvers();
  const pendingPdf = Promise.withResolvers();
  const guinierFile = new File([csv], "guinier.csv");
  const pdfFile = new File([pdfCsv], "pdf.csv");
  guinier.input.pick({name: guinierFile.name, size: guinierFile.size, arrayBuffer: () => pendingGuinier.promise});
  pdf.input.pick({name: pdfFile.name, size: pdfFile.size, arrayBuffer: () => pendingPdf.promise});

  const manualText = "q,S\n0,1.9\n0.1,1.5\n0.2,1.2\n";
  pdf.textarea.value = manualText;
  pdf.textarea.dispatchEvent(new Event("input", {bubbles: true}));
  pendingGuinier.resolve(await guinierFile.arrayBuffer());
  pendingPdf.resolve(await pdfFile.arrayBuffer());
  await settle();

  assert.equal(guinier.textarea.value, csv);
  assert.equal(guinier.status.textContent, "Loaded guinier.csv.");
  assert.deepEqual(guinier.edits, [[csv, true]]);
  assert.equal(pdf.textarea.value, manualText);
  assert.equal(pdf.status.textContent, "");
  assert.deepEqual(pdf.edits, [[manualText, true]]);

  pdf.input.pick(pdfFile);
  await settle();
  assert.equal(pdf.textarea.value, pdfCsv);
  assert.equal(pdf.status.textContent, "Loaded pdf.csv.");
  assert.deepEqual(pdf.edits, [[manualText, true], [pdfCsv, true]]);
  assert.equal(guinier.status.textContent, "Loaded guinier.csv.");
  assert.deepEqual(guinier.edits, [[csv, true]]);
});

const numberField = (arg, value) => ({dataset: {arg}, type: "number", value});

const cwd = path.join(__dirname, "..");

function nativeCalculation(body) {
  const native = spawnSync("python", ["-B", "-c", [
    "import json, sys",
    "from xray_workbench.scattering_tools import scattering_tools",
    "print(json.dumps(scattering_tools(json.load(sys.stdin)), allow_nan=False))",
  ].join("\n")], {cwd, input: body, encoding: "utf8"});
  assert.ifError(native.error);
  assert.equal(native.status, 0, native.stderr);
  return JSON.parse(native.stdout);
}

function createController(tool, fields = [], calculate = () => ({tool, values: [], notes: [], tables: [], plots: []})) {
  const guinier = fileControls("intensity_data");
  const comparison = fileControls("sq_data");
  const pdf = fileControls("sq_data");
  const ids = new Map([
    ["#st-guinier-file", guinier.input],
    ['[data-st-tool="guinier"] [data-arg="intensity_data"]', guinier.textarea],
    ["#st-guinier-import-status", guinier.status],
    ["#st-pdf-window-file", comparison.input],
    ['[data-st-tool="pdf_window"] textarea[data-arg="sq_data"]', comparison.textarea],
    ["#st-pdf-window-import-status", comparison.status],
    ["#st-sq-file", pdf.input],
    ["#st-sq-data", pdf.textarea],
    ["#st-sq-import-status", pdf.status],
  ]);
  for (const id of ["st-demo-pdf", "st-tool", "st-controls", "st-run", "st-export",
    "st-export-csv", "st-status", "st-output", "st-layer-label", "st-layer", "view-tools"]) {
    ids.set("#" + id, Object.assign(new EventTarget(), {dataset: {}}));
  }
  ids.get("#st-tool").value = tool;
  const controls = {guinier, pdf_window: comparison, pdf}[tool];
  const requests = [], downloads = [];
  let scheduled, scheduleCount = 0;
  const document = Object.assign(new EventTarget(), {
    querySelector: selector => ids.get(selector),
    querySelectorAll: selector => selector === '[data-st-tool="' + tool + '"] [data-arg]' ? [controls.textarea, ...fields] : [],
  });
  const window = Object.assign(new EventTarget(), {
    AttenuationWorkbench: {
      layers: () => [{name: "Example layer"}], referenceEnergy: () => 12,
      download: (...args) => downloads.push(args),
    },
    TechniqueSchematics: {create: () => null},
  });
  vm.runInNewContext(readFileSync(path.join(cwd, "static", "scattering-tools.js"), "utf8"), {
    document, window, Event, WorkbenchGuinierFileImport: globalThis.WorkbenchGuinierFileImport,
    setTimeout(callback) { scheduleCount++; scheduled = callback; return callback; },
    clearTimeout(callback) { if (scheduled === callback) scheduled = undefined; },
    async fetch(url, {method, body}) {
      const answer = calculate(body);
      requests.push({url, method, payload: JSON.parse(body), answer});
      return {ok: true, json: async () => answer};
    },
  });
  document.dispatchEvent(new Event("DOMContentLoaded"));

  // EventTarget has no DOM tree. Relay bubbling textarea input to the controller's parent listener.
  controls.textarea.addEventListener("input", event => {
    if (event.bubbles) ids.get("#st-controls").dispatchEvent(new Event("input"));
  });
  return {
    ...controls, ids, requests, downloads,
    get scheduleCount() { return scheduleCount; },
    async runScheduled() {
      assert.equal(typeof scheduled, "function", "the controller queued a calculation");
      await scheduled();
    },
  };
}

function paste(textarea, text) {
  textarea.value = text;
  textarea.dispatchEvent(new Event("input", {bubbles: true}));
}

async function runPasteAndImport(tool, text, fields, importedTexts = [text]) {
  const controller = createController(tool, fields, nativeCalculation);
  const {input, textarea, status, edits, ids, requests, downloads} = controller;
  paste(textarea, text);
  await controller.runScheduled();
  ids.get("#st-export").dispatchEvent(new Event("click"));
  ids.get("#st-export-csv").dispatchEvent(new Event("click"));

  for (const [index, importedText] of importedTexts.entries()) {
    textarea.value = "";
    input.pick(new File([importedText], "curve.csv"));
    await settle();
    assert.equal(textarea.value, importedText);
    assert.equal(status.textContent, "Loaded curve.csv.");
    assert.equal(controller.scheduleCount, index + 2);
    await controller.runScheduled();
    assert.deepEqual(requests[index + 1], requests[0]);
    ids.get("#st-export").dispatchEvent(new Event("click"));
    ids.get("#st-export-csv").dispatchEvent(new Event("click"));
    assert.deepEqual(downloads.slice(-2), downloads.slice(0, 2));
  }

  const message = tool === "pdf" ? /^Calculated at 12 keV\./ : /^Calculation complete\./;
  assert.match(ids.get("#st-status").textContent, message);
  assert.deepEqual(edits, [text, ...importedTexts].map(value => [value, true]));
  assert.equal(requests.length, 1 + importedTexts.length);
  assert.equal(downloads.length, 2 * requests.length);
  assert.equal(requests[0].url, "/api/scattering-tools");
  assert.equal(requests[0].method, "POST");
  assert.equal(requests[0].payload.tool, tool);
  return requests[0];
}

test("paste and file import run the existing controller and give identical native Guinier results", async () => {
  const {payload, answer} = await runPasteAndImport("guinier", csv, [
    numberField("qmin_inv_angstrom", "0.01"), numberField("qmax_inv_angstrom", "0.05"),
  ]);
  assert.equal(payload.intensity_data, csv);
  assert.equal(answer.data.selected_rows, 5);
});

test("pasting and importing normalized S(Q) give identical native results for both PDF cutoffs", async () => {
  const {payload, answer} = await runPasteAndImport("pdf_window", pdfCsv, [
    numberField("qmax_a_inv_angstrom", "0.35"), numberField("qmax_b_inv_angstrom", "0.55"),
    numberField("r_max_angstrom", "10"), numberField("r_points", "201"),
    {dataset: {arg: "window"}, type: "select-one", value: "lorch", hasAttribute: () => false},
  ]);
  assert.equal(payload.sq_data, pdfCsv);
  const data = answer.data;
  assert.equal(data.qmax_a_effective_inv_angstrom, 0.3);
  assert.equal(data.qmax_b_effective_inv_angstrom, 0.5);
  assert.equal(data.samples_a, 4);
  assert.equal(data.samples_b, 6);
  assert.equal(data.r_angstrom.length, 201);
  assert.equal(data.g_a_inv_angstrom2.length, data.r_angstrom.length);
  assert.equal(data.g_b_inv_angstrom2.length, data.r_angstrom.length);
  assert.notDeepEqual(data.g_a_inv_angstrom2, data.g_b_inv_angstrom2);
});

test("the single PDF controller lets a manual edit supersede a delayed read", async () => {
  const controller = createController("pdf");
  const {input, textarea, status, edits, requests} = controller;
  const pending = Promise.withResolvers();
  const file = new File([pdfCsv], "older.csv");
  input.pick({name: file.name, size: file.size, arrayBuffer: () => pending.promise});

  const manualText = pdfCsv.replace("1.8", "1.9");
  paste(textarea, manualText);
  pending.resolve(await file.arrayBuffer());
  await settle();

  assert.equal(textarea.value, manualText);
  assert.equal(status.textContent, "");
  assert.deepEqual(edits, [[manualText, true]]);
  assert.equal(controller.scheduleCount, 1);
  await controller.runScheduled();
  assert.deepEqual(requests.map(request => request.payload.sq_data), [manualText]);
});

test("the analytic demo clears the file status and supersedes a delayed read with one update", async () => {
  const controller = createController("pdf");
  const {input, textarea, status, edits, ids, requests} = controller;
  input.pick(new File([pdfCsv], "previous.csv"));
  await settle();
  await controller.runScheduled();
  assert.equal(status.textContent, "Loaded previous.csv.");

  const pending = Promise.withResolvers();
  const file = new File([pdfCsv], "pending.csv");
  input.pick({name: file.name, size: file.size, arrayBuffer: () => pending.promise});
  ids.get("#st-demo-pdf").dispatchEvent(new Event("click"));
  const demo = textarea.value;
  pending.resolve(await file.arrayBuffer());
  await settle();

  const rows = demo.split("\n");
  assert.equal(rows.length, 4002);
  assert.deepEqual(rows.slice(0, 2), ["q,S", "0,4"]);
  assert.equal(rows[101], "1," + (1 + Math.exp(-1) * Math.sin(3)));
  assert.equal(rows.at(-1), "40,1");
  assert.equal(textarea.value, demo);
  assert.equal(status.textContent, "");
  assert.deepEqual(edits, [[pdfCsv, true], [demo, true]]);
  assert.equal(controller.scheduleCount, 2);
  await controller.runScheduled();
  assert.deepEqual(requests.map(request => request.payload.sq_data), [pdfCsv, demo]);
});

test("the single PDF controller applies only the newest file selection", async () => {
  const controller = createController("pdf");
  const {input, textarea, status, edits, requests} = controller;
  const pending = Promise.withResolvers();
  const file = new File([pdfCsv.replace("1.8", "1.7")], "older.csv");
  input.pick({name: file.name, size: file.size, arrayBuffer: () => pending.promise});
  input.pick(new File([pdfCsv], "newest.csv"));
  await settle();
  await controller.runScheduled();

  pending.resolve(await file.arrayBuffer());
  await settle();
  assert.equal(textarea.value, pdfCsv);
  assert.equal(status.textContent, "Loaded newest.csv.");
  assert.deepEqual(edits, [[pdfCsv, true]]);
  assert.equal(controller.scheduleCount, 1);
  assert.deepEqual(requests.map(request => request.payload.sq_data), [pdfCsv]);
});

test("invalid single PDF reads report file errors and preserve the current result", async () => {
  const controller = createController("pdf");
  const {input, textarea, status, edits, ids, requests} = controller;
  paste(textarea, pdfCsv);
  await controller.runScheduled();
  const result = ids.get("#st-output").innerHTML;

  for (const [file, message] of [
    [new File([" \t\r\n"], "blank.csv"), /contains no S\(Q\) data/],
    [new File([Uint8Array.of(0xc3, 0x28)], "invalid.csv"), /plain-text UTF-8/],
    [{name: "unreadable.csv", size: 3, async arrayBuffer() { throw new Error("Read failed"); }},
      /Could not read this file/],
    [{name: "large.csv", size: limit + 1, arrayBuffer: () => assert.fail("oversized file read")}, /800,000 bytes/],
  ]) {
    input.pick(file);
    await settle();
    assert.ok(status.textContent.startsWith(file.name));
    assert.match(status.textContent, message);
    assert.equal(textarea.value, pdfCsv);
    assert.equal(ids.get("#st-output").innerHTML, result);
    assert.match(ids.get("#st-status").textContent, /^Calculated at 12 keV\./);
    assert.equal(ids.get("#st-export").disabled, false);
    assert.deepEqual(input.files, []);
  }
  assert.deepEqual(edits, [[pdfCsv, true]]);
  assert.equal(controller.scheduleCount, 1);
  assert.equal(requests.length, 1);
});

test("plain and BOM-prefixed single PDF uploads match the native transform of pasted CSV", async () => {
  const {payload, answer} = await runPasteAndImport("pdf", pdfCsv, [
    numberField("r_max_angstrom", "10"), numberField("r_points", "201"),
    {dataset: {arg: "window"}, type: "select-one", value: "lorch", hasAttribute: () => false},
  ], [pdfCsv, "\uFEFF" + pdfCsv]);
  assert.equal(payload.sq_data, pdfCsv);
  const data = answer.data;
  assert.deepEqual(data.q, [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
  assert.deepEqual(data.sq, [1.8, 1.4, 1.15, 1.05, 1.02, 1.01, 1]);
  assert.equal(data.window, "lorch");
  assert.equal(data.r_angstrom.length, 201);
  assert.equal(data.g_inv_angstrom2.length, data.r_angstrom.length);
  assert.ok(data.g_inv_angstrom2.some(value => value !== 0));
});
