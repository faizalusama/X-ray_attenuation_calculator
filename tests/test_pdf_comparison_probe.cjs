"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {spawnSync} = require("node:child_process");
const path = require("node:path");

const htmlNamespace = "http://www.w3.org/1999/xhtml";
const svgNamespace = "http://www.w3.org/2000/svg";

class Element extends EventTarget {
  constructor(namespaceURI, tag) {
    super();
    this.namespaceURI = namespaceURI;
    this.tag = tag;
    this.children = [];
    this.attributes = new Map();
  }

  append(...children) {
    this.children.push(...children);
  }

  setAttribute(name, value) {
    this.attributes.set(name, String(value));
  }

  getAttribute(name) {
    return this.attributes.get(name) ?? null;
  }

  focus() {
    document.activeElement = this;
  }
}

globalThis.document = {
  createElement: tag => new Element(htmlNamespace, tag),
  createElementNS: (namespaceURI, tag) => new Element(namespaceURI, tag),
};
require("../static/pdf-comparison-probe.js");
const {create} = globalThis.WorkbenchPdfComparisonProbe;

const provider = spawnSync("python", ["-B", "-c", `
import json

from xray_workbench.pdf_window_study import pdf_window_study

request = {
    "q": [0, .1, .2, .3, .4, .5],
    "qmax_a_inv_angstrom": .34, "qmax_b_inv_angstrom": .49,
    "r_max_angstrom": 2, "r_points": 5, "window": "lorch",
}
answers = {
    "distinct": pdf_window_study({**request, "sq": [1.8, 1.4, 1.15, 1.05, 1.02, 1.01]}),
    "overlap": pdf_window_study({**request, "sq": [1.0] * 6}),
}
print(json.dumps(answers, allow_nan=False))
`], {cwd: path.join(__dirname, ".."), encoding: "utf8"});
assert.ifError(provider.error);
assert.equal(provider.status, 0, provider.stderr);
const {distinct, overlap} = JSON.parse(provider.stdout);

function find(root, predicate) {
  if (predicate(root)) return root;
  for (const child of root.children) {
    const match = find(child, predicate);
    if (match) return match;
  }
  return null;
}

function byClass(root, name) {
  return find(root, node => node.getAttribute("class") === name);
}

function select(slider, row) {
  // Model the input event emitted after the browser changes a native range value.
  slider.value = String(row);
  slider.dispatchEvent(new Event("input"));
}

function checkSample(slider, readout, row, data) {
  const count = data.r_angstrom.length;
  const index = row - 1;
  const {r_angstrom: r, g_a_inv_angstrom2: a, g_b_inv_angstrom2: b} = data;
  assert.equal(readout.textContent,
    `Sample ${row} of ${count} · r = ${r[index]} Å · G(r) A = ${a[index]} Å⁻² · G(r) B = ${b[index]} Å⁻² · ` +
    `Effective Qmax A = ${data.qmax_a_effective_inv_angstrom} Å⁻¹ · Effective Qmax B = ${data.qmax_b_effective_inv_angstrom} Å⁻¹`);
  assert.equal(slider.getAttribute("aria-valuetext"), `Sample ${row} of ${count}, r = ${r[index]} Å`);
}

test("PDF comparison probe shows the native paired samples and effective cutoffs through both endpoints", () => {
  const answer = {tool: distinct.tool, data: distinct.data};
  const original = structuredClone(answer);
  assert.equal(answer.data.qmax_a_effective_inv_angstrom, 0.3);
  assert.equal(answer.data.qmax_b_effective_inv_angstrom, 0.4);
  assert.notDeepEqual(answer.data.g_a_inv_angstrom2, answer.data.g_b_inv_angstrom2);

  const root = create(answer);
  const slider = find(root, node => node.id === "pdf-comparison-sample");
  const readout = find(root, node => node.id === "pdf-comparison-sample-readout");
  const svg = byClass(root, "pdf-comparison-trace");
  const guide = byClass(svg, "pdf-comparison-sample-guide");
  const markerA = byClass(svg, "pdf-comparison-marker-a");
  const markerB = byClass(svg, "pdf-comparison-marker-b");
  const pointsA = byClass(svg, "pdf-comparison-curve-a").getAttribute("points").split(" ");
  const pointsB = byClass(svg, "pdf-comparison-curve-b").getAttribute("points").split(" ");
  assert.equal(pointsA.length, 5);
  assert.equal(pointsB.length, 5);

  assert.deepEqual([slider.type, slider.min, slider.max, slider.step, slider.value], ["range", "1", "5", "1", "1"]);
  checkSample(slider, readout, 1, answer.data);

  slider.focus();
  for (const row of [1, 2, 3, 5, 1]) {
    select(slider, row);
    checkSample(slider, readout, row, answer.data);
    const [xA, yA] = pointsA[row - 1].split(",");
    const [xB, yB] = pointsB[row - 1].split(",");
    assert.equal(xA, xB);
    assert.equal(markerA.getAttribute("cx"), xA);
    assert.equal(markerA.getAttribute("cy"), yA);
    assert.equal(markerB.getAttribute("transform"), `translate(${xB} ${yB})`);
    assert.equal(guide.getAttribute("x1"), xA);
    assert.equal(guide.getAttribute("x2"), xA);
    assert.equal(document.activeElement, slider);
  }
  assert.equal(Number(pointsA[0].split(",")[0]), 12);
  assert.equal(Number(pointsA.at(-1).split(",")[0]), 348);
  assert.deepEqual(answer, original);
});

test("PDF comparison probe rejects malformed arrays, r grids, and cutoffs", () => {
  assert.equal(create(null), null);
  assert.equal(create({tool: "pdf", data: distinct.data}), null);
  assert.equal(create({tool: "pdf_window"}), null);
  assert.equal(create({tool: "pdf_window", data: {}}), null);

  for (const [patch, reason] of [
    [{r_angstrom: "0,1,2,3,4"}, "r must be an array"],
    [{r_angstrom: [], g_a_inv_angstrom2: [], g_b_inv_angstrom2: []}, "grid is empty"],
    [{r_angstrom: [0], g_a_inv_angstrom2: [0], g_b_inv_angstrom2: [0]}, "grid has one sample"],
    [{r_angstrom: [0, 0.5, 0.5, 1.5, 2]}, "duplicate r"],
    [{r_angstrom: [0, 0.5, 0.4, 1.5, 2]}, "descending r"],
    [{r_angstrom: [-1, 0.5, 1, 1.5, 2]}, "negative r"],
    [{r_angstrom: [0, 0.5, 1, 1.5, Infinity]}, "nonfinite r"],
    [{g_a_inv_angstrom2: [0]}, "short A"],
    [{g_b_inv_angstrom2: [0, 1, 2, 3, 4, 5]}, "long B"],
    [{g_a_inv_angstrom2: [0, 1, , 3, 4]}, "missing A sample"],
    [{g_a_inv_angstrom2: [0, 1, NaN, 3, 4]}, "nonfinite A sample"],
    [{g_b_inv_angstrom2: [0, 1, null, 3, 4]}, "nonnumeric B sample"],
    [{qmax_a_effective_inv_angstrom: undefined}, "missing cutoff A"],
    [{qmax_a_effective_inv_angstrom: -1}, "negative cutoff A"],
    [{qmax_b_effective_inv_angstrom: Infinity}, "nonfinite cutoff B"],
    [{qmax_b_effective_inv_angstrom: "0.4"}, "nonnumeric cutoff B"],
    [{qmax_b_effective_inv_angstrom: 0.3}, "coincident cutoffs"],
    [{qmax_b_effective_inv_angstrom: 0.2}, "reversed cutoffs"],
  ]) assert.equal(create({tool: distinct.tool, data: {...distinct.data, ...patch}}), null, reason);
});

test("the browser structure names the control, live readout, and responsive SVG", () => {
  const root = create(distinct);
  const [control, readout, figure] = root.children;
  const [label, slider] = control.children;
  const [svg, caption] = figure.children;
  assert.equal(root.tag, "section");
  assert.equal(root.className, "technique-probe");
  assert.equal(root.getAttribute("aria-label"), "PDF curve comparison probe");
  assert.equal(label.tag, "label");
  assert.equal(label.getAttribute("for"), slider.id);
  assert.equal(label.textContent, "PDF comparison sample");
  assert.equal(slider.id, "pdf-comparison-sample");
  assert.equal(slider.tag, "input");
  assert.equal(slider.namespaceURI, htmlNamespace);
  assert.equal(slider.type, "range");
  assert.equal(readout.tag, "output");
  assert.equal(readout.className, "technique-probe-readout");
  assert.equal(readout.getAttribute("for"), slider.id);
  assert.equal(readout.getAttribute("role"), "status");
  assert.equal(readout.getAttribute("aria-atomic"), "true");
  assert.equal(figure.tag, "figure");
  assert.equal(caption.tag, "figcaption");
  assert.match(caption.textContent, /A uses a solid line and circle. B uses a dashed line and diamond\./);
  assert.equal(svg.tag, "svg");
  assert.equal(svg.namespaceURI, svgNamespace);
  assert.equal(svg.getAttribute("viewBox"), "0 0 360 112");
  assert.equal(svg.getAttribute("width"), "100%");
  assert.equal(svg.getAttribute("role"), "img");
  assert.match(svg.getAttribute("aria-label"), /curves A and B.*selected sample/);
  assert.equal(svg.getAttribute("focusable"), "false");
});

test("overlaid curves and coincident markers retain distinct line patterns and shapes", () => {
  const root = create(overlap);
  const svg = byClass(root, "pdf-comparison-trace");
  const [, curveA, backing, curveB, markerA, markerB] = svg.children;
  const pathA = curveA.getAttribute("points");
  assert.equal(curveB.getAttribute("points"), pathA);
  assert.equal(backing.getAttribute("points"), pathA);
  assert.equal(curveA.getAttribute("stroke-dasharray"), null);
  assert.equal(curveB.getAttribute("stroke-dasharray"), "5 7");
  assert.equal(backing.getAttribute("stroke-dasharray"), curveB.getAttribute("stroke-dasharray"));
  assert.equal(curveA.getAttribute("stroke"), "var(--wb-accent, currentColor)");
  assert.equal(curveB.getAttribute("stroke"), "var(--wb-ink, currentColor)");
  assert.equal(backing.getAttribute("stroke"), "var(--wb-panel, Canvas)");
  assert.ok(Number(backing.getAttribute("stroke-width")) > Number(curveB.getAttribute("stroke-width")));

  const slider = find(root, node => node.id === "pdf-comparison-sample");
  select(slider, 3);
  const [x, y] = pathA.split(" ")[2].split(",");
  assert.equal(Number(y), 56);
  assert.equal(markerA.tag, "circle");
  assert.equal(markerA.getAttribute("cx"), x);
  assert.equal(markerA.getAttribute("cy"), y);
  assert.equal(markerB.tag, "polygon");
  assert.equal(markerB.getAttribute("points"), "0,-4 4,0 0,4 -4,0");
  assert.equal(markerB.getAttribute("transform"), `translate(${x} ${y})`);
  assert.ok(Number(markerA.getAttribute("r")) > 4);
});
