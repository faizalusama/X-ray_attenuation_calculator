"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {spawnSync} = require("node:child_process");
const {join} = require("node:path");

const svgNamespace = "http://www.w3.org/2000/svg";

// Use native events with just the DOM surface needed by this probe.
class Element extends EventTarget {
  constructor(tagName, namespaceURI) {
    super();
    this.tagName = tagName;
    this.namespaceURI = namespaceURI;
    this.attributes = new Map();
    this.children = [];
  }

  append(...children) { this.children.push(...children); }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  getAttribute(name) { return this.attributes.get(name) ?? null; }

  find(predicate) {
    if (predicate(this)) return this;
    for (const child of this.children) {
      const match = child.find(predicate);
      if (match) return match;
    }
    return null;
  }
}

globalThis.document = {
  createElement: tag => new Element(tag),
  createElementNS: (namespace, tag) => new Element(tag, namespace),
};
require("../static/powder-peak-probe.js");
const {create} = globalThis.WorkbenchPowderPeakProbe;

const provider = spawnSync("python", ["-B", "-c", `
import json

from xray_workbench.scattering_tools import scattering_tools

# Use the wavelength and default diamond-Si cell validated in test_scattering_tools.py.
request = {"tool": "powder", "energy_keV": 12.398419843320026 / 1.540593}
answers = {
    "full": scattering_tools(request),
    "single": scattering_tools({**request, "two_theta_max_deg": 30}),
    "empty": scattering_tools({**request, "two_theta_max_deg": 1}),
}
print(json.dumps(answers, allow_nan=False))
`], {cwd: join(__dirname, ".."), encoding: "utf8"});
assert.ifError(provider.error);
assert.equal(provider.status, 0, provider.stderr);
const {full, single, empty} = JSON.parse(provider.stdout);

const byId = (root, id) => root.find(node => node.id === id);
const bySvgClass = (root, className) => root.find(node => node.getAttribute("class") === className);

function select(slider, row) {
  // Model the input event emitted when the browser changes the range with a key.
  slider.value = String(row);
  slider.dispatchEvent(new Event("input"));
}

function checkSelection(slider, readout, peaks, row) {
  const {hkl, two_theta_deg: angle, d_angstrom: d, multiplicity, relative_intensity: intensity} = peaks[row - 1];
  assert.equal(slider.getAttribute("aria-valuetext"), `Peak ${row} of ${peaks.length}, 2θ = ${angle}°`);
  assert.equal(readout.textContent,
    `Peak ${row} of ${peaks.length} · Representative hkl = (${hkl.join(" ")}) · 2θ = ${angle}° · d = ${d} Å · ` +
    `Multiplicity = ${multiplicity} · Relative intensity = ${intensity}%`);
}

test("the native range reports each validated diamond-Si peak at its full result precision", () => {
  const {peaks} = full.data;
  assert.ok(peaks.length > 2);
  assert.deepEqual(peaks[0].hkl, [1, 1, 1]);
  assert.ok(Math.abs(peaks[0].two_theta_deg - 28.44) < 0.02);
  assert.equal(peaks[0].multiplicity, 8);
  assert.equal(peaks[0].relative_intensity, 100);
  assert.ok(peaks.every(peak => Math.abs(peak.d_angstrom - 5.431 / 2) > 1e-6),
    "diamond-Si (2 0 0) is systematically absent");

  const original = structuredClone(full);
  const root = create(full);
  const slider = byId(root, "powder-peak-sample");
  const readout = byId(root, "powder-peak-readout");
  const label = root.find(node => node.tagName === "label");
  assert.deepEqual([root.tagName, root.className], ["section", "technique-probe"]);
  assert.equal(root.find(node => node.tagName === "h3"), null);
  assert.equal(label.textContent, "Powder peak");
  assert.equal(label.getAttribute("for"), slider.id);
  assert.deepEqual([slider.tagName, slider.type, slider.min, slider.max, slider.step, slider.value],
    ["input", "range", "1", String(peaks.length), "1", "1"]);
  assert.equal(readout.className, "technique-probe-readout");
  assert.equal(readout.getAttribute("role"), "status");
  assert.equal(readout.getAttribute("aria-atomic"), "true");

  checkSelection(slider, readout, peaks, 1);
  // Exercise End, ArrowLeft, Home and ArrowRight values before checking every native row.
  for (const row of [peaks.length, peaks.length - 1, 1, 2]) {
    select(slider, row);
    checkSelection(slider, readout, peaks, row);
  }
  for (let index = 0; index < peaks.length; index++) {
    select(slider, index + 1);
    checkSelection(slider, readout, peaks, index + 1);
  }
  assert.deepEqual(full, original);
});

test("the circle marks the correct tip at each native angle and percentage without relying on color", () => {
  const root = create(full);
  const slider = byId(root, "powder-peak-sample");
  const svg = bySvgClass(root, "powder-peak-diagram");
  const marker = bySvgClass(svg, "powder-peak-selection");
  const sticks = bySvgClass(svg, "powder-peak-sticks").children;
  const {peaks} = full.data;
  const first = peaks[0].two_theta_deg;
  const last = peaks.at(-1).two_theta_deg;
  assert.equal(svg.namespaceURI, svgNamespace);
  assert.equal(svg.getAttribute("width"), "100%");
  assert.equal(svg.getAttribute("viewBox"), "0 0 360 74");
  assert.equal(svg.getAttribute("role"), "img");
  assert.match(root.find(node => node.tagName === "figcaption").textContent,
    /% of the strongest peak.*2θ \(°\).*circle marks the selected peak/);
  assert.equal(marker.tagName, "circle");
  assert.ok(Number(marker.getAttribute("r")) > 0);
  assert.ok(Number(marker.getAttribute("stroke-width")) > 0);
  assert.match(marker.getAttribute("stroke"), /--wb-ink/);
  assert.match(marker.getAttribute("fill"), /--wb-panel/);
  assert.equal(sticks.length, peaks.length);
  let previousX = -Infinity;
  for (const [index, peak] of peaks.entries()) {
    select(slider, index + 1);
    const cx = Number(marker.getAttribute("cx"));
    const cy = Number(marker.getAttribute("cy"));
    const stick = sticks[index];
    assert.equal(stick.tagName, "line");
    assert.equal(stick.getAttribute("x1"), String(cx));
    assert.equal(stick.getAttribute("x2"), String(cx));
    assert.equal(stick.getAttribute("y2"), String(cy));
    assert.ok(cx > previousX, "diamond-Si peaks are drawn in increasing 2θ order");
    assert.ok(Math.abs((cx - 12) / 336 - (peak.two_theta_deg - first) / (last - first)) < 1e-12);
    assert.ok(Math.abs((62 - cy) / 50 - peak.relative_intensity / 100) < 1e-12);
    previousX = cx;
  }
  assert.equal(svg.children.filter(node => node.tagName === "circle").length, 1);
});

test("a single native peak stays selectable at the centered diagram position", () => {
  assert.equal(single.data.peaks.length, 1);
  const root = create(single);
  const slider = byId(root, "powder-peak-sample");
  const readout = byId(root, "powder-peak-readout");
  const marker = bySvgClass(root, "powder-peak-selection");
  assert.deepEqual([slider.min, slider.max, slider.value], ["1", "1", "1"]);
  select(slider, 1);
  checkSelection(slider, readout, single.data.peaks, 1);
  assert.equal(marker.getAttribute("cx"), "180");
  assert.equal(marker.getAttribute("cy"), "12");
});

test("empty and malformed results do not create a probe or silently omit rows", () => {
  const answer = peaks => ({tool: "powder", data: {peaks}});
  const [first, second] = full.data.peaks;
  assert.deepEqual(empty.data.peaks, []);
  assert.equal(create(empty), null);
  for (const malformed of [null, {tool: "powder"}, answer({}), {...full, tool: "guinier"},
    answer([second, first]), answer([, first]), answer([first, null])]) {
    assert.equal(create(malformed), null);
  }
  for (const invalidField of [
    {hkl: [1, 1]}, {hkl: [1, , 1]}, {hkl: [1, "1", 1]},
    {two_theta_deg: "28.44"}, {two_theta_deg: Infinity}, {d_angstrom: 0},
    {multiplicity: 1.5}, {multiplicity: 0}, {relative_intensity: NaN}, {relative_intensity: 101},
  ]) {
    assert.equal(create(answer([first, {...second, ...invalidField}])), null);
  }
});
