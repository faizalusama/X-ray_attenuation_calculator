"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {spawnSync} = require("node:child_process");
const {join} = require("node:path");

require("../static/powder-peak-csv.js");
const {serialize} = globalThis.WorkbenchPowderPeakCsv;
const header = "h,k,l,two_theta_deg,d_angstrom,multiplicity,relative_intensity_pct";

const provider = spawnSync("python", ["-B", "-c", `
import json

from xray_workbench.scattering_tools import scattering_tools

# Use the wavelength and default diamond-Si cell validated in test_scattering_tools.py.
diamond = {"tool": "powder", "energy_keV": 12.398419843320026 / 1.540593}
# A synthetic triclinic cell with a single atom and 665 Friedel-pair groups.
synthetic = {"tool": "powder", "energy_keV": 20, "lattice": "5.1,6.2,7.3,81,87,76",
             "atoms": "Si,0,0,0,1,0", "hkl_max": 5}
print(json.dumps({
    "diamond": scattering_tools(diamond),
    "synthetic": scattering_tools(synthetic),
    "empty": scattering_tools({**diamond, "two_theta_max_deg": 1}),
}, allow_nan=False))
`], {cwd: join(__dirname, ".."), encoding: "utf8"});
assert.ifError(provider.error);
assert.equal(provider.status, 0, provider.stderr);
const {diamond, synthetic, empty} = JSON.parse(provider.stdout);
const powderAnswer = peaks => ({tool: "powder", data: {peaks}});

function checkNativeRows(answer) {
  const csv = serialize(answer);
  assert.equal(typeof csv, "string");
  const [csvHeader, ...records] = csv.split("\r\n");
  assert.equal(csvHeader, header);
  assert.equal(records.pop(), "", "the last record must end with CRLF");
  const {peaks} = answer.data;
  assert.equal(records.length, peaks.length);
  return records.map((record, index) => {
    const {hkl, two_theta_deg, d_angstrom, multiplicity, relative_intensity} = peaks[index];
    const expected = [...hkl, two_theta_deg, d_angstrom, multiplicity, relative_intensity];
    const fields = record.split(",");
    assert.deepEqual(fields, expected.map(String), "exact native values in row " + (index + 1));
    return fields.map(Number);
  });
}

test("exports every native diamond-Si value, with 111 present and 200 absent", () => {
  const rows = checkNativeRows(diamond);
  assert.equal(rows.length, 8);
  const [h, k, l, angle, , multiplicity, intensity] = rows[0];
  assert.deepEqual([h, k, l, multiplicity, intensity], [1, 1, 1, 8, 100]);
  assert.ok(Math.abs(angle - 28.44) < 0.02);
  assert.ok(rows.every(row => Math.abs(row[4] - 5.431 / 2) > 1e-6),
    "diamond-Si (2 0 0) is systematically absent");
});

test("exports all 665 native synthetic groups in order with their signed indices", () => {
  const original = structuredClone(synthetic);
  const rows = checkNativeRows(synthetic);
  assert.equal(synthetic.tables[0].rows.length, 500);
  assert.equal(rows.length, 665);
  assert.equal(synthetic.plots[0].x.length, 3 * rows.length);
  assert.ok(rows.some(row => row[1] < 0));
  assert.ok(rows.some(row => row[2] < 0));
  assert.deepEqual(synthetic, original);
});

test("an empty powder result produces only the terminated header", () => {
  assert.deepEqual(empty.data.peaks, []);
  assert.equal(serialize(empty), header + "\r\n");
});

test("round-trips signed zero and exponent notation and keeps the order of equal angles", () => {
  const peaks = [
    {hkl: [1, 2, 3], two_theta_deg: 1e-7, d_angstrom: 1e21, multiplicity: 2, relative_intensity: -0},
    {hkl: [-1, -2, -3], two_theta_deg: 1e-7, d_angstrom: 1e20, multiplicity: 2, relative_intensity: 100},
  ];
  assert.equal(serialize(powderAnswer(peaks)), header + "\r\n" +
    "1,2,3,1e-7,1e+21,2,-0\r\n" +
    "-1,-2,-3,1e-7,100000000000000000000,2,100\r\n");
});

test("rejects invalid answers and malformed rows without returning partial CSV", () => {
  const [first, second] = diamond.data.peaks;
  for (const invalid of [
    null, undefined, {}, {tool: "powder"}, {tool: "powder", data: {}},
    {...diamond, tool: "guinier"}, powderAnswer(null), powderAnswer({}),
    powderAnswer([second, first]), powderAnswer([first, , second]), powderAnswer([first, null]),
  ]) {
    assert.equal(serialize(invalid), null);
  }
  for (const invalidField of [
    {hkl: [1, 1]}, {hkl: [1, 1, 1, 1]}, {hkl: [1, , 1]}, {hkl: [1, "1", 1]},
    {hkl: [1, 1.5, 1]}, {hkl: [1, 1, Number.MAX_SAFE_INTEGER + 1]},
    {two_theta_deg: "47.3"}, {two_theta_deg: Infinity}, {two_theta_deg: -1}, {two_theta_deg: 181},
    {d_angstrom: undefined}, {d_angstrom: 0}, {d_angstrom: Infinity},
    {multiplicity: 1.5}, {multiplicity: 0}, {multiplicity: "2"},
    {relative_intensity: "100"}, {relative_intensity: NaN}, {relative_intensity: -1}, {relative_intensity: 101},
  ]) {
    assert.equal(serialize(powderAnswer([first, {...second, ...invalidField}])), null);
  }
});
