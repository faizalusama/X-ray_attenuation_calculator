"use strict";
(function () {
  const header = "h,k,l,two_theta_deg,d_angstrom,multiplicity,relative_intensity_pct";

  function serialize(answer) {
    const peaks = answer?.data?.peaks;
    if (answer?.tool !== "powder" || !Array.isArray(peaks)) return null;

    const records = [header];
    let previousAngle = -Infinity;
    for (const peak of peaks) {
      if (!peak || typeof peak !== "object" || Array.isArray(peak)) return null;
      const {hkl, two_theta_deg: angle, d_angstrom: d, multiplicity, relative_intensity: intensity} = peak;
      if (!Array.isArray(hkl) || hkl.length !== 3) return null;
      const [h, k, l] = hkl;
      if (![h, k, l].every(Number.isSafeInteger) ||
          !Number.isFinite(angle) || angle < 0 || angle > 180 || angle < previousAngle ||
          !Number.isFinite(d) || d <= 0 ||
          !Number.isSafeInteger(multiplicity) || multiplicity <= 0 ||
          !Number.isFinite(intensity) || intensity < 0 || intensity > 100) return null;

      // String uses round-trip precision, with signed zero handled explicitly.
      const fields = [h, k, l, angle, d, multiplicity, intensity];
      records.push(fields.map(value => Object.is(value, -0) ? "-0" : String(value)).join(","));
      previousAngle = angle;
    }
    return records.join("\r\n") + "\r\n";
  }

  globalThis.WorkbenchPowderPeakCsv = {serialize};
})();
