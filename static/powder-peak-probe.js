"use strict";
(function () {
  const svgNamespace = "http://www.w3.org/2000/svg";

  function svgElement(tag, attributes) {
    const element = document.createElementNS(svgNamespace, tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    return element;
  }

  function validPeak(peak) {
    if (!peak) return false;
    const {hkl, two_theta_deg: angle, d_angstrom: d, multiplicity, relative_intensity: intensity} = peak;
    return Array.isArray(hkl) && hkl.length === 3 && Array.from(hkl).every(Number.isSafeInteger) &&
      Number.isFinite(angle) && angle >= 0 && angle <= 180 &&
      Number.isFinite(d) && d > 0 && Number.isSafeInteger(multiplicity) && multiplicity > 0 &&
      Number.isFinite(intensity) && intensity >= 0 && intensity <= 100;
  }

  function create(answer) {
    const peaks = answer?.data?.peaks;
    if (answer?.tool !== "powder" || !Array.isArray(peaks) || !peaks.length) return null;
    let previousAngle = -Infinity;
    for (const peak of peaks) {
      if (!validPeak(peak) || peak.two_theta_deg < previousAngle) return null;
      previousAngle = peak.two_theta_deg;
    }

    const count = peaks.length;
    const firstAngle = peaks[0].two_theta_deg;
    const angleSpan = peaks[count - 1].two_theta_deg - firstAngle;
    const baseline = 62;
    // Plot the native angles and percentages in SVG coordinates.
    const points = peaks.map(peak => ({
      x: angleSpan ? 12 + 336 * ((peak.two_theta_deg - firstAngle) / angleSpan) : 180,
      y: baseline - 50 * (peak.relative_intensity / 100),
    }));

    const root = document.createElement("section");
    root.className = "technique-probe";
    root.setAttribute("aria-label", "Powder diffraction peak probe");

    const slider = document.createElement("input");
    slider.id = "powder-peak-sample";
    slider.type = "range";
    slider.min = "1";
    slider.max = String(count);
    slider.step = "1";
    slider.value = "1";
    const label = document.createElement("label");
    label.setAttribute("for", slider.id);
    label.textContent = "Powder peak";
    const control = document.createElement("div");
    control.className = "technique-probe-control";
    control.append(label, slider);

    const readout = document.createElement("output");
    readout.id = "powder-peak-readout";
    readout.className = "technique-probe-readout";
    readout.setAttribute("for", slider.id);
    readout.setAttribute("role", "status");
    readout.setAttribute("aria-atomic", "true");

    const svg = svgElement("svg", {class: "powder-peak-diagram", viewBox: "0 0 360 74", width: "100%",
      style: "max-width:36rem", role: "img", "aria-label": "Powder peak sticks with the selected tip circled",
      focusable: "false"});
    const stroke = {"vector-effect": "non-scaling-stroke"};
    svg.append(svgElement("line", {x1: 8, x2: 352, y1: baseline, y2: baseline,
      stroke: "var(--wb-muted, currentColor)", ...stroke}));
    const sticks = svgElement("g", {class: "powder-peak-sticks", stroke: "var(--wb-accent, currentColor)"});
    for (const {x, y} of points) {
      sticks.append(svgElement("line", {x1: x, x2: x, y1: baseline, y2: y, ...stroke}));
    }
    const marker = svgElement("circle", {class: "powder-peak-selection", r: 6,
      fill: "var(--wb-panel, Canvas)", stroke: "var(--wb-ink, currentColor)", "stroke-width": 2, ...stroke});
    svg.append(sticks, marker);

    const caption = document.createElement("figcaption");
    caption.textContent = "Sticks show relative intensity (% of the strongest peak) versus 2θ (°). The circle marks the selected peak.";
    const figure = document.createElement("figure");
    figure.className = "technique-probe-figure";
    figure.append(svg, caption);

    function update() {
      const index = Number(slider.value) - 1;
      const {hkl, two_theta_deg: angle, d_angstrom: d, multiplicity, relative_intensity: intensity} = peaks[index];
      const position = `Peak ${slider.value} of ${count}`;
      const angleText = `2θ = ${angle}°`;
      slider.setAttribute("aria-valuetext", `${position}, ${angleText}`);
      readout.textContent = `${position} · Representative hkl = (${hkl.join(" ")}) · ${angleText} · d = ${d} Å · ` +
        `Multiplicity = ${multiplicity} · Relative intensity = ${intensity}%`;
      marker.setAttribute("cx", points[index].x);
      marker.setAttribute("cy", points[index].y);
    }

    slider.addEventListener("input", update);
    root.append(control, readout, figure);
    update();
    return root;
  }

  globalThis.WorkbenchPowderPeakProbe = {create};
})();
