"use strict";
(function () {
  const svgNamespace = "http://www.w3.org/2000/svg";

  function svgElement(tag, attributes) {
    const element = document.createElementNS(svgNamespace, tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    return element;
  }

  function create(answer) {
    if (answer?.tool !== "pdf_window" || !answer.data) return null;
    const {
      r_angstrom: r, g_a_inv_angstrom2: gA, g_b_inv_angstrom2: gB,
      qmax_a_effective_inv_angstrom: qA, qmax_b_effective_inv_angstrom: qB,
    } = answer.data;
    if (![r, gA, gB].every(Array.isArray) || !Number.isFinite(qA) || !Number.isFinite(qB) ||
        qA <= 0 || qB <= qA) return null;
    const count = r.length;
    if (count < 2 || gA.length !== count || gB.length !== count || r[0] < 0) return null;

    let min = Infinity, max = -Infinity;
    for (let index = 0; index < count; index++) {
      if (!Number.isFinite(r[index]) || (index > 0 && r[index] <= r[index - 1]) ||
          !Number.isFinite(gA[index]) || !Number.isFinite(gB[index])) return null;
      min = Math.min(min, gA[index], gB[index]);
      max = Math.max(max, gA[index], gB[index]);
    }

    // Pixel coordinates only. Normalize before taking a span to keep finite data drawable.
    const rSpan = r[count - 1] - r[0];
    const scale = Math.max(Math.abs(min), Math.abs(max)) || 1;
    const gMin = min / scale;
    const gSpan = max / scale - gMin;
    const x = r.map(value => (12 + 336 * ((value - r[0]) / rSpan)).toFixed(2));
    const y = value => (gSpan ? 100 - 88 * ((value / scale - gMin) / gSpan) : 56).toFixed(2);
    const yA = gA.map(y);
    const yB = gB.map(y);
    const points = positions => x.map((value, index) => value + "," + positions[index]).join(" ");

    const root = document.createElement("section");
    root.className = "technique-probe";
    root.setAttribute("aria-label", "PDF curve comparison probe");

    const slider = document.createElement("input");
    slider.id = "pdf-comparison-sample";
    slider.type = "range";
    slider.min = "1";
    slider.max = String(count);
    slider.step = "1";
    slider.value = "1";
    const label = document.createElement("label");
    label.setAttribute("for", slider.id);
    label.textContent = "PDF comparison sample";
    const control = document.createElement("div");
    control.className = "technique-probe-control";
    control.append(label, slider);

    const readout = document.createElement("output");
    readout.id = "pdf-comparison-sample-readout";
    readout.className = "technique-probe-readout";
    readout.setAttribute("for", slider.id);
    readout.setAttribute("role", "status");
    readout.setAttribute("aria-atomic", "true");

    const accent = "var(--wb-accent, currentColor)";
    const ink = "var(--wb-ink, currentColor)";
    const panel = "var(--wb-panel, Canvas)";
    const stroke = {"vector-effect": "non-scaling-stroke"};
    const svg = svgElement("svg", {class: "pdf-comparison-trace", viewBox: "0 0 360 112", width: "100%",
      role: "img", "aria-label": "G(r) curves A and B with the selected sample marked", focusable: "false"});
    const guide = svgElement("line", {class: "pdf-comparison-sample-guide", y1: 12, y2: 100,
      stroke: "var(--wb-muted, currentColor)", ...stroke});
    const curveA = svgElement("polyline", {class: "pdf-comparison-curve-a", points: points(yA),
      fill: "none", stroke: accent, "stroke-width": 2, ...stroke});

    // The wider backing separates B's dashes from A's solid line where they coincide.
    const dashed = {points: points(yB), fill: "none", "stroke-dasharray": "5 7", "stroke-linecap": "round", ...stroke};
    const backing = svgElement("polyline", {class: "pdf-comparison-curve-b-backing", ...dashed,
      stroke: panel, "stroke-width": 5});
    const curveB = svgElement("polyline", {class: "pdf-comparison-curve-b", ...dashed, stroke: ink, "stroke-width": 2});
    const markerA = svgElement("circle", {class: "pdf-comparison-marker-a", r: 9,
      fill: panel, stroke: accent, "stroke-width": 2, ...stroke});
    const markerB = svgElement("polygon", {class: "pdf-comparison-marker-b", points: "0,-4 4,0 0,4 -4,0",
      fill: panel, stroke: ink, "stroke-width": 2, "stroke-linejoin": "round", ...stroke});
    svg.append(guide, curveA, backing, curveB, markerA, markerB);

    const caption = document.createElement("figcaption");
    caption.textContent = "G(r) (Å⁻²) versus r (Å). A uses a solid line and circle. B uses a dashed line and diamond.";
    const figure = document.createElement("figure");
    figure.className = "technique-probe-figure";
    figure.append(svg, caption);

    function update() {
      const index = Number(slider.value) - 1;
      const position = `Sample ${slider.value} of ${count}`;
      const distance = `r = ${r[index]} Å`;
      slider.setAttribute("aria-valuetext", `${position}, ${distance}`);
      readout.textContent = `${position} · ${distance} · G(r) A = ${gA[index]} Å⁻² · G(r) B = ${gB[index]} Å⁻² · ` +
        `Effective Qmax A = ${qA} Å⁻¹ · Effective Qmax B = ${qB} Å⁻¹`;
      guide.setAttribute("x1", x[index]);
      guide.setAttribute("x2", x[index]);
      markerA.setAttribute("cx", x[index]);
      markerA.setAttribute("cy", yA[index]);
      markerB.setAttribute("transform", `translate(${x[index]} ${yB[index]})`);
    }

    slider.addEventListener("input", update);
    root.append(control, readout, figure);
    update();
    return root;
  }

  globalThis.WorkbenchPdfComparisonProbe = {create};
})();
