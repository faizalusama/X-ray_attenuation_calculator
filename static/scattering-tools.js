"use strict";
(function () {
  const $ = s => document.querySelector(s);
  const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const number = value => value == null ? "undefined" : typeof value === "number" ? (value !== 0 && (Math.abs(value) < 0.001 || Math.abs(value) >= 100000) ? value.toExponential(5) : value.toLocaleString("en-US", {maximumSignificantDigits: 6, useGrouping: false})) : String(value);
  const colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"];
  const standaloneTools = ["tomo_sampling", "guinier", "pdf_window", "projection"];
  let latest = null, revision = 0, timer, schematics = null;
  function invalidate() {
    schematics?.clear($("#st-tool").value);
    revision++; latest = null; $("#st-output").innerHTML = ""; $("#st-output").dataset.tool = ""; $("#st-status").textContent = "Waiting for updated calculation."; $("#st-export").disabled = true; $("#st-export-csv").disabled = true;
  }
  function curvesCSV(answer) {
    const rows = [["plot", "curve", "x", "x_units", "y", "y_units"]];
    for (const p of answer.plots) for (const t of p.traces) p.x.forEach((x,i) => rows.push([p.title,t.name,x,p.xlabel,t.y[i],p.ylabel]));
    return rows.map(row => row.map(value => '"' + String(value).replaceAll('"','""') + '"').join(",")).join("\r\n") + "\r\n";
  }
  function draw(answer) {
    schematics?.update(answer);
    $("#st-output").dataset.tool = answer.tool;
    // A powder figure's 2θ values only make sense with the native wavelength.
    const wavelength = answer.values.find(v => v.label === "Wavelength" && v.unit === "Å");
    $("#st-output").innerHTML = '<div class="ts-cards">' + answer.values.map(v => '<article class="ts-card"><div class="ts-card-label">' + esc(v.label) + '</div><div class="ts-card-value">' + esc(number(v.value)) + ' <span>' + esc(v.unit) + '</span></div></article>').join("") + '</div>' +
      '<ul>' + answer.notes.map(note => '<li>' + esc(note) + '</li>').join("") + '</ul>' +
      answer.tables.map(t => '<div class="ts-table-wrap" tabindex="0" role="region" aria-label="' + esc(t.caption) + '"><table class="ts-table"><caption>' + esc(t.caption) + '</caption><thead><tr>' + t.headers.map(h => '<th scope="col">' + esc(h) + '</th>').join("") + '</tr></thead><tbody>' + t.rows.map(row => '<tr>' + row.map((v,i) => (i ? '<td>' : '<th scope="row">') + esc(number(v)) + (i ? '</td>' : '</th>')).join("") + '</tr>').join("") + '</tbody></table></div>').join("") +
      '<div class="ts-plots">' + answer.plots.map((p,i) => '<div id="st-plot-' + i + '" class="ts-plot" role="img" aria-label="' + esc(p.title) + '"></div>').join("") + '</div>';
    const probeOptions = {
      guinier: {
        module: globalThis.WorkbenchGuinierProbe, heading: "Explore fit residuals",
        figure: {title: "Guinier residuals vs. q² (Å⁻²)", filename: "guinier-residual-probe.svg"},
      },
      tomo_sampling: {
        module: globalThis.WorkbenchTomoViewProbe, heading: "Explore acquisition angles",
        figure: {title: "Parallel-beam tomography view", filename: "tomography-acquisition-view.svg"},
      },
      pdf_window: {
        module: globalThis.WorkbenchPdfComparisonProbe, heading: "Compare PDF curves at r",
        figure: {title: "PDF at two Q cutoffs", filename: "pdf-qmax-comparison.svg"},
      },
      powder: {
        module: globalThis.WorkbenchPowderPeakProbe, heading: "Explore powder diffraction peaks",
        figure: {title: "Powder diffraction peaks" + (wavelength ? ` at λ = ${wavelength.value} Å` : ""),
          filename: "powder-peak-probe.svg"},
      },
    }[answer.tool];
    const probe = probeOptions?.module?.create(answer);
    if (probe) {
      const heading = document.createElement("h3");
      heading.textContent = probeOptions.heading;
      probe.prepend(heading);
      if (probeOptions.figure) {
        const saveFigure = globalThis.WorkbenchProbeFigureExport?.createButton({
          ...probeOptions.figure,
          svg: probe.querySelector("svg"),
          readout: probe.querySelector(".technique-probe-readout"),
          caption: ["pdf_window", "powder"].includes(answer.tool) ? probe.querySelector("figcaption") : undefined,
          download: window.AttenuationWorkbench.download,
        });
        if (saveFigure) probe.append(saveFigure);
      }
      $("#st-output .ts-plots").before(probe);
    }
    const powderCsv = globalThis.WorkbenchPowderPeakCsv?.serialize(answer);
    if (powderCsv != null) {
      const savePeaks = document.createElement("button");
      savePeaks.type = "button";
      savePeaks.className = "button outline";
      savePeaks.textContent = "Download peak groups CSV";
      savePeaks.addEventListener("click", () => {
        window.AttenuationWorkbench.download(powderCsv, "powder-peak-groups.csv", "text/csv;charset=utf-8");
      });
      $("#st-output .ts-plots").before(savePeaks);
    }
    if (!window.Plotly) return;
    const theme = getComputedStyle(document.documentElement);
    const panel = theme.getPropertyValue("--wb-panel").trim();
    const grid = theme.getPropertyValue("--wb-border").trim();
    const ink = theme.getPropertyValue("--wb-ink").trim();
    answer.plots.forEach((p,i) => window.Plotly.react("st-plot-" + i,
      p.traces.map((t, j) => {
        const color = colors[j % colors.length];
        return {type: "scatter", mode: t.mode ?? "lines", name: t.name, x: p.x, y: t.y,
          marker: {color, size: 8, symbol: "circle-open", line: {width: 1.5}}, line: {width: 2.5, color}};
      }),
      {title: {text: p.title, font: {size: 15}}, margin: {l: 72, r: 18, t: 48, b: 62}, xaxis: {title: {text: p.xlabel}, gridcolor: grid, automargin:true},
        yaxis: {title: {text: p.ylabel}, type: p.log_y ? "log" : "linear", gridcolor: grid, automargin:true}, font: {size: 13, color: ink},
        paper_bgcolor: panel, plot_bgcolor: panel, legend: {orientation: "h"}},
      {responsive: true, displayModeBar: false}));
  }
  async function run() {
    clearTimeout(timer); // A manual run also consumes the pending input update.
    if ($("#view-tools").hidden) return;
    const api = window.AttenuationWorkbench, layers = api.layers();
    const tool = $("#st-tool").value;
    const needsLayer = !standaloneTools.includes(tool) && tool !== "detector";
    $("#st-layer-label").hidden = !needsLayer;
    document.querySelectorAll("[data-st-tool]").forEach(panel => { panel.hidden = panel.dataset.stTool !== tool; });
    invalidate(); const id = revision;
    const energy = api.referenceEnergy();
    if ((needsLayer && !layers.length) || (!standaloneTools.includes(tool) && !energy)) return;
    const select = $("#st-layer"), kept = Math.min(Number(select.value) || 0, layers.length - 1);
    select.innerHTML = layers.map((layer,i) => '<option value="' + i + '">' + esc(layer.name) + '</option>').join(""); select.value = String(kept);
    document.querySelectorAll("[data-layer-choice]").forEach(s => {
      const previous = s.value, value = previous === "" ? Math.min(1, layers.length-1) : Math.min(Number(previous), layers.length-1);
      s.innerHTML = layers.map((layer,i) => '<option value="' + i + '">' + esc(layer.name) + '</option>').join(""); s.value = String(value);
    });
    const payload = {tool};
    if (!standaloneTools.includes(tool)) payload.energy_keV = energy;
    if (needsLayer) Object.assign(payload, {layer: layers[kept], layers});
    document.querySelectorAll('[data-st-tool="' + tool + '"] [data-arg]').forEach(input => {
      payload[input.dataset.arg] = input.type === "checkbox" ? input.checked : (input.type === "number" || input.hasAttribute("data-number")) ? (input.value.trim() === "" ? null : Number(input.value)) : input.value;
    });
    // File.text() used to discard a leading UTF-8 BOM before this parser saw it.
    if (tool === "pdf") payload.sq_data = payload.sq_data.replace(/^\uFEFF/, "");
    $("#st-status").textContent = "Calculating…";
    try {
      const response = await fetch("/api/scattering-tools", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
      const answer = await response.json(); if (id !== revision) return;
      if (!response.ok) throw new Error(answer.detail || "Scattering calculation failed.");
      latest = {...answer, configuration: payload}; draw(answer); $("#st-export").disabled = false; $("#st-export-csv").disabled = !answer.plots.length;
      $("#st-status").textContent = standaloneTools.includes(tool) ? "Calculation complete. Inputs and results are ready to export." :
        "Calculated at " + energy + " keV. Export includes inputs and data provenance.";
    } catch (exception) { if (id === revision) $("#st-status").textContent = exception.message; }
  }
  function schedule() { clearTimeout(timer); timer = setTimeout(run, 250); }
  function install() {
    globalThis.WorkbenchGuinierFileImport?.install(
      $("#st-guinier-file"),
      $('[data-st-tool="guinier"] [data-arg="intensity_data"]'),
      $("#st-guinier-import-status")
    );
    globalThis.WorkbenchGuinierFileImport?.install(
      $("#st-pdf-window-file"),
      $('[data-st-tool="pdf_window"] textarea[data-arg="sq_data"]'),
      $("#st-pdf-window-import-status"),
      {dataLabel: "S(Q) data"}
    );
    const pdfData = $("#st-sq-data"), pdfImportStatus = $("#st-sq-import-status");
    if (pdfImportStatus) {
      globalThis.WorkbenchGuinierFileImport?.install(
        $("#st-sq-file"), pdfData, pdfImportStatus, {dataLabel: "S(Q) data"}
      );
    }
    schematics = window.TechniqueSchematics.create($("#st-schematic"), (field, value) => {
      const input = document.querySelector('[data-st-tool="' + $("#st-tool").value + '"] [data-arg="' + field + '"]');
      input.value = value;
      input.dispatchEvent(new Event("input", {bubbles: true}));
    });
    $("#st-demo-pdf").addEventListener("click", () => {
      const rows = Array.from({length: 4001}, (_,i) => { const q = i/100; return q + "," + (1 + (q === 0 ? 3 : Math.exp(-q)*Math.sin(3*q)/q)); });
      pdfData.value = "q,S\n" + rows.join("\n");
      if (pdfImportStatus) pdfImportStatus.textContent = "";
      pdfData.dispatchEvent(new Event("input", {bubbles: true}));
    });
    $("#st-tool").addEventListener("change", () => { invalidate(); schedule(); });
    $("#st-controls").addEventListener("input", event => {
      if (event.target.type === "file") return; // A successful read dispatches input on the textarea.
      invalidate(); schedule();
    });
    $("#st-run").addEventListener("click", run);
    $("#st-export-csv").addEventListener("click", () => { if (latest) window.AttenuationWorkbench.download(curvesCSV(latest), "scattering-tools.csv", "text/csv;charset=utf-8"); });
    $("#st-export").addEventListener("click", () => { if (latest) window.AttenuationWorkbench.download(JSON.stringify(latest,null,2) + "\n", "scattering-tools.json", "application/json"); });
    window.addEventListener("attenuation:update", schedule);
  }
  if (typeof module !== "undefined") module.exports = {curvesCSV};
  if (typeof document !== "undefined") document.addEventListener("DOMContentLoaded", install);
})();
