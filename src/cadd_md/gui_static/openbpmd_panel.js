import {
  backendSection,
  createPathOrFileInput,
  field,
  formatJobOptionLabel,
  input,
  numberInput,
  row,
  select,
  stepSection,
  submitBar,
  toolHero,
} from "../../assets/plugin_uikit.js";
import { basePath, buildTabbedPanel, createAnalysisControls, fetchJson } from "./common.js";

const buildOpenBPMDRunPanel = () => {
  const root = document.createElement("div");
  root.style.display = "grid";
  root.style.gap = "1rem";

  const hero = toolHero("OpenBPMD", "Configure and submit OpenBPMD binding-pose metadynamics jobs.");

  const inputMode = select([
    { value: "complex", label: "Complex PDB" },
    { value: "separate", label: "Protein + Ligand" },
  ]);
  const complexPicker = createPathOrFileInput(".pdb", {
    pathPlaceholder: "/shared/path/complex.pdb",
  });
  const proteinPicker = createPathOrFileInput(".pdb", {
    pathPlaceholder: "/shared/path/protein.pdb",
  });
  const ligandPicker = createPathOrFileInput(".sdf,.sd,.mol,.mol2", {
    pathPlaceholder: "/shared/path/ligand.sdf",
  });

  const complexRow = row([
    field("Complex PDB", complexPicker.wrap, {
      required: true,
      tip: "One PDB containing both protein and aligned ligand.",
    }),
  ]);
  const separateRow = row([
    field("Protein PDB", proteinPicker.wrap, {
      required: true,
      tip: "Protein-only PDB file.",
    }),
  ]);
  const setInputMode = () => {
    const mode = inputMode.value;
    complexRow.style.display = mode === "complex" ? "grid" : "none";
    separateRow.style.display = mode === "separate" ? "grid" : "none";
  };
  inputMode.onchange = setInputMode;

  const ligResname = input("text", "MOL");
  ligResname.value = "MOL";
  const ligandNetCharge = numberInput(0);
  ligandNetCharge.value = "";
  ligandNetCharge.placeholder = "Derived from ligand";
  const systemKind = select([
    { value: "dry", label: "Dry solute" },
    { value: "pocket_hydrated", label: "Certified pocket hydration" },
  ]);
  const manifestPicker = createPathOrFileInput(".json", {
    pathPlaceholder: "/shared/path/pocket.hydration.json",
  });
  const manifestRow = row([
    field("Hydration certificate", manifestPicker.wrap, { required: true }),
  ]);
  const updateManifest = () => {
    manifestRow.style.display = systemKind.value === "pocket_hydrated" ? "grid" : "none";
  };
  systemKind.onchange = updateManifest;
  updateManifest();
  const hydrogenPolicy = select([
    { value: "preserve", label: "Preserve protein hydrogens" },
    { value: "reduce", label: "Run Reduce explicitly" },
  ]);
  const solventPadding = numberInput(10);
  const saltConcentration = numberInput(0);
  const nreps = numberInput(10);
  const hillHeight = numberInput(0.05);
  const depositInterval = numberInput(1.0);
  const outputDirName = input("text", "output");
  outputDirName.value = "output";
  const analysisDirName = input("text", "analysis");
  analysisDirName.value = "analysis";
  const openbpmdScriptPath = createPathOrFileInput(".py", {
    pathPlaceholder: "/shared/path/openbpmd.py",
  });
  openbpmdScriptPath.modeSelect.value = "path";
  openbpmdScriptPath.pathInput.value = "";

  const inputStep = stepSection(1, "Inputs", "Choose system input mode and provide aligned structures.");
  inputStep.body.appendChild(
    row([
      field("Input mode", inputMode, {
        required: true,
        tip: "Either one complex PDB or separate protein and ligand files.",
      }),
    ])
  );
  inputStep.body.appendChild(complexRow);
  inputStep.body.appendChild(separateRow);
  inputStep.body.appendChild(row([
    field("Authoritative ligand (3D)", ligandPicker.wrap, {
      required: true,
      tip: "SDF, MOL, or MOL2 with explicit hydrogens and coordinates matching the complex. Required in both input modes.",
    }),
    field("Input solvent", systemKind, { tip: "Full solvent boxes are unsupported." }),
  ]));
  inputStep.body.appendChild(manifestRow);

  const paramStep = stepSection(2, "OpenBPMD Parameters", "Set OpenBPMD and preprocessing options.");
  paramStep.body.appendChild(
    row([
      field("Ligand residue name", ligResname, {
        tip: "Passed as -lig_resname to OpenBPMD.",
      }),
      field("Ligand net charge", ligandNetCharge, {
        tip: "Leave empty to derive charge from the ligand. A supplied value, including zero, must agree.",
      }),
      field("Hydrogen policy", hydrogenPolicy),
      field("Box padding (angstrom)", solventPadding),
      field("NaCl concentration (mol/L)", saltConcentration, { tip: "Neutralizing counterions are additional." }),
      field("Replicas", nreps),
      field("Hill height", hillHeight),
      field("Deposit interval", depositInterval),
      field("Output dir name", outputDirName),
      field("Analysis dir name", analysisDirName),
    ])
  );
  paramStep.body.appendChild(
    row([
      field("Override openbpmd.py (optional)", openbpmdScriptPath.wrap, {
        tip: "Leave empty to use vendored script bundled with caddforge-md.",
      }),
    ])
  );

  const runtimeStep = backendSection();
  const actions = submitBar("Submit OpenBPMD Job");

  const loadBackends = async () => {
    actions.setStatus("Detecting backends...");
    try {
      const data = await fetchJson("/api/v1/ext/md/openbpmd/backends");
      runtimeStep.setBackends(data.available || ["local"], data.default || "local");
      actions.setStatus("");
    } catch (err) {
      actions.setStatus(`Backend detection failed: ${err.message || err}`, "error");
    }
  };

  actions.button.onclick = async () => {
    try {
      actions.setBusy(true);
      const mode = inputMode.value;
      if (mode === "complex" && !complexPicker.hasSelection()) {
        throw new Error("Complex input is required.");
      }
      if (mode === "separate" && (!proteinPicker.hasSelection() || !ligandPicker.hasSelection())) {
        throw new Error("Protein and ligand inputs are required in separate mode.");
      }

      if (!ligandPicker.hasSelection()) {
        throw new Error("Authoritative ligand chemistry is required in both input modes.");
      }
      if (systemKind.value === "pocket_hydrated" && (mode !== "complex" || !manifestPicker.hasSelection())) {
        throw new Error("Pocket hydration requires a complex and its hydration certificate.");
      }
      const formData = new FormData();
      formData.append("backend", runtimeStep.backendSelect.value || "local");
      formData.append("job_name", runtimeStep.jobName.value || "");
      formData.append("lig_resname", ligResname.value || "MOL");
      formData.append("ligand_net_charge", ligandNetCharge.value.trim());
      formData.append("input_system_kind", systemKind.value);
      formData.append("hydrogen_policy", hydrogenPolicy.value);
      formData.append("solvent_padding_angstrom", solventPadding.value);
      formData.append("ionic_strength_molar", saltConcentration.value);
      ligandPicker.appendToFormData(formData, "ligand_file", "ligand_path");
      if (systemKind.value === "pocket_hydrated") {
        manifestPicker.appendToFormData(formData, "structure_manifest_file", "structure_manifest_path");
      }
      formData.append("nreps", String(Number(nreps.value || 10)));
      formData.append("hill_height", String(Number(hillHeight.value || 0.05)));
      formData.append("deposit_interval_ps", String(Number(depositInterval.value || 1.0)));
      formData.append("output_dir_name", outputDirName.value || "output");
      formData.append("analysis_dir_name", analysisDirName.value || "analysis");

      if (mode === "complex") {
        complexPicker.appendToFormData(formData, "complex_file", "complex_path");
      } else {
        proteinPicker.appendToFormData(formData, "protein_file", "protein_path");
      }

      if (openbpmdScriptPath.hasSelection()) {
        openbpmdScriptPath.appendToFormData(formData, "openbpmd_script_file", "openbpmd_script_path");
      }

      formData.append("slurm_partition", runtimeStep.slurm.partition.value || "");
      formData.append("slurm_time", runtimeStep.slurm.time.value || "");
      formData.append("slurm_account", runtimeStep.slurm.account.value || "");
      formData.append("slurm_nodes", String(Number(runtimeStep.slurm.nodes.value || 1)));
      formData.append("slurm_ntasks", String(Number(runtimeStep.slurm.ntasks.value || 1)));
      formData.append("slurm_cpus_per_task", String(Number(runtimeStep.slurm.cpusPerTask.value || 1)));
      formData.append("sbatch_options", runtimeStep.slurm.sbatchOptions.value || "");
      formData.append("slurm_setup_commands", runtimeStep.slurm.setupCommands.value || "");
      runtimeStep.slurm.envPackFile.appendToFormData(formData, "slurm_env_pack_file", "slurm_env_pack_path");
      runtimeStep.slurm.wheelhouseFile.appendToFormData(
        formData,
        "slurm_wheelhouse_file",
        "slurm_wheelhouse_path"
      );
      runtimeStep.slurm.requirementsFile.appendToFormData(
        formData,
        "slurm_requirements_file",
        "slurm_requirements_path"
      );

      actions.setStatus("Submitting job...");
      const response = await fetch(`${basePath()}/api/v1/ext/md/openbpmd/run-upload`, {
        method: "POST",
        body: formData,
        credentials: "same-origin",
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = payload?.detail || `Request failed (${response.status})`;
        throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
      }
      actions.setStatus(`Submitted job ${payload.job_id} on backend ${payload.backend}.`, "success");
    } catch (err) {
      actions.setStatus(`Submission failed: ${err.message || err}`, "error");
    } finally {
      actions.setBusy(false);
    }
  };

  root.appendChild(hero);
  root.appendChild(inputStep.panel);
  root.appendChild(paramStep.panel);
  root.appendChild(runtimeStep.panel);
  root.appendChild(actions.container);
  setInputMode();
  loadBackends();
  return root;
};

const buildOpenBPMDAnalysisPanel = () => {
  const container = document.createElement("div");
  container.style.display = "grid";
  container.style.gap = "1rem";

  const { controls, jobSelect, refresh, analyze, status } = createAnalysisControls();

  const summaryCard = document.createElement("div");
  summaryCard.style.border = "1px solid var(--border, #e2e8f0)";
  summaryCard.style.borderRadius = "0.6rem";
  summaryCard.style.padding = "0.8rem";
  summaryCard.style.background = "var(--card, #ffffff)";
  summaryCard.style.display = "grid";
  summaryCard.style.gap = "0.5rem";
  summaryCard.style.display = "none";

  const artifactCard = document.createElement("div");
  artifactCard.style.border = "1px solid var(--border, #e2e8f0)";
  artifactCard.style.borderRadius = "0.6rem";
  artifactCard.style.padding = "0.8rem";
  artifactCard.style.background = "var(--card, #ffffff)";
  artifactCard.style.display = "grid";
  artifactCard.style.gap = "0.5rem";
  artifactCard.style.display = "none";

  const openImageModal = (image) => {
    const modal = document.createElement("div");
    modal.style.position = "fixed";
    modal.style.inset = "0";
    modal.style.background = "rgba(15, 23, 42, 0.7)";
    modal.style.display = "flex";
    modal.style.alignItems = "center";
    modal.style.justifyContent = "center";
    modal.style.zIndex = "999";

    const content = document.createElement("div");
    content.style.background = "white";
    content.style.borderRadius = "0.8rem";
    content.style.padding = "1rem";
    content.style.maxWidth = "90vw";
    content.style.maxHeight = "90vh";
    content.style.display = "grid";
    content.style.gap = "0.6rem";

    const header = document.createElement("div");
    header.style.display = "flex";
    header.style.justifyContent = "space-between";
    header.style.alignItems = "center";
    const title = document.createElement("strong");
    title.textContent = image.name;
    const close = document.createElement("button");
    close.textContent = "Close";
    close.style.border = "1px solid #e2e8f0";
    close.style.borderRadius = "0.6rem";
    close.style.padding = "0.3rem 0.8rem";
    close.style.cursor = "pointer";
    header.appendChild(title);
    header.appendChild(close);

    const img = document.createElement("img");
    img.src = image.url;
    img.alt = image.name;
    img.style.maxWidth = "100%";
    img.style.maxHeight = "70vh";
    img.style.transformOrigin = "top left";
    let zoom = 1;
    const updateCursor = () => {
      img.style.cursor = zoom >= 2 ? "zoom-out" : "zoom-in";
    };
    updateCursor();
    img.onclick = () => {
      zoom = zoom >= 2 ? 1 : zoom + 0.5;
      img.style.transform = `scale(${zoom})`;
      updateCursor();
    };
    img.onmousemove = updateCursor;

    const imgScroll = document.createElement("div");
    imgScroll.style.overflow = "auto";
    imgScroll.style.maxHeight = "70vh";
    imgScroll.style.maxWidth = "80vw";
    const imgInner = document.createElement("div");
    imgInner.style.display = "inline-block";
    imgInner.appendChild(img);
    imgScroll.appendChild(imgInner);

    content.appendChild(header);
    content.appendChild(imgScroll);
    modal.appendChild(content);
    modal.onclick = () => document.body.removeChild(modal);
    close.onclick = () => document.body.removeChild(modal);
    content.onclick = (event) => event.stopPropagation();
    document.body.appendChild(modal);
  };

  const loadJobs = async () => {
    status.style.color = "var(--ink, #334155)";
    status.textContent = "Loading jobs...";
    try {
      const data = await fetchJson("/api/v1/ext/md/openbpmd/jobs");
      const items = data.items || [];
      jobSelect.replaceChildren();
      items.forEach((job) => {
        const option = document.createElement("option");
        option.value = job.job_id;
        option.textContent = formatJobOptionLabel(job);
        jobSelect.appendChild(option);
      });
      status.textContent = items.length ? "" : "No OpenBPMD jobs found.";
    } catch (err) {
      status.style.color = "var(--danger-dark, #b91c1c)";
      status.textContent = `Failed to load jobs: ${err.message || err}`;
    }
  };

  const renderSummary = (payload) => {
    summaryCard.replaceChildren();
    const title = document.createElement("h4");
    const jobName = String(payload?.job_name || "").trim();
    title.textContent = jobName ? `Analysis Summary of job ${jobName}` : "Analysis Summary";
    title.style.margin = "0";
    summaryCard.appendChild(title);

    const summary = payload.analysis_summary || payload.summary?.analysis || payload.summary || {};
    const tableWrap = document.createElement("div");
    tableWrap.style.overflowX = "auto";
    tableWrap.style.border = "1px solid var(--border, #e2e8f0)";
    tableWrap.style.borderRadius = "0.5rem";

    const table = document.createElement("table");
    table.style.width = "100%";
    table.style.borderCollapse = "collapse";
    table.style.fontSize = "0.92rem";
    tableWrap.appendChild(table);

    const header = document.createElement("tr");
    ["Metric", "Value"].forEach((text) => {
      const th = document.createElement("th");
      th.textContent = text;
      th.style.textAlign = "left";
      th.style.padding = "0.55rem 0.65rem";
      th.style.borderBottom = "1px solid var(--border, #e2e8f0)";
      th.style.background = "var(--panel-soft, #f8fafc)";
      th.style.color = "var(--ink, #0f172a)";
      header.appendChild(th);
    });
    table.appendChild(header);

    const entries = Object.entries(summary || {});
    if (!entries.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 2;
      td.textContent = "No summary data available.";
      td.style.padding = "0.65rem";
      td.style.color = "var(--muted, #64748b)";
      tr.appendChild(td);
      table.appendChild(tr);
    } else {
      entries.forEach(([key, value]) => {
        const tr = document.createElement("tr");
        tr.style.background = "transparent";
        tr.onmouseenter = () => {
          tr.style.background = "var(--nav-hover-bg, rgba(14, 165, 164, 0.08))";
        };
        tr.onmouseleave = () => {
          tr.style.background = "transparent";
        };
        const keyTd = document.createElement("td");
        keyTd.textContent = key;
        keyTd.style.padding = "0.5rem 0.65rem";
        keyTd.style.borderBottom = "1px solid var(--border, #e2e8f0)";
        keyTd.style.color = "var(--ink, #0f172a)";

        const valueTd = document.createElement("td");
        const rendered =
          value !== null && typeof value === "object" ? JSON.stringify(value) : String(value);
        valueTd.textContent = rendered;
        valueTd.style.padding = "0.5rem 0.65rem";
        valueTd.style.borderBottom = "1px solid var(--border, #e2e8f0)";
        valueTd.style.color = "var(--ink, #0f172a)";
        valueTd.style.wordBreak = "break-word";

        tr.appendChild(keyTd);
        tr.appendChild(valueTd);
        table.appendChild(tr);
      });
    }

    summaryCard.appendChild(tableWrap);
  };

  const renderArtifacts = (payload) => {
    artifactCard.replaceChildren();
    const title = document.createElement("h4");
    title.textContent = "Artifacts";
    title.style.margin = "0";
    artifactCard.appendChild(title);

    const list = document.createElement("div");
    list.style.display = "grid";
    list.style.gap = "0.4rem";

    const items = payload.artifacts || [];
    const imageItems = items.filter((item) => String(item.name || "").toLowerCase().endsWith(".png"));
    if (!items.length) {
      const empty = document.createElement("div");
      empty.textContent = "No artifacts found.";
      empty.style.color = "var(--muted, #64748b)";
      list.appendChild(empty);
    } else {
      items.forEach((item) => {
        const link = document.createElement("a");
        link.href = `${basePath()}${item.url}`;
        link.textContent = item.name;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.style.color = "var(--brand-dark, #0f766e)";
        list.appendChild(link);
      });
    }

    if (imageItems.length) {
      const imageTitle = document.createElement("h4");
      imageTitle.textContent = "Plots";
      imageTitle.style.margin = "0.4rem 0 0";
      artifactCard.appendChild(imageTitle);

      const imageGrid = document.createElement("div");
      imageGrid.style.display = "grid";
      imageGrid.style.gap = "0.6rem";
      imageGrid.style.gridTemplateColumns = "repeat(auto-fit, minmax(180px, 1fr))";
      imageItems.forEach((image) => {
        const imgWrap = document.createElement("div");
        imgWrap.style.display = "grid";
        imgWrap.style.gap = "0.3rem";

        const img = document.createElement("img");
        img.src = `${basePath()}${image.url}`;
        img.alt = image.name;
        img.style.width = "100%";
        img.style.borderRadius = "0.4rem";
        img.style.cursor = "zoom-in";
        img.onclick = () => openImageModal({ name: image.name, url: `${basePath()}${image.url}` });

        const label = document.createElement("span");
        label.textContent = image.name;
        label.style.fontSize = "0.75rem";
        label.style.color = "var(--muted, #64748b)";

        imgWrap.appendChild(img);
        imgWrap.appendChild(label);
        imageGrid.appendChild(imgWrap);
      });
      artifactCard.appendChild(imageGrid);
    }
    artifactCard.appendChild(list);
  };

  analyze.onclick = async () => {
    const jobId = jobSelect.value;
    if (!jobId) {
      status.style.color = "var(--danger-dark, #b91c1c)";
      status.textContent = "Select a job first.";
      return;
    }
    status.style.color = "var(--ink, #334155)";
    status.textContent = "Loading analysis...";
    try {
      const payload = await fetchJson(`/api/v1/ext/md/openbpmd/analysis/${jobId}`);
      renderSummary(payload);
      renderArtifacts(payload);
      summaryCard.style.display = "grid";
      artifactCard.style.display = "grid";
      status.style.color = "var(--brand-dark, #0f766e)";
      status.textContent = `Loaded analysis for ${jobId}.`;
    } catch (err) {
      summaryCard.style.display = "none";
      artifactCard.style.display = "none";
      status.style.color = "var(--danger-dark, #b91c1c)";
      status.textContent = `Analysis failed: ${err.message || err}`;
    }
  };

  refresh.onclick = loadJobs;

  container.appendChild(controls);
  container.appendChild(status);
  container.appendChild(summaryCard);
  container.appendChild(artifactCard);

  loadJobs();
  return container;
};

export const buildOpenBPMDPanel = () =>
  buildTabbedPanel({
    tabs: [
      { label: "Run", panel: buildOpenBPMDRunPanel() },
      { label: "Analysis", panel: buildOpenBPMDAnalysisPanel() },
    ],
  });
