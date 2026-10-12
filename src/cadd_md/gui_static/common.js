export const basePath = () => window.__BASE_PATH__ || "";

export const fetchJson = async (path, options = {}) => {
  const res = await fetch(`${basePath()}${path}`, {
    credentials: "same-origin",
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = data?.detail || `Request failed (${res.status})`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
};

export const styleTabButton = (btn) => {
  btn.style.border = "1px solid var(--tab-border, #e2e8f0)";
  btn.style.borderRadius = "0.2rem 0.2rem 0 0";
  btn.style.padding = "0.5rem 1rem";
  btn.style.cursor = "pointer";
  btn.style.background = "transparent";
  btn.style.color = "var(--tab-ink, #0f172a)";
};

export const buildTabbedPanel = ({ tabs = [] } = {}) => {
  const container = document.createElement("div");
  container.style.display = "grid";
  container.style.gap = "1rem";

  const tabsBar = document.createElement("div");
  tabsBar.style.display = "flex";
  tabsBar.style.gap = "0.6rem";
  tabsBar.style.flexWrap = "wrap";
  tabsBar.style.borderBottom = "1px solid var(--tab-border, #e2e8f0)";
  tabsBar.style.paddingBottom = "0.5rem";

  const content = document.createElement("div");
  const normalized = tabs.map((tab) => ({ ...tab, button: document.createElement("button") }));
  normalized.forEach((tab) => {
    tab.button.textContent = tab.label;
    styleTabButton(tab.button);
  });

  const setActive = (selected) => {
    normalized.forEach((tab) => {
      const btn = tab.button;
      btn.style.borderColor = "var(--tab-border, #e2e8f0)";
      btn.style.color = "var(--tab-ink, #0f172a)";
      btn.style.borderBottom = "2px solid transparent";
    });
    selected.button.style.borderColor = "var(--tab-active-border, #0ea5a4)";
    selected.button.style.color = "var(--tab-active-ink, #0f766e)";
    selected.button.style.borderBottom = "2px solid var(--tab-active-border, #0ea5a4)";
    content.replaceChildren(selected.panel);
  };

  normalized.forEach((tab) => {
    tab.button.onclick = () => setActive(tab);
    tabsBar.appendChild(tab.button);
  });
  if (normalized.length) setActive(normalized[0]);

  container.appendChild(tabsBar);
  container.appendChild(content);
  return container;
};

export const createAnalysisControls = () => {
  const controls = document.createElement("div");
  controls.style.display = "flex";
  controls.style.gap = "0.6rem";
  controls.style.flexWrap = "wrap";

  const jobSelect = document.createElement("select");
  jobSelect.style.padding = "0.5rem 0.7rem";
  jobSelect.style.border = "1px solid #e2e8f0";
  jobSelect.style.borderRadius = "0.6rem";
  jobSelect.style.minWidth = "320px";

  const refresh = document.createElement("button");
  refresh.textContent = "Refresh Jobs";
  refresh.style.border = "1px solid var(--border, #e2e8f0)";
  refresh.style.borderRadius = "0.6rem";
  refresh.style.padding = "0.5rem 0.8rem";
  refresh.style.background = "var(--panel-soft, #f8fafc)";
  refresh.style.color = "var(--ink, #0f172a)";
  refresh.style.cursor = "pointer";

  const analyze = document.createElement("button");
  analyze.textContent = "Load Analysis";
  analyze.style.border = "1px solid #0ea5a4";
  analyze.style.borderRadius = "0.6rem";
  analyze.style.padding = "0.5rem 0.8rem";
  analyze.style.background = "var(--action-bg, #0f766e)";
  analyze.style.borderColor = "var(--action-border, #0ea5a4)";
  analyze.style.color = "var(--action-ink, white)";
  analyze.style.cursor = "pointer";

  controls.appendChild(jobSelect);
  controls.appendChild(refresh);
  controls.appendChild(analyze);

  const status = document.createElement("div");
  status.style.minHeight = "1.2rem";
  return { controls, jobSelect, refresh, analyze, status };
};
