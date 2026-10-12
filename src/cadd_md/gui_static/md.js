import { buildTabbedPanel } from "./common.js";

let cachedPanels = null;

const loadPanels = async () => {
  if (cachedPanels) return cachedPanels;
  const url = new URL(import.meta.url);
  const cb = url.searchParams.get("cb");
  const qs = cb ? `?cb=${encodeURIComponent(cb)}` : "";
  const loadOne = async (spec) => {
    try {
      return await import(spec);
    } catch (err) {
      const message = err?.message || String(err);
      throw new Error(`Failed to import ${spec}: ${message}`);
    }
  };
  const [openbpmd] = await Promise.all([loadOne(`./openbpmd_panel.js${qs}`)]);
  cachedPanels = {
    buildOpenBPMDPanel: openbpmd.buildOpenBPMDPanel,
  };
  return cachedPanels;
};

export default async function MDPage() {
  const { buildOpenBPMDPanel } = await loadPanels();
  return buildTabbedPanel({
    tabs: [{ label: "OpenBPMD", panel: buildOpenBPMDPanel() }],
  });
}
