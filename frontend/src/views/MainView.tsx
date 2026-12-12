import { useMemo, useState } from "react";
import type { DatasetSummary } from "../api/client";
import { fourDOf } from "../components/FourDCalibrationInfo";
import { setCalibrationSwitches } from "../state/calibration";
import { segmented } from "./FourDView";
import { allDatasets, isColumnItem, planeSize, useDatasets } from "../state/datasets";
import { useAlignment } from "../state/alignment";
import { isLineScan } from "../format";
import { PluginItemView } from "../plugins/ItemView";
import { AlignmentWorkspace } from "./AlignmentWorkspace";
import { FourDView } from "./FourDView";
import { ImagesView } from "./ImagesView";
import { LineScanView } from "./LineScanView";
import { SpectrumImageView } from "./SpectrumImageView";
import { SpectrumView } from "./SpectrumView";
import { StackView } from "./StackView";
import { StructureView } from "../components/StructureInfo";
import { MOD } from "../keyboard";

/** Shows exactly the highlighted datasets: one spectrum image, stack or
 * spectrum (if any) with the highlighted images overlaid in colour. */
export function MainView() {
  const files = useDatasets((s) => s.files);
  const selection = useDatasets((s) => s.selection);
  const alignOpen = useAlignment((s) => s.openId);
  const inPluginProject = useDatasets((s) => !!s.files.find((f) => f.id === s.active)?.plugin);
  const selected = useMemo(() => {
    const byId = new Map(allDatasets(files).map((d) => [d.id, d]));
    return selection.map((id) => byId.get(id)).filter((d): d is DatasetSummary => !!d);
  }, [files, selection]);

  if (!selected.length) {
    if (inPluginProject) return <div className="placeholder" />;
    return (
      <div className="placeholder">
        <h1>Nothing selected</h1>
        <p className="muted">
          Click a dataset to view it; shift-click others to add them to the view.
          {!files.length && ` Open files with Open… (${MOD}+O).`}
        </p>
      </div>
    );
  }

  const primary = selected.find((d) => d.kind !== "image" && !isColumnItem(d));
  const images = selected.filter((d) => d.kind === "image");
  // Column items (kemstem) are drawn over the image they came from: shown
  // as the background when it isn't highlighted itself.
  const items = primary ? [] : selected.filter(isColumnItem);
  const byId = new Map(allDatasets(files).map((d) => [d.id, d]));
  const imageOfItem = (d: DatasetSummary) => {
    let up: DatasetSummary | undefined = d;
    while (up && up.atomic?.output !== "columns" && isColumnItem(up)) up = byId.get(up.parent_id ?? "");
    return up?.atomic?.output === "columns" ? byId.get(up.parent_id ?? "") : undefined;
  };
  const implied = [...new Map(items.map(imageOfItem).filter((d): d is DatasetSummary => !!d && !images.some((x) => x.id === d.id)).map((d) => [d.id, d])).values()];

  // Keyed by the primary dataset and its revision: each gets fresh view
  // state, and so does rebinned data.
  const key = primary && `${primary.id}@${primary.revision}`;
  // Bragg vectors (a table): shown on their 4D-STEM data's patterns.
  if (primary?.origin === "disks") {
    const cube = byId.get(primary.parent_id ?? "");
    if (cube?.kind === "4dstem") return <FourDView key={`${cube.id}@${cube.revision}`} ds={cube} vectors />;
  }
  if (primary?.structure) return <StructureView key={primary.id} d={primary} />;
  // A Structure's templates: the Structure, its Templates tab on them.
  if (primary?.origin === "templates" && primary.templates) {
    const structure = byId.get(primary.parent_id ?? "");
    if (structure?.structure) return <StructureView key={structure.id} d={structure} templatesId={primary.id} />;
  }
  switch (primary?.kind) {
    case "spectrum_image":
      if (isLineScan(primary)) return <LineScanView key={key} ds={primary} />;
      return <SpectrumImageView key={key} ds={primary} images={images} />;
    case "stack":
      // Drift correction of this stack fills the viewer while it is open.
      if (alignOpen === primary.id) return <AlignmentWorkspace key={key} ds={primary} />;
      return (
        <StackView
          key={key}
          ds={primary}
          images={images}
          others={selected.filter((d) => d.kind === "stack" && d.id !== primary.id)}
        />
      );
    case "spectrum":
      return <SpectrumView key={key} ds={primary} />;
    case "4dstem":
      return <FourDView key={key} ds={primary} />;
    case "item":
      return <PluginItemView key={key} d={primary} />;
    case undefined: {
      const shown = [...images, ...implied];
      if (!shown.length) return <div className="placeholder"><p className="muted">Its image is gone.</p></div>;
      const [w, h] = planeSize(shown[0]);
      // A Bragg vector map on its own: shown raw or calibrated.
      const footer = shown.length === 1 && shown[0].origin === "bragg-map" ? <BvmSwitch bvm={shown[0]} /> : undefined;
      return <ImagesView key={`images:${w}x${h}`} images={shown} items={items} implied={implied.map((d) => d.id)} footer={footer} />;
    }
    default:
      return (
        <div className="placeholder">
          <h1>{primary?.title}</h1>
          <p className="muted">This kind of dataset can't be displayed yet.</p>
        </div>
      );
  }
}

/** Under a Bragg vector map: its view raw (pattern px, as found) or with
 * its data's calibrations switched on (Info tab), made again at once. */
function BvmSwitch({ bvm }: { bvm: DatasetSummary }) {
  const files = useDatasets((s) => s.files);
  const cube = fourDOf(bvm, allDatasets(files));
  const [error, setError] = useState<string | null>(null);
  if (!cube) return null;
  const on = cube.calibration?.enabled ?? {};
  const anyOn = !!(on.origin || on.ellipse || on.scale);
  const shown = (bvm.disks as { map?: { view?: "raw" | "calibrated" } } | null | undefined)?.map?.view ?? "raw";
  const set = (view: "raw" | "calibrated") =>
    setCalibrationSwitches(cube.id, { view }).then(() => setError(null), (e: Error) => setError(e.message));
  return (
    <div className="stack-bar fourd-bar">
      {segmented("Bragg vector map", [
        { id: "raw", label: "Raw", title: "The disks as found (pattern pixels)" },
        {
          id: "calibrated", label: "Calibrated", disabled: !anyOn,
          title: anyOn ? "With the calibrations switched on in the Info tab" : "Switch a calibration on first (Info tab)",
        },
      ], shown, (v) => void set(v))}
      {error && <span className="field-error small">{error}</span>}
    </div>
  );
}
