export const defaultColor = "rgba(90, 150, 250, 0.6)";
export const notEnoughDataColor = "rgba(255, 255, 255, 0.15)";
export const highlightColor = "#e74c3c";
export const smallSize = 3;
export const smallSizeScale = 0.5;
export const defaultSize = 8;
export const highlightSize = 11;
export const highlightSizeScale = 1.375;

export const datasetManifest = [
  { id: "qwen4b-03-dsr", label: "Qwen3 4B (description + separate reviews) [94k points]", file: "./data/data_4b_tags.json", notes: "Averaged store description embedding + review embedding. Was supplied with game title, description, community-suggested game tags and user reviews. Reviews were embedded separately from each other, then averaged for this graph. Tends to mix more-played and less-played games together." },
  { id: "qwen4b-03-dcr", label: "Qwen3 4B (description + combined reviews) [94k points]", file: "./data/data_4b_reviewdoc.json", notes: "Averaged store description embedding + review embeddings. Was supplied with game title, description, community-suggested game tags and user reviews. Review embedding created by combining all reviews into a single large document. Tends to clump games with many reviews together." },
  //{ id: "qwen4b-03-neighbortest", label: "Qwen3 4B (combined reviews, 50 neighbor) [test db]", file: "./data/data_4b_reviewdoc_50n.json", notes: "Was supplied with game title, description, community-suggested game tags and user reviews. Review embedding created by combining all reviews into a single large document. Tends to clump games with many reviews together." },
  { id: "qwen4b-03-d", label: "Qwen3 4B (store description only) [141k points]", file: "./data/data_4b_desconly.json", notes: "Store description embedding only. Was supplied with game title, (full) store description, and community-suggested game tags. User reviews were not considered." },
  { id: "qwen4b-03-cr", label: "Qwen3 4B (combined reviews only) [94k points]", file: "./data/data_4b_combined_reviews.json", notes: "Combined review, embedding model saw all reviews for a game at once. Because of this, games with many reviews tend to get grouped together, and games with fewer reviews are grouped together. Reviews were embedded along with game title, (short) store description, and community-suggested game tags." },
  { id: "qwen4b-03-sr", label: "Qwen3 4B (separate reviews only) [94k points]", file: "./data/data_4b_separate_reviews.json", notes: "Separate review embeddings only, all reviews were embedded separately from each other, then averaged. Reviews were embedded along with game title, (short) store description, and community-suggested game tags. A point is included on the map if it has *any* of its reviews processed." },
  //{ id: "4b-ex-nt", label: "[Old] Qwen3 4B (no tags) [20% complete / stopped]", file: "./data/data_4b_exclusive_notags.json", notes: "Was supplied with game title, description, steam categories (NOT tags!) and user reviews. Reviews were embedded individually, then later re-combined for this graph." },
  //{ id: "4b-notags", label: "4B model (alt) - no user tags", file: "./data/data_4b_notags.json", notes: "Same as regular 4B model except if a game has no reviews or if its reviews aren't processed yet, then its position is based entirely off of its store description (instead of leaving it out from the map). All games are represented, but point positions are strange, not recommended." },
  //{ id: "06b-tags", label: "[Old] Qwen3 0.6B (separate reviews) [10% complete / stopped]", file: "./data/data_06b_tags.json", notes: "Was supplied with game title, description, community-suggested game tags and user reviews. Reviews were embedded individually, then later re-combined for this graph." },
  //{ id: "06b-notags", label: "[Old] Qwen3 0.6B (no tags) [60% complete / stopped]", file: "./data/data_06b_notags.json", notes: "Was supplied with game title, description, steam categories (NOT tags!) and user reviews. Reviews were embedded individually, then later re-combined for this graph." },
];

export const sharedDataUrl = "./data/shared.json";
export const datasetStorageKey = "steam-map-dataset-id";

export const layout = {
  dragmode: "pan",
  hovermode: "closest",
  margin: { l: 20, r: 20, t: 20, b: 20 },
  showlegend: false,
  paper_bgcolor: "#0b141a",
  plot_bgcolor: "#0f1a24",
  font: {
    family: "'Space Grotesk','Segoe UI',sans-serif",
    color: "#d9e6f2"
  },
  xaxis: {
    color: "#8aa2b5",
    gridcolor: "rgba(102,192,244,0.08)",
    zerolinecolor: "rgba(102,192,244,0.12)"
  },
  yaxis: {
    color: "#8aa2b5",
    gridcolor: "rgba(102,192,244,0.08)",
    zerolinecolor: "rgba(102,192,244,0.12)"
  },
  hoverlabel: {
    font: { color: "#0b141a", family: "'Space Grotesk','Segoe UI',sans-serif" }
  }
};

export const config = {
  scrollZoom: true,
  displaylogo: false,
  modeBarButtonsToRemove: [
    "sendChartToCloud", "select2d", "lasso2d", "zoom2d", "pan2d", "toImage",
    "zoomIn2d", "zoomOut2d", "autoScale2d"
  ],
  responsive: true
};

// Trace order is also the WebGL drawing order.
export const TRACE = Object.freeze({ background: 0, references: 1, search: 2, selection: 3 });
