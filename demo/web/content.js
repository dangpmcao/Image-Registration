// Reader-facing text for the demo. Keys match the dataset ids and metric keys in data/index.json.

export const DATASETS = {
  nlst2023: { name: "Lung, two scans", source: "NLST",
    task: "The same person, scanned twice. They breathed in by different amounts, so the lungs have a different shape.",
    look: "The dome at the bottom of each lung, and the thin vessels inside. Color along the outer edges is often just tissue that only one scan covers." },
  lungct: { name: "Lung, breathing out and in", source: "LungCT",
    task: "The same person, breathing out in the fixed image and in for the moving image. The lungs move by about a centimeter.",
    look: "The bottom of the lungs and the vessels. The moving scan reaches lower than the fixed one, so a band at the bottom can never match." },
  acdc: { name: "Heart, 3D", source: "ACDC",
    task: "One heart at two moments of the same beat: relaxed in the fixed image, squeezed in the moving image.",
    look: "The bright round chamber in the heart. It has to grow back to its relaxed size." },
  sunnybrook: { name: "Heart, 3D", source: "Sunnybrook",
    task: "One heart at two moments of the same beat: relaxed in the fixed image, squeezed in the moving image.",
    look: "The bright round chamber and the dark muscle ring around it." },
  sunnybrook_2d: { name: "Heart, single slice", source: "Sunnybrook 2D",
    task: "One slice through a heart: relaxed in the fixed image, squeezed in the moving image.",
    look: "The bright chambers near the center. The rest of the body barely moves, so it should stay put." },
  oasis_2d: { name: "Brain, single slice", source: "OASIS 2D",
    task: "One slice from the brains of two different people.",
    look: "The dark cavities in the middle and the folds along the edge. Everyone folds differently, so a perfect match is not possible." },
  oasis_3d: { name: "Brain, 3D", source: "OASIS 3D",
    task: "The brains of two different people.",
    look: "The dark cavities in the middle and the folds along the edge. Everyone folds differently, so a perfect match is not possible." },
  ixi: { name: "Brain, two scan types", source: "IXI",
    task: "The same head in two kinds of MRI. The same tissue is bright in one and dark in the other.",
    look: "Outlines, not brightness. The overlay stays colored even when the images line up, so the checkerboard is the better view here." },
  abdomenctct: { name: "Abdomen, two patients", source: "Abdomen CT",
    task: "Two different patients. Organs differ in size, shape and position, which makes this the hardest set here.",
    look: "The liver at the upper left and the hip bones. DLIR fails on this dataset." },
  tcia_breast_nact: { name: "Breast, before and after contrast", source: "Breast MRI",
    task: "The same breast before and after a contrast agent is injected. This is the problem the 1999 paper was written for.",
    look: "The skin line and the chest muscle. The contrast agent makes some tissue brighter, so a little orange is expected." },
  mnist: { name: "Handwritten digit", source: "MNIST",
    task: "The same digit, shifted by a few pixels. The true shift is known, so the error can be measured exactly.",
    look: "Whether the two digits merge into one white shape." },
};

// Names of the three array axes when cut; anything not listed is an ordinary body scan.
export const PLANES = {
  default: ["From above", "From the front", "From the side"],
  ixi: ["From the side", "From above", "From the front"],
  tcia_breast_nact: ["From the side", "From above", "From the front"],
  acdc: ["Across the heart", "Along, 1", "Along, 2"],
  sunnybrook: ["Across the heart", "Along, 1", "Along, 2"],
};
// Datasets whose first axis is stored upside down.
export const FLIP_FIRST_AXIS = new Set(["lungct", "abdomenctct", "ixi"]);

export const METRICS = {
  dice: { name: "Overlap (Dice)", perfect: 1,
    help: "How well the labeled regions overlap. 1 is perfect, 0 is no overlap." },
  tre: { name: "Landmark error (TRE)", perfect: 0,
    help: "Average distance between matching points in the two images. 0 is perfect." },
  field_error: { name: "Shift error", perfect: 0,
    help: "Distance between the shift that was found and the true shift. 0 is perfect." },
  ncc: { name: "Similarity (NCC)", perfect: 1,
    help: "How closely light and dark areas agree. 1 is identical." },
  nmi: { name: "Shared information (NMI)", perfect: null,
    help: "How well one image predicts the other, even when their brightness differs. Higher is better, but no fixed value means perfect." },
};
export const FOLDING_HELP = "Share of the image where the bend folds over itself, which real tissue cannot do. 0% is best.";

export const MODES = {
  overlay: "Fixed is blue and the bent image is orange. Where they agree, the two add up to gray.",
  difference: "Black means no difference. The brighter the color, the larger the difference.",
  checker: "Tiles alternate between the two images. If they match, edges run on smoothly from tile to tile.",
  // det(J) of the fixed-to-moving field: below 1 (pink) means the tissue grew.
  jacobian: "Pink tissue was stretched and green tissue was squeezed. Red marks folds, which real tissue cannot do.",
};
