const PALETTE = [
  "#38bdf8", // Cyan
  "#4ade80", // Emerald
  "#fb7185", // Coral Rose
  "#e879f9", // Fuchsia
  "#fbbf24", // Amber
  "#fb923c", // Tangerine
  "#c084fc", // Violet
  "#34d399", // Mint
];

export function colorForClassId(classId = 0) {
  return PALETTE[Math.abs(Number(classId) || 0) % PALETTE.length];
}

export function colorForLabel(label = "", detections = []) {
  const match = detections.find((item) => item.label === label);
  if (match) {
    return colorForClassId(match.class_id);
  }
  let hash = 0;
  for (let i = 0; i < label.length; i += 1) {
    hash = (hash * 31 + label.charCodeAt(i)) >>> 0;
  }
  return PALETTE[hash % PALETTE.length];
}
