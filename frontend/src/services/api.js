const API_BASE_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

export function getApiBaseUrl() {
  return API_BASE_URL;
}

async function parseJsonOrThrow(response) {
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const message =
      (payload && (payload.detail || payload.message)) ||
      `Request failed with status ${response.status}`;
    throw new Error(message);
  }
  return payload;
}

export async function checkHealth() {
  const response = await fetch(`${API_BASE_URL}/health`);
  return parseJsonOrThrow(response);
}

export async function switchModel(modelName) {
  const response = await fetch(`${API_BASE_URL}/model`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_name: modelName }),
  });
  return parseJsonOrThrow(response);
}

export async function fetchClassesConfig() {
  const response = await fetch(`${API_BASE_URL}/classes`);
  return parseJsonOrThrow(response);
}

export async function updateActiveClasses(classes) {
  const response = await fetch(`${API_BASE_URL}/classes`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ classes }),
  });
  return parseJsonOrThrow(response);
}

export async function detectWebcamFrame(
  blob,
  { confidence = 0.4, imgsz = 416, recordHistory = false, deskMode = true } = {}
) {
  const formData = new FormData();
  formData.append("file", blob, "frame.jpg");

  const params = new URLSearchParams({
    confidence: String(confidence),
    imgsz: String(imgsz),
    include_annotated: "false",
    record_history: String(recordHistory),
    desk_mode: String(deskMode),
  });

  const response = await fetch(`${API_BASE_URL}/detect?${params.toString()}`, {
    method: "POST",
    body: formData,
  });
  return parseJsonOrThrow(response);
}

export async function detectUploadedImage(
  file,
  { confidence = 0.4, imgsz = 416 } = {}
) {
  const formData = new FormData();
  formData.append("file", file, file.name || "upload.jpg");

  const params = new URLSearchParams({
    confidence: String(confidence),
    imgsz: String(imgsz),
  });

  const response = await fetch(`${API_BASE_URL}/detect-image?${params.toString()}`, {
    method: "POST",
    body: formData,
  });
  return parseJsonOrThrow(response);
}

export async function fetchDetectionHistory(limit = 20) {
  const response = await fetch(`${API_BASE_URL}/detection-history?limit=${limit}`);
  return parseJsonOrThrow(response);
}

export async function clearDetectionHistory() {
  const response = await fetch(`${API_BASE_URL}/detection-history`, {
    method: "DELETE",
  });
  return parseJsonOrThrow(response);
}

export async function explainUploadedImage(file, counts = {}) {
  const formData = new FormData();
  formData.append("file", file, file.name || "upload.jpg");
  formData.append("counts_json", JSON.stringify(counts));

  const response = await fetch(`${API_BASE_URL}/explain-image`, {
    method: "POST",
    body: formData,
  });
  return parseJsonOrThrow(response);
}
