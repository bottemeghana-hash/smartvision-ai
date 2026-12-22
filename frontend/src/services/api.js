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

async function requestJson(path, options) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, options);
  } catch {
    throw new Error(
      `Cannot reach backend at ${API_BASE_URL}. Start the local FastAPI backend on port 8000, or connect a hosted backend via VITE_API_URL.`
    );
  }
  return parseJsonOrThrow(response);
}

export async function checkHealth() {
  return requestJson("/health");
}

export async function switchModel(modelName) {
  return requestJson("/model", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_name: modelName }),
  });
}

export async function fetchClassesConfig() {
  return requestJson("/classes");
}

export async function updateActiveClasses(classes) {
  return requestJson("/classes", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ classes }),
  });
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

  return requestJson(`/detect?${params.toString()}`, {
    method: "POST",
    body: formData,
  });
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

  return requestJson(`/detect-image?${params.toString()}`, {
    method: "POST",
    body: formData,
  });
}

export async function fetchDetectionHistory(limit = 20) {
  return requestJson(`/detection-history?limit=${limit}`);
}

export async function clearDetectionHistory() {
  return requestJson("/detection-history", {
    method: "DELETE",
  });
}

export async function explainUploadedImage(file, counts = {}) {
  const formData = new FormData();
  formData.append("file", file, file.name || "upload.jpg");
  formData.append("counts_json", JSON.stringify(counts));

  return requestJson("/explain-image", {
    method: "POST",
    body: formData,
  });
}
