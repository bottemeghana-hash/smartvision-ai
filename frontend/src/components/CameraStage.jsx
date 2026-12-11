import { useCallback, useEffect, useRef } from "react";
import {
  AlertTriangle,
  Camera,
  Image as ImageIcon,
  Play,
  Sparkles,
  Square,
  Upload,
  Video,
} from "lucide-react";
import { colorForLabel } from "../utils/colors";

function mapCameraError(err) {
  if (!err) return "Unable to access webcam.";
  switch (err.name) {
    case "NotAllowedError":
    case "PermissionDeniedError":
      return "Camera permission was denied. Allow webcam access in your browser site settings and try again.";
    case "NotFoundError":
    case "DevicesNotFoundError":
      return "No webcam was found on this device. Connect a camera or use Upload Image to test object detection.";
    case "NotReadableError":
    case "TrackStartError":
      return "Your webcam is currently in use by another application (such as Zoom, Teams, or OBS). Close it and retry.";
    case "SecurityError":
      return "Webcam access requires localhost or HTTPS.";
    default:
      return err.message || "Unable to start webcam.";
  }
}

export default function CameraStage({
  mode,
  isDetecting,
  isUploading,
  cameraError,
  confidence,
  onConfidenceChange,
  imgsz,
  onImgszChange,
  targetFps,
  onTargetFpsChange,
  deskMode = true,
  onDeskModeChange,
  captureResolution,
  onResolutionChange,
  onStartDetection,
  onStopDetection,
  onImageSelected,
  onSwitchToCamera,
  uploadedPreviewUrl,
  uploadedFileName,
  detections,
  hasRunDetection,
  modelName,
  onFrameResult,
  onCameraError,
  detectFrameFn,
  geminiConfigured,
  isExplaining,
  explanationResult,
  explanationError,
  onExplainImage,
  onExplainSnapshot,
}) {
  const videoRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const loopActiveRef = useRef(false);
  const confidenceRef = useRef(confidence);
  const imgszRef = useRef(imgsz);
  const targetFpsRef = useRef(targetFps);
  const deskModeRef = useRef(deskMode);
  const callbacksRef = useRef({
    onFrameResult,
    onCameraError,
    onResolutionChange,
    onStopDetection,
    detectFrameFn,
  });
  const fileInputRef = useRef(null);
  const lastHistoryPushRef = useRef(0);
  const lastFrameTimeRef = useRef(0);
  const timerIdRef = useRef(null);

  useEffect(() => {
    confidenceRef.current = confidence;
  }, [confidence]);

  useEffect(() => {
    imgszRef.current = imgsz;
  }, [imgsz]);

  useEffect(() => {
    targetFpsRef.current = targetFps;
  }, [targetFps]);

  useEffect(() => {
    deskModeRef.current = deskMode;
  }, [deskMode]);

  useEffect(() => {
    callbacksRef.current = {
      onFrameResult,
      onCameraError,
      onResolutionChange,
      onStopDetection,
      detectFrameFn,
    };
  }, [onFrameResult, onCameraError, onResolutionChange, onStopDetection, detectFrameFn]);

  const clearOverlayCanvas = useCallback(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
  }, []);

  const drawBoxesOnOverlay = useCallback((items) => {
    const canvas = overlayCanvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video || !video.videoWidth || !video.videoHeight) return;

    const viewW = canvas.clientWidth;
    const viewH = canvas.clientHeight;
    if (!viewW || !viewH) return;

    if (canvas.width !== viewW || canvas.height !== viewH) {
      canvas.width = viewW;
      canvas.height = viewH;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, viewW, viewH);

    const scale = Math.min(viewW / video.videoWidth, viewH / video.videoHeight);
    const drawW = video.videoWidth * scale;
    const drawH = video.videoHeight * scale;
    const offsetX = (viewW - drawW) / 2;
    const offsetY = (viewH - drawH) / 2;

    ctx.lineWidth = 2.5;
    ctx.font = "600 13px Inter, sans-serif";

    items.forEach((det) => {
      const [nx1, ny1, nx2, ny2] = det.bbox_norm;
      const x = offsetX + nx1 * drawW;
      const y = offsetY + ny1 * drawH;
      const w = Math.max(2, (nx2 - nx1) * drawW);
      const h = Math.max(2, (ny2 - ny1) * drawH);
      const color = colorForLabel(det.label);

      ctx.strokeStyle = color;
      ctx.strokeRect(x, y, w, h);

      const labelText = `${det.label} ${det.confidence_pct.toFixed(1)}%`;
      const textWidth = ctx.measureText(labelText).width;
      const pillW = textWidth + 14;
      const pillH = 22;
      const pillX = Math.max(0, Math.min(x, viewW - pillW));
      const pillY = Math.max(0, y - pillH);

      ctx.fillStyle = color;
      ctx.fillRect(pillX, pillY, pillW, pillH);

      ctx.fillStyle = "#060913";
      ctx.fillText(labelText, pillX + 7, pillY + 15);
    });
  }, []);

  const stopStream = useCallback(() => {
    loopActiveRef.current = false;
    if (timerIdRef.current !== null) {
      clearTimeout(timerIdRef.current);
      timerIdRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
      videoRef.current.load();
    }
    if (captureCanvasRef.current) {
      captureCanvasRef.current.width = 0;
      captureCanvasRef.current.height = 0;
      captureCanvasRef.current = null;
    }
    clearOverlayCanvas();
  }, [clearOverlayCanvas]);

  const runDetectionLoop = useCallback(async () => {
    if (!loopActiveRef.current) return;

    const video = videoRef.current;
    if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
      timerIdRef.current = setTimeout(runDetectionLoop, 120);
      return;
    }

    const cycleStart = performance.now();
    try {
      if (!captureCanvasRef.current) {
        captureCanvasRef.current = document.createElement("canvas");
      }
      const captureCanvas = captureCanvasRef.current;
      // Preserve crisp edges on small handheld items (phone, glasses, comb)
      const maxCaptureWidth = Math.max(640, Math.min(800, imgszRef.current + 240));
      const ratio = Math.min(1, maxCaptureWidth / video.videoWidth);
      captureCanvas.width = Math.round(video.videoWidth * ratio);
      captureCanvas.height = Math.round(video.videoHeight * ratio);
      callbacksRef.current.onResolutionChange(`${captureCanvas.width}×${captureCanvas.height}`);

      const ctx = captureCanvas.getContext("2d");
      ctx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);

      const blob = await new Promise((resolve) =>
        captureCanvas.toBlob(resolve, "image/jpeg", 0.88)
      );

      if (blob && loopActiveRef.current) {
        const now = Date.now();
        const intervalDue = now - lastHistoryPushRef.current > 5000;
        const result = await callbacksRef.current.detectFrameFn(blob, {
          confidence: confidenceRef.current,
          imgsz: imgszRef.current,
          recordHistory: intervalDue,
          deskMode: deskModeRef.current,
        });

        if (!loopActiveRef.current) return;

        if (intervalDue) {
          lastHistoryPushRef.current = now;
        }

        const frameFinish = performance.now();
        const elapsedMs = lastFrameTimeRef.current
          ? frameFinish - lastFrameTimeRef.current
          : result.inference_time_ms;
        lastFrameTimeRef.current = frameFinish;
        const computedFps = elapsedMs > 0 ? Math.min(30, 1000 / elapsedMs) : 0;

        drawBoxesOnOverlay(result.detections);
        callbacksRef.current.onFrameResult(result, computedFps, intervalDue);
      }
    } catch (err) {
      if (loopActiveRef.current) {
        callbacksRef.current.onCameraError(
          err.message || "Error sending webcam frame to backend."
        );
      }
    }

    if (loopActiveRef.current) {
      const targetIntervalMs = Math.round(1000 / Math.max(1, targetFpsRef.current));
      const spentMs = performance.now() - cycleStart;
      const delayMs = Math.max(25, targetIntervalMs - spentMs);
      timerIdRef.current = setTimeout(runDetectionLoop, delayMs);
    }
  }, [drawBoxesOnOverlay]);

  useEffect(() => {
    let cancelled = false;

    async function startWebcam() {
      if (!isDetecting || mode !== "webcam") {
        stopStream();
        return;
      }

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        callbacksRef.current.onCameraError(
          "Your browser does not support webcam access here. Use localhost/HTTPS or Upload Image."
        );
        callbacksRef.current.onStopDetection();
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: 1280, min: 640 },
            height: { ideal: 720, min: 480 },
            facingMode: "user",
          },
          audio: false,
        });

        if (cancelled) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }

        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
          if (videoRef.current.videoWidth && videoRef.current.videoHeight) {
            callbacksRef.current.onResolutionChange(
              `${videoRef.current.videoWidth}×${videoRef.current.videoHeight}`
            );
          }
        }

        lastFrameTimeRef.current = 0;
        loopActiveRef.current = true;
        runDetectionLoop();
      } catch (err) {
        callbacksRef.current.onCameraError(mapCameraError(err));
        callbacksRef.current.onStopDetection();
      }
    }

    startWebcam();
    return () => {
      cancelled = true;
      stopStream();
    };
  }, [isDetecting, mode, runDetectionLoop, stopStream]);

  useEffect(() => {
    if (mode === "webcam" && isDetecting) {
      drawBoxesOnOverlay(detections);
    }
  }, [detections, drawBoxesOnOverlay, isDetecting, mode]);

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    if (file) {
      onImageSelected(file);
    }
    event.target.value = "";
  };

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          {mode === "webcam" ? <Video size={18} /> : <ImageIcon size={18} />}
          <span>
            {mode === "webcam"
              ? "Live Camera Preview"
              : `Image Analysis: ${uploadedFileName || "Uploaded Photo"}`}
          </span>
          {modelName && <span className="mono-chip">{modelName}</span>}
        </h2>

        <div className="confidence-control">
          {captureResolution && mode === "webcam" && isDetecting && (
            <span className="mono-chip" title="Active webcam capture resolution">
              {captureResolution}
            </span>
          )}

          <label htmlFor="imgsz-select">ImgSz</label>
          <select
            id="imgsz-select"
            className="compact-select"
            value={imgsz}
            onChange={(e) => onImgszChange(Number(e.target.value))}
          >
            <option value={320}>320 (Fastest CPU)</option>
            <option value={416}>416 (8GB Laptop CPU)</option>
            <option value={480}>480 (Balanced)</option>
            <option value={640}>640 (High Detail)</option>
          </select>

          <label htmlFor="fps-select">Target FPS</label>
          <select
            id="fps-select"
            className="compact-select"
            value={targetFps}
            onChange={(e) => onTargetFpsChange(Number(e.target.value))}
          >
            <option value={5}>5 FPS (Low CPU)</option>
            <option value={8}>8 FPS (Balanced)</option>
            <option value={10}>10 FPS (Max Cap)</option>
          </select>

          <label htmlFor="confidence-slider">Confidence</label>
          <input
            id="confidence-slider"
            type="range"
            min="0.10"
            max="0.90"
            step="0.05"
            value={confidence}
            onChange={(e) => onConfidenceChange(Number(e.target.value))}
          />
          <span className="mono-chip">{Math.round(confidence * 100)}%</span>

          {mode === "webcam" && typeof onDeskModeChange === "function" && (
            <label
              className="desk-toggle"
              title="Desk Filter hides out-of-context COCO labels like refrigerator, toothbrush, vehicles, and wildlife during live webcam use"
            >
              <input
                type="checkbox"
                checked={deskMode}
                onChange={(e) => onDeskModeChange(e.target.checked)}
              />
              <span>Desk Filter</span>
            </label>
          )}
        </div>
      </div>

      <div className="controls-toolbar">
        <div className="btn-group">
          <button
            type="button"
            className="btn btn-primary"
            onClick={onStartDetection}
            disabled={isDetecting && mode === "webcam"}
          >
            <Play size={15} />
            <span>Start Detection</span>
          </button>

          <button
            type="button"
            className="btn btn-danger"
            onClick={onStopDetection}
            disabled={!isDetecting}
          >
            <Square size={15} />
            <span>Stop Detection</span>
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            onChange={handleFileChange}
            hidden
          />
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => fileInputRef.current?.click()}
            disabled={isUploading}
          >
            <Upload size={15} />
            <span>{isUploading ? "Analyzing..." : "Upload Image"}</span>
          </button>

          {mode === "image" && (
            <button
              type="button"
              className="btn btn-secondary"
              onClick={onSwitchToCamera}
            >
              <Camera size={15} />
              <span>Back to Camera</span>
            </button>
          )}
        </div>

        {mode === "webcam" && isDetecting && typeof onExplainSnapshot === "function" && (
          <button
            type="button"
            className="btn btn-ai"
            onClick={async () => {
              const video = videoRef.current;
              if (!video || !video.videoWidth || !video.videoHeight) return;
              const snapCanvas = document.createElement("canvas");
              const ratio = Math.min(1, 960 / video.videoWidth);
              snapCanvas.width = Math.round(video.videoWidth * ratio);
              snapCanvas.height = Math.round(video.videoHeight * ratio);
              const sCtx = snapCanvas.getContext("2d");
              sCtx.drawImage(video, 0, 0, snapCanvas.width, snapCanvas.height);
              const snapBlob = await new Promise((resolve) =>
                snapCanvas.toBlob(resolve, "image/jpeg", 0.9)
              );
              if (snapBlob) {
                onExplainSnapshot(snapBlob);
              }
            }}
            disabled={isExplaining}
            title={
              geminiConfigured
                ? "Capture one crisp snapshot and ask Gemini to accurately identify pens, combs, glasses, etc."
                : "Requires GEMINI_API_KEY in backend/.env"
            }
          >
            <Sparkles size={15} />
            <span>{isExplaining ? "Identifying..." : "Identify Snapshot (Gemini)"}</span>
          </button>
        )}

        {mode === "image" && uploadedPreviewUrl && (
          <button
            type="button"
            className="btn btn-ai"
            onClick={onExplainImage}
            disabled={isExplaining}
            title={
              geminiConfigured
                ? "Generate a scene summary using Google Gemini"
                : "Requires GEMINI_API_KEY in backend/.env"
            }
          >
            <Sparkles size={15} />
            <span>{isExplaining ? "Asking Gemini..." : "AI Image Explanation"}</span>
          </button>
        )}
      </div>

      {cameraError && (
        <div className="alert-banner error" role="alert">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
          <div>{cameraError}</div>
        </div>
      )}

      <div className="viewport-wrapper">
        {hasRunDetection && detections.length === 0 && !cameraError && (
          <div className="no-detection-pill" role="status">
            No confident object detected (&ge; {Math.round(confidence * 100)}%)
          </div>
        )}

        {mode === "webcam" ? (
          <>
            <video ref={videoRef} className="viewport-video" muted playsInline />
            <canvas ref={overlayCanvasRef} className="viewport-canvas" />

            {isDetecting && (
              <div className="live-badge">
                <span className="status-dot pulse" />
                <span>LIVE {(modelName || "YOLO").toUpperCase()}</span>
              </div>
            )}

            {!isDetecting && (
              <div className="viewport-placeholder">
                <div className="placeholder-icon">
                  <Camera size={26} />
                </div>
                <div className="placeholder-title">Webcam Standby</div>
                <p className="placeholder-desc">
                  Click <strong>Start Detection</strong> to stream your laptop webcam through
                  YOLO-World in real time, or click <strong>Upload Image</strong> to test any
                  photo.
                </p>
              </div>
            )}
          </>
        ) : uploadedPreviewUrl ? (
          <img
            src={uploadedPreviewUrl}
            alt="Annotated YOLO detection output"
            className="viewport-image"
          />
        ) : (
          <div className="viewport-placeholder">
            <div className="placeholder-title">Processing Image...</div>
          </div>
        )}
      </div>

      {(explanationResult || explanationError) && (
        <div className="gemini-box">
          <div className="gemini-header">
            <span className="panel-title">
              <Sparkles size={16} color="#c084fc" />
              <span>
                {mode === "webcam"
                  ? "Live Snapshot Identification (Gemini)"
                  : "AI Image Explanation (Gemini)"}
              </span>
            </span>
            {explanationResult?.model && (
              <span className="mono-chip">{explanationResult.model}</span>
            )}
          </div>
          {explanationError ? (
            <p className="gemini-text" style={{ color: "#fecdd3" }}>
              {explanationError}
            </p>
          ) : (
            <p className="gemini-text">{explanationResult.explanation}</p>
          )}
        </div>
      )}
    </section>
  );
}
