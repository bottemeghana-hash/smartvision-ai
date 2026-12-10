import { Cpu, Eye, RefreshCw } from "lucide-react";

export default function Header({
  health,
  healthError,
  isCheckingHealth,
  isSwitchingModel,
  onRefreshHealth,
  onSwitchModel,
}) {
  const isOnline = Boolean(health?.model_loaded);
  const badgeText = health?.hybrid_enabled
    ? "Hybrid: YOLO-World + Custom"
    : health?.is_open_vocabulary
    ? "YOLO-World Open-Vocab"
    : "YOLOv8n Fast Accurate";
  const currentModel = health?.model_name || "yolov8n.pt";

  return (
    <header className="top-header">
      <div className="brand-group">
        <div className="brand-icon" aria-hidden="true">
          <Eye size={22} />
        </div>
        <div>
          <h1 className="brand-title">
            SmartVision AI
            <span className="brand-badge">{badgeText}</span>
          </h1>
          <p className="brand-subtitle">
            Real-Time Hybrid Object Detection · FastAPI, OpenCV &amp; Ultralytics
          </p>
        </div>
      </div>

      <div className="header-status-group">
        <div className="btn-group" role="group" aria-label="Model mode selector">
          <button
            type="button"
            className={`btn ${currentModel === "yolov8n.pt" ? "btn-primary" : "btn-secondary"}`}
            onClick={() => onSwitchModel("yolov8n.pt")}
            disabled={isSwitchingModel || currentModel === "yolov8n.pt"}
            title="Fast, accurate 80 COCO classes (person, phone, laptop, bottle, cup, book, chair)"
          >
            YOLOv8n (Fast &amp; Accurate)
          </button>
          <button
            type="button"
            className={`btn ${currentModel === "yolov8s-worldv2.pt" ? "btn-primary" : "btn-secondary"}`}
            onClick={() => onSwitchModel("yolov8s-worldv2.pt")}
            disabled={isSwitchingModel || currentModel === "yolov8s-worldv2.pt"}
            title="Open-vocabulary custom text prompts"
          >
            YOLO-World (Custom Prompts)
          </button>
        </div>

        <div className={`status-pill ${isOnline ? "online" : "offline"}`}>
          <span className={`status-dot ${isOnline ? "pulse" : ""}`} />
          {isSwitchingModel
            ? "Switching model..."
            : isOnline
            ? health.hybrid_enabled
              ? `Hybrid · ${health.model_name} + ${health.custom_model_name}`
              : `Online · ${health.model_name} (${health.supported_classes_count} classes)`
            : healthError || "Connecting to Backend..."}
        </div>

        <div className="status-pill" title="Inference compute device">
          <Cpu size={14} />
          <span>
            {health?.device ? health.device.toUpperCase() : "CPU"}
            {health?.memory_rss_mb ? ` · ${Math.round(health.memory_rss_mb)} MB RAM` : ""}
          </span>
        </div>

        <button
          type="button"
          className="btn btn-secondary"
          onClick={onRefreshHealth}
          disabled={isCheckingHealth}
          title="Recheck backend health"
        >
          <RefreshCw size={14} />
          <span>{isCheckingHealth ? "Checking..." : "Refresh"}</span>
        </button>
      </div>
    </header>
  );
}
