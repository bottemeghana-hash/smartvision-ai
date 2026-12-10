import { Activity, Box, Gauge, Layers } from "lucide-react";

export default function StatsCards({
  totalObjects,
  uniqueCategories,
  inferenceTimeMs,
  fps,
  mode,
  isDetecting,
}) {
  return (
    <section className="stats-grid" aria-label="Detection summary metrics">
      <article className="stat-card highlight">
        <div>
          <div className="stat-label">Total Objects Detected</div>
          <div className="stat-value" data-testid="total-objects-value">
            {totalObjects}
          </div>
          <div className="stat-sub">
            {mode === "webcam"
              ? isDetecting
                ? "Live webcam frame"
                : "Camera idle"
              : "Uploaded image result"}
          </div>
        </div>
        <div className="stat-icon" aria-hidden="true">
          <Box size={20} />
        </div>
      </article>

      <article className="stat-card">
        <div>
          <div className="stat-label">Object Categories</div>
          <div className="stat-value">{uniqueCategories}</div>
          <div className="stat-sub">Distinct classes in frame</div>
        </div>
        <div className="stat-icon" aria-hidden="true">
          <Layers size={20} />
        </div>
      </article>

      <article className="stat-card">
        <div>
          <div className="stat-label">YOLO Inference Time</div>
          <div className="stat-value">
            {inferenceTimeMs !== null ? `${Math.round(inferenceTimeMs)} ms` : "—"}
          </div>
          <div className="stat-sub">Per-frame CPU latency</div>
        </div>
        <div className="stat-icon" aria-hidden="true">
          <Gauge size={20} />
        </div>
      </article>

      <article className="stat-card">
        <div>
          <div className="stat-label">Stream Throughput</div>
          <div className="stat-value">
            {isDetecting && fps > 0 ? `${fps.toFixed(1)} FPS` : mode === "image" ? "Static" : "0.0 FPS"}
          </div>
          <div className="stat-sub">
            {isDetecting ? "Sequential frame sync" : "Start webcam to stream"}
          </div>
        </div>
        <div className="stat-icon" aria-hidden="true">
          <Activity size={20} />
        </div>
      </article>
    </section>
  );
}
