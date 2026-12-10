import { HelpCircle, ScanSearch } from "lucide-react";
import { colorForLabel } from "../utils/colors";

export default function DetectionResultsPanel({
  detections,
  confidence,
  hasRunDetection,
}) {
  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <ScanSearch size={18} />
          <span>Detection Results</span>
        </h2>
        <span className="mono-chip">{detections.length} objects</span>
      </div>

      <div className="panel-body">
        {detections.length === 0 ? (
          hasRunDetection ? (
            <div className="detection-row unknown-row">
              <div className="detection-row-top">
                <span className="label-with-dot" style={{ color: "#fbbf24" }}>
                  <HelpCircle size={16} />
                  <span>No confident object detected</span>
                </span>
                <span className="mono-chip">
                  &ge; {Math.round(confidence * 100)}%
                </span>
              </div>
              <p className="bbox-meta" style={{ color: "#fde68a", fontFamily: "inherit" }}>
                No selected class passed the {Math.round(confidence * 100)}% confidence threshold.
                Inspect raw candidate scores below instead of showing an uncertain guess.
              </p>
            </div>
          ) : (
            <div className="empty-state">
              Start webcam detection or upload an image to inspect detected objects and confidence
              scores.
            </div>
          )
        ) : (
          <div className="scroll-list">
            {detections.map((det) => {
              const color = colorForLabel(det.label);
              return (
                <div key={`${det.id}-${det.label}`} className="detection-row">
                  <div className="detection-row-top">
                    <span className="label-with-dot">
                      <span className="color-dot" style={{ backgroundColor: color }} />
                      <span>{det.label}</span>
                      {det.source_model && (
                        <span className="mini-tag">{det.source_model}</span>
                      )}
                    </span>
                    <span className="mono-chip">{det.confidence_pct.toFixed(1)}%</span>
                  </div>

                  <div className="confidence-bar-track">
                    <div
                      className="confidence-bar-fill"
                      style={{
                        width: `${Math.min(100, det.confidence_pct)}%`,
                        backgroundColor: color,
                      }}
                    />
                  </div>

                  <div className="bbox-meta">
                    bbox: [{det.bbox.map((v) => Math.round(v)).join(", ")}]
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
