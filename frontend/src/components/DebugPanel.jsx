import { Bug } from "lucide-react";

export default function DebugPanel({
  debugPredictions,
  confidence,
  modelName,
  activeClassesCount,
}) {
  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <Bug size={18} />
          <span>Debug: Top Raw Predictions</span>
        </h2>
        <span className="mono-chip">
          {modelName || "YOLO-World"} · {activeClassesCount} classes
        </span>
      </div>

      <div className="panel-body">
        {debugPredictions.length === 0 ? (
          <div className="empty-state">
            No raw candidate predictions above 10% yet. Start detection or upload an image to
            inspect raw model scores.
          </div>
        ) : (
          <div className="debug-list">
            {debugPredictions.map((item) => (
              <div key={`dbg-${item.id}-${item.label}`} className="debug-row">
                <div className="label-with-dot">
                  <span style={{ textTransform: "capitalize", fontWeight: 600 }}>
                    {item.label}
                  </span>
                  <span
                    className={`debug-status-pill ${item.accepted ? "accepted" : "filtered"}`}
                  >
                    {item.accepted
                      ? "Accepted"
                      : `Filtered (< ${Math.round(confidence * 100)}%)`}
                  </span>
                </div>
                <span className="mono-chip">{item.confidence_pct.toFixed(1)}%</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
