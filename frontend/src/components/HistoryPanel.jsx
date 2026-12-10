import { History, Trash2 } from "lucide-react";

function formatTimestamp(isoString) {
  try {
    return new Date(isoString).toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return isoString;
  }
}

export default function HistoryPanel({ history, onClearHistory, isClearing }) {
  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <History size={18} />
          <span>Detection History</span>
        </h2>

        <div className="btn-group">
          <span className="mono-chip">{history.length} recent</span>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={onClearHistory}
            disabled={history.length === 0 || isClearing}
          >
            <Trash2 size={14} />
            <span>{isClearing ? "Clearing..." : "Clear"}</span>
          </button>
        </div>
      </div>

      <div className="panel-body">
        {history.length === 0 ? (
          <div className="empty-state">
            No detection history recorded yet. Upload an image or run live detection to record
            snapshots.
          </div>
        ) : (
          <div className="history-list">
            {history.map((entry) => (
              <article key={entry.id} className="history-card">
                <div className="history-card-top">
                  <span className={`source-tag ${entry.source}`}>
                    {entry.source === "webcam" ? "Live Camera" : "Image Upload"}
                  </span>
                  <span className="bbox-meta">{formatTimestamp(entry.timestamp)}</span>
                </div>

                <div className="detection-row-top">
                  <strong>{entry.total_objects} object(s)</strong>
                  <span className="bbox-meta">{Math.round(entry.inference_time_ms)} ms</span>
                </div>

                {entry.filename && (
                  <div className="bbox-meta" title={entry.filename}>
                    File: {entry.filename}
                  </div>
                )}

                <div className="history-tags">
                  {Object.entries(entry.counts || {}).map(([label, count]) => (
                    <span key={label} className="mini-tag">
                      {label}: {count}
                    </span>
                  ))}
                  {entry.total_objects === 0 && (
                    <span className="mini-tag">No objects detected</span>
                  )}
                </div>
              </article>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
