import { Tags } from "lucide-react";
import { colorForLabel } from "../utils/colors";

export default function CategoriesPanel({ counts, detections }) {
  const entries = Object.entries(counts || {});

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <Tags size={18} />
          <span>Object Categories</span>
        </h2>
        <span className="mono-chip">{entries.length} classes</span>
      </div>

      <div className="panel-body">
        {entries.length === 0 ? (
          <div className="empty-state">
            Individual object counters (person, phone, laptop, bottle, chair, car, etc.) will
            appear here.
          </div>
        ) : (
          <div className="category-grid">
            {entries.map(([label, count]) => (
              <div key={label} className="category-item">
                <span className="label-with-dot">
                  <span
                    className="color-dot"
                    style={{ backgroundColor: colorForLabel(label, detections) }}
                  />
                  <span>{label}</span>
                </span>
                <span className="category-count-pill">{count}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
