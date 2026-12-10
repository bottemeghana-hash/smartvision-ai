import { useState } from "react";
import { Check, Plus, SlidersHorizontal } from "lucide-react";

export default function ClassSelectorPanel({
  categories,
  allClasses,
  activeClasses,
  isUpdating,
  classError,
  onApplyClasses,
}) {
  const [selected, setSelected] = useState(null);
  const [customInput, setCustomInput] = useState("");
  const [customClasses, setCustomClasses] = useState([]);

  const currentSelection = selected ?? activeClasses;
  const selectedSet = new Set(currentSelection.map((c) => c.toLowerCase()));

  const toggleClass = (label) => {
    const next = new Set(currentSelection);
    if (next.has(label)) {
      if (next.size <= 1) return;
      next.delete(label);
    } else {
      next.add(label);
    }
    setSelected(Array.from(next));
  };

  const toggleCategory = (items) => {
    const allIn = items.every((item) => selectedSet.has(item.toLowerCase()));
    const next = new Set(currentSelection);
    if (allIn) {
      items.forEach((item) => {
        if (next.size > 1) next.delete(item);
      });
    } else {
      items.forEach((item) => next.add(item));
    }
    setSelected(Array.from(next));
  };

  const handleSelectAll = () => {
    setSelected([...allClasses, ...customClasses]);
  };

  const handleDeskPreset = () => {
    const desk = [
      ...(categories.People || ["person"]),
      ...(categories.Stationery || []),
      ...(categories.Electronics || []),
      "bottle",
      "cup",
      "book",
      "keys",
      "backpack",
      "toothbrush",
    ];
    const unique = Array.from(new Set(desk));
    setSelected(unique);
    onApplyClasses(unique);
  };

  const handleAddCustom = (e) => {
    e.preventDefault();
    const cleaned = customInput.trim();
    if (!cleaned) return;
    if (
      !allClasses.some((c) => c.toLowerCase() === cleaned.toLowerCase()) &&
      !customClasses.some((c) => c.toLowerCase() === cleaned.toLowerCase())
    ) {
      setCustomClasses((prev) => [...prev, cleaned]);
    }
    if (!selectedSet.has(cleaned.toLowerCase())) {
      setSelected([...currentSelection, cleaned]);
    }
    setCustomInput("");
  };

  const hasPendingChanges =
    selected !== null &&
    (selected.length !== activeClasses.length ||
      selected.some((item, idx) => item !== activeClasses[idx]));

  const categoryEntries = Object.entries(categories || {});

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <SlidersHorizontal size={18} />
          <span>Everyday Object Classes (YOLO-World Text Prompts)</span>
        </h2>

        <div className="btn-group">
          <span className="mono-chip">{currentSelection.length} selected</span>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={handleDeskPreset}
            disabled={isUpdating}
          >
            Desk &amp; Essentials Preset
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={handleSelectAll}
            disabled={isUpdating}
          >
            Select All ({allClasses.length + customClasses.length})
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => onApplyClasses(currentSelection).then(() => setSelected(null))}
            disabled={isUpdating || (!hasPendingChanges && selected === null)}
          >
            <Check size={14} />
            <span>{isUpdating ? "Updating Embeddings..." : "Apply Active Classes"}</span>
          </button>
        </div>
      </div>

      <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        {classError && (
          <div className="alert-banner error" style={{ margin: 0 }}>
            <div>{classError}</div>
          </div>
        )}

        <form className="custom-class-form" onSubmit={handleAddCustom}>
          <input
            type="text"
            className="custom-class-input"
            placeholder="Add a custom object class (e.g., id card, usb cable, coffee mug)..."
            value={customInput}
            onChange={(e) => setCustomInput(e.target.value)}
          />
          <button type="submit" className="btn btn-secondary">
            <Plus size={14} />
            <span>Add Class</span>
          </button>
        </form>

        <div className="class-categories-grid">
          {categoryEntries.map(([categoryName, items]) => {
            const activeCount = items.filter((i) => selectedSet.has(i.toLowerCase())).length;
            return (
              <div key={categoryName} className="class-category-box">
                <div className="class-category-header">
                  <strong>{categoryName}</strong>
                  <button
                    type="button"
                    className="link-btn"
                    onClick={() => toggleCategory(items)}
                  >
                    {activeCount === items.length ? "Clear" : "All"} ({activeCount}/{items.length})
                  </button>
                </div>
                <div className="class-pill-wrap">
                  {items.map((label) => {
                    const isChecked = selectedSet.has(label.toLowerCase());
                    return (
                      <button
                        key={label}
                        type="button"
                        className={`class-toggle-pill ${isChecked ? "active" : ""}`}
                        onClick={() => toggleClass(label)}
                      >
                        {label}
                      </button>
                    );
                  })}
                </div>
              </div>
            );
          })}

          {customClasses.length > 0 && (
            <div className="class-category-box">
              <div className="class-category-header">
                <strong>Custom Prompts</strong>
              </div>
              <div className="class-pill-wrap">
                {customClasses.map((label) => {
                  const isChecked = selectedSet.has(label.toLowerCase());
                  return (
                    <button
                      key={label}
                      type="button"
                      className={`class-toggle-pill ${isChecked ? "active" : ""}`}
                      onClick={() => toggleClass(label)}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
