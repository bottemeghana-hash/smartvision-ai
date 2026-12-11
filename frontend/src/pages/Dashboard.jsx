import { useCallback, useEffect, useState } from "react";
import CameraStage from "../components/CameraStage";
import CategoriesPanel from "../components/CategoriesPanel";
import ClassSelectorPanel from "../components/ClassSelectorPanel";
import DebugPanel from "../components/DebugPanel";
import DetectionResultsPanel from "../components/DetectionResultsPanel";
import Header from "../components/Header";
import HistoryPanel from "../components/HistoryPanel";
import StatsCards from "../components/StatsCards";
import {
  checkHealth,
  clearDetectionHistory,
  detectUploadedImage,
  detectWebcamFrame,
  explainUploadedImage,
  fetchClassesConfig,
  fetchDetectionHistory,
  switchModel,
  updateActiveClasses,
} from "../services/api";

export default function Dashboard() {
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");
  const [isCheckingHealth, setIsCheckingHealth] = useState(false);
  const [isSwitchingModel, setIsSwitchingModel] = useState(false);

  const [categories, setCategories] = useState({});
  const [allClasses, setAllClasses] = useState([]);
  const [activeClasses, setActiveClasses] = useState([]);
  const [isUpdatingClasses, setIsUpdatingClasses] = useState(false);
  const [classError, setClassError] = useState("");

  const [mode, setMode] = useState("webcam");
  const [isDetecting, setIsDetecting] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [confidence, setConfidence] = useState(0.4);
  const [imgsz, setImgsz] = useState(416);
  const [targetFps, setTargetFps] = useState(8);
  const [deskMode, setDeskMode] = useState(true);
  const [captureResolution, setCaptureResolution] = useState("");

  const [detections, setDetections] = useState([]);
  const [debugPredictions, setDebugPredictions] = useState([]);
  const [hasRunDetection, setHasRunDetection] = useState(false);
  const [counts, setCounts] = useState({});
  const [totalObjects, setTotalObjects] = useState(0);
  const [inferenceTimeMs, setInferenceTimeMs] = useState(null);
  const [fps, setFps] = useState(0);

  const [uploadedFile, setUploadedFile] = useState(null);
  const [uploadedPreviewUrl, setUploadedPreviewUrl] = useState("");
  const [uploadedFileName, setUploadedFileName] = useState("");

  const [history, setHistory] = useState([]);
  const [isClearingHistory, setIsClearingHistory] = useState(false);

  const [isExplaining, setIsExplaining] = useState(false);
  const [explanationResult, setExplanationResult] = useState(null);
  const [explanationError, setExplanationError] = useState("");

  const loadHealth = useCallback(async () => {
    setIsCheckingHealth(true);
    try {
      const data = await checkHealth();
      setHealth(data);
      setHealthError("");
    } catch (err) {
      setHealth(null);
      setHealthError(err.message || "Backend unreachable (port 8000)");
    } finally {
      setIsCheckingHealth(false);
    }
  }, []);

  const loadClasses = useCallback(async () => {
    try {
      const data = await fetchClassesConfig();
      setCategories(data.categories || {});
      setAllClasses(data.all_classes || []);
      setActiveClasses(data.active_classes || []);
      setClassError("");
    } catch {
      // Keep UI resilient if backend is still initializing
    }
  }, []);

  const loadHistory = useCallback(async () => {
    try {
      const data = await fetchDetectionHistory(20);
      setHistory(data.items || []);
    } catch {
      // Keep UI resilient
    }
  }, []);

  useEffect(() => {
    loadHealth();
    loadClasses();
    loadHistory();
  }, [loadClasses, loadHealth, loadHistory]);

  const handleSwitchModel = useCallback(
    async (modelName) => {
      setIsSwitchingModel(true);
      setCameraError("");
      try {
        const nextHealth = await switchModel(modelName);
        setHealth(nextHealth);
        if (modelName === "yolov8s-worldv2.pt") {
          setConfidence(0.25);
          const focused = await updateActiveClasses([
            "person",
            "bottle",
            "cup",
            "glasses",
            "phone",
            "laptop",
            "book",
            "comb",
            "pen",
            "keys",
          ]);
          setActiveClasses(focused.active_classes || []);
        } else {
          setConfidence(0.4);
          await loadClasses();
        }
      } catch (err) {
        setCameraError(err.message || "Failed to switch model.");
      } finally {
        setIsSwitchingModel(false);
      }
    },
    [loadClasses]
  );

  const handleApplyClasses = useCallback(
    async (selectedClasses) => {
      setIsUpdatingClasses(true);
      setClassError("");
      try {
        const res = await updateActiveClasses(selectedClasses);
        setActiveClasses(res.active_classes || selectedClasses);
        await loadHealth();
      } catch (err) {
        setClassError(err.message || "Failed to update active classes.");
      } finally {
        setIsUpdatingClasses(false);
      }
    },
    [loadHealth]
  );

  const handleStartDetection = useCallback(() => {
    setCameraError("");
    setExplanationResult(null);
    setExplanationError("");
    setMode("webcam");
    setIsDetecting(true);
  }, []);

  const handleStopDetection = useCallback(() => {
    setIsDetecting(false);
    setFps(0);
    setCaptureResolution("");
  }, []);

  const handleSwitchToCamera = useCallback(() => {
    setCameraError("");
    setMode("webcam");
    setDetections([]);
    setDebugPredictions([]);
    setHasRunDetection(false);
    setCounts({});
    setTotalObjects(0);
    setInferenceTimeMs(null);
    setExplanationResult(null);
    setExplanationError("");
  }, []);

  const handleResolutionChange = useCallback((res) => {
    setCaptureResolution((prev) => (prev === res ? prev : res));
  }, []);

  const handleFrameResult = useCallback(
    (result, computedFps, recordedToHistory) => {
      setHasRunDetection(true);
      setDetections(result.detections || []);
      setDebugPredictions(result.debug_predictions || []);
      setCounts(result.counts || {});
      setTotalObjects(result.total_objects || 0);
      setInferenceTimeMs(result.inference_time_ms ?? null);
      setFps(computedFps);
      setCameraError("");
      if (recordedToHistory) {
        loadHistory();
      }
    },
    [loadHistory]
  );

  const handleImageSelected = useCallback(
    async (file) => {
      setIsDetecting(false);
      setFps(0);
      setCaptureResolution("");
      setMode("image");
      setIsUploading(true);
      setCameraError("");
      setExplanationResult(null);
      setExplanationError("");
      setUploadedFile(file);
      setUploadedFileName(file.name);

      try {
        const result = await detectUploadedImage(file, {
          confidence,
          imgsz: Math.max(imgsz, 640),
        });
        setHasRunDetection(true);
        setDetections(result.detections || []);
        setDebugPredictions(result.debug_predictions || []);
        setCounts(result.counts || {});
        setTotalObjects(result.total_objects || 0);
        setInferenceTimeMs(result.inference_time_ms ?? null);
        setUploadedPreviewUrl(result.annotated_image || "");
        await loadHistory();
      } catch (err) {
        setCameraError(err.message || "Failed to analyze uploaded image.");
      } finally {
        setIsUploading(false);
      }
    },
    [confidence, imgsz, loadHistory]
  );

  const handleExplainImage = useCallback(async () => {
    if (!uploadedFile) return;
    setIsExplaining(true);
    setExplanationError("");
    try {
      const data = await explainUploadedImage(uploadedFile, counts);
      setExplanationResult(data);
    } catch (err) {
      setExplanationResult(null);
      setExplanationError(err.message || "Unable to generate Gemini explanation.");
    } finally {
      setIsExplaining(false);
    }
  }, [counts, uploadedFile]);

  const handleExplainSnapshot = useCallback(
    async (snapshotBlob) => {
      if (!snapshotBlob) return;
      setIsExplaining(true);
      setExplanationError("");
      try {
        const snapshotFile = new File([snapshotBlob], "webcam-snapshot.jpg", {
          type: "image/jpeg",
        });
        const data = await explainUploadedImage(snapshotFile, counts);
        setExplanationResult(data);
      } catch (err) {
        setExplanationResult(null);
        setExplanationError(
          err.message || "Unable to identify webcam snapshot with Gemini."
        );
      } finally {
        setIsExplaining(false);
      }
    },
    [counts]
  );

  const handleClearHistory = useCallback(async () => {
    setIsClearingHistory(true);
    try {
      await clearDetectionHistory();
      setHistory([]);
    } catch (err) {
      setCameraError(err.message || "Failed to clear detection history.");
    } finally {
      setIsClearingHistory(false);
    }
  }, []);

  return (
    <main className="app-shell">
      <Header
        health={health}
        healthError={healthError}
        isCheckingHealth={isCheckingHealth}
        isSwitchingModel={isSwitchingModel}
        onRefreshHealth={loadHealth}
        onSwitchModel={handleSwitchModel}
      />

      <StatsCards
        totalObjects={totalObjects}
        uniqueCategories={Object.keys(counts).length}
        inferenceTimeMs={inferenceTimeMs}
        fps={fps}
        mode={mode}
        isDetecting={isDetecting}
      />

      <div className="dashboard-grid">
        <CameraStage
          mode={mode}
          isDetecting={isDetecting}
          isUploading={isUploading}
          cameraError={cameraError}
          confidence={confidence}
          onConfidenceChange={setConfidence}
          imgsz={imgsz}
          onImgszChange={setImgsz}
          targetFps={targetFps}
          onTargetFpsChange={setTargetFps}
          deskMode={deskMode}
          onDeskModeChange={setDeskMode}
          captureResolution={captureResolution}
          onResolutionChange={handleResolutionChange}
          onStartDetection={handleStartDetection}
          onStopDetection={handleStopDetection}
          onImageSelected={handleImageSelected}
          onSwitchToCamera={handleSwitchToCamera}
          uploadedPreviewUrl={uploadedPreviewUrl}
          uploadedFileName={uploadedFileName}
          detections={detections}
          hasRunDetection={hasRunDetection}
          modelName={health?.model_name}
          onFrameResult={handleFrameResult}
          onCameraError={setCameraError}
          detectFrameFn={detectWebcamFrame}
          geminiConfigured={Boolean(health?.gemini_configured)}
          isExplaining={isExplaining}
          explanationResult={explanationResult}
          explanationError={explanationError}
          onExplainImage={handleExplainImage}
          onExplainSnapshot={handleExplainSnapshot}
        />

        <div className="side-stack">
          <CategoriesPanel counts={counts} detections={detections} />
          <DetectionResultsPanel
            detections={detections}
            confidence={confidence}
            hasRunDetection={hasRunDetection}
          />
          <DebugPanel
            debugPredictions={debugPredictions}
            confidence={confidence}
            modelName={health?.model_name}
            activeClassesCount={activeClasses.length || health?.supported_classes_count || 0}
          />
        </div>
      </div>

      {health?.is_open_vocabulary !== false && (
        <ClassSelectorPanel
          categories={categories}
          allClasses={allClasses}
          activeClasses={activeClasses}
          isUpdating={isUpdatingClasses}
          classError={classError}
          onApplyClasses={handleApplyClasses}
        />
      )}

      <HistoryPanel
        history={history}
        onClearHistory={handleClearHistory}
        isClearing={isClearingHistory}
      />
    </main>
  );
}
