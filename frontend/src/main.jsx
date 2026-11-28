import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Flame,
  Image as ImageIcon,
  Film,
  Camera,
  Upload,
  ScanLine,
  X,
  Maximize,
  Square,
  LoaderCircle,
  CircleCheck,
  AlertCircle,
  Radio,
  Cctv,
} from "lucide-react";
import { readVideoStream } from "./video-stream";
import "./style.css";

const API_BASE = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");

function apiUrl(path) {
  return API_BASE ? `${API_BASE}${path}` : path;
}

function wsUrl(path) {
  const base = API_BASE || location.origin;
  return base.replace(/^http/, "ws") + path;
}

function Brand() {
  return (
    <a className="brand" href="/">
      <span className="brand-mark">
        <Flame size={24} strokeWidth={2.2} />
      </span>
      <span>
        FireGuard<span className="brand-small">FIRE & SMOKE DETECTION</span>
      </span>
    </a>
  );
}

function Ember({ small = false }) {
  return (
    <div className={"ember-scene " + (small ? "small" : "")} aria-hidden="true">
      <div className="ember-glow" />
      <div className="orbit orbit-a" />
      <div className="orbit orbit-b" />
      <div className="ember-core">
        <Flame size={small ? 38 : 60} strokeWidth={1.3} />
      </div>
      <span className="spark s1" />
      <span className="spark s2" />
      <span className="spark s3" />
    </div>
  );
}

async function errorMessage(response) {
  try {
    const payload = await response.json();
    if (typeof payload.detail === "string") return payload.detail;
  } catch {
    /* Some proxy errors contain plain text. */
  }
  return "The request could not be completed. Check that the backend is running.";
}

const priorityLabels = {
  none: "No detection",
  low: "Low",
  medium: "Medium",
  high: "High",
};

const videoModes = {
  fast: { label: "Fast · 2×", help: "Plays the annotated video at double speed when analysis finishes." },
  normal: { label: "Normal · 1×", help: "Plays the annotated video at its original speed when analysis finishes." },
  live: { label: "Live preview", help: "Shows annotated frames as they’re processed, then shows the finished video." },
};

function ReviewPriority({ priority, peak = false }) {
  if (!priority || !Object.hasOwn(priorityLabels, priority.level)) return null;

  return (
    <div className="review-priority" role="status">
      <div className="review-priority-heading">
        <span>{peak ? "Peak review priority" : "Review priority"}</span>
        <strong className={`priority-badge priority-${priority.level}`}>
          {priorityLabels[priority.level]}
        </strong>
      </div>
      <span className="review-priority-reason">{priority.reason}</span>
    </div>
  );
}

function UploadPanel({ kind }) {
  const video = kind === "video";
  const Icon = video ? Film : ImageIcon;
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [videoMode, setVideoMode] = useState("live");
  const [videoProgress, setVideoProgress] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const input = useRef();
  const videoPlayer = useRef(null);
  const request = useRef(null);
  const resultUrl = useRef("");
  const playbackRate = videoMode === "fast" ? 2 : 1;
  useEffect(() => {
    if (!video || !result || !videoPlayer.current) return;
    videoPlayer.current.defaultPlaybackRate = playbackRate;
    videoPlayer.current.playbackRate = playbackRate;
  }, [video, result, playbackRate]);
  useEffect(
    () => () => {
      request.current?.abort();
      URL.revokeObjectURL(resultUrl.current);
    },
    [],
  );
  useEffect(() => {
    if (!file) {
      setPreview("");
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  function select(next) {
    stopAnalysis();
    if (!next) return;
    const extension = next.name.split(".").pop().toLowerCase();
    const formats = video
      ? ["mp4", "mov", "avi", "webm"]
      : ["jpg", "jpeg", "png", "webp"];
    if (
      !formats.includes(extension) ||
      next.size > (video ? 50 : 10) * 1024 * 1024
    ) {
      setError(
        video
          ? "Choose an MP4, MOV, AVI or WebM file under 50 MiB."
          : "Choose a JPG, PNG or WebP file under 10 MiB.",
      );
      return;
    }
    URL.revokeObjectURL(resultUrl.current);
    resultUrl.current = "";
    setFile(next);
    setResult(null);
    setError("");
  }
  function clear() {
    stopAnalysis();
    setFile(null);
    setResult(null);
    setError("");
    URL.revokeObjectURL(resultUrl.current);
    resultUrl.current = "";
  }
  function stopAnalysis() {
    request.current?.abort();
    request.current = null;
    setBusy(false);
    setVideoProgress(null);
  }
  async function detect(detailed) {
    const controller = new AbortController();
    request.current = controller;
    if (video) videoPlayer.current?.pause();
    setBusy(true);
    setError("");
    const body = new FormData();
    body.append("file", file);
    try {
      const options = video
        ? "?stream=true&preview_frames=" + (videoMode === "live")
        : detailed ? "?detailed=true" : "";
      const endpoint = apiUrl("/api/detect/" + kind + options);
      const response = await fetch(endpoint, {
        method: "POST",
        body,
        signal: controller.signal,
      });
      if (!response.ok) throw new Error(await errorMessage(response));
      if (video) {
        const { blob, ...summary } = await readVideoStream(response, (event) => {
          if (request.current !== controller) return;
          setVideoProgress((current) => ({ ...current, ...event }));
        });
        if (request.current !== controller) return;
        URL.revokeObjectURL(resultUrl.current);
        resultUrl.current = URL.createObjectURL(blob);
        setResult({ url: resultUrl.current, ...summary });
      } else {
        const data = await response.json();
        if (request.current === controller) setResult({ ...data, detailed });
      }
    } catch (err) {
      if (err.name !== "AbortError" && request.current === controller)
        setError(err.message);
    } finally {
      if (request.current === controller) {
        setBusy(false);
        setVideoProgress(null);
        request.current = null;
      }
    }
  }
  const offerDetailedScan = !video && result && !result.detailed && result.detections.length === 0;
  const livePreview = video && busy && videoMode === "live" ? videoProgress?.image : null;
  const source = result
    ? video
      ? result.url
      : result.annotated_image
    : preview;
  return (
    <section className="upload-panel">
      <div className="panel-head">
        <div className={"mode-icon " + (video ? "video-icon" : "")}>
          <Icon size={23} />
        </div>
        <div>
          <h2>{video ? "Video detection" : "Image detection"}</h2>
          <p>
            {video
              ? "Analyze fire and smoke across every frame."
              : "Find fire and smoke in a single image."}
          </p>
        </div>
      </div>
      <input
        ref={input}
        type="file"
        accept={video ? ".mp4,.mov,.avi,.webm" : ".jpg,.jpeg,.png,.webp"}
        hidden
        onChange={(e) => {
          select(e.target.files[0]);
          e.target.value = "";
        }}
      />
      <div
        className={"media-area " + (dragging ? "dragging" : "")}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          select(e.dataTransfer.files[0]);
        }}
      >
        {source ? (
          <div className="preview-wrap">
            {livePreview ? (
              <img src={livePreview} alt="Live preview of annotated video frames" />
            ) : video ? (
              <video
                key={source}
                ref={videoPlayer}
                src={source}
                aria-label={result ? "Annotated video" : "Uploaded video preview"}
                controls={!busy}
                playsInline
                muted={Boolean(result)}
                autoPlay={Boolean(result && !busy && videoMode !== "live")}
                onLoadedMetadata={(event) => {
                  if (result) {
                    event.currentTarget.defaultPlaybackRate = playbackRate;
                    event.currentTarget.playbackRate = playbackRate;
                  }
                }}
                onError={() =>
                  setError(
                    result
                      ? "The processed video could not be played. Try processing again or using another browser."
                      : "This video cannot be previewed by your browser. You can still submit the file for processing.",
                  )
                }
              />
            ) : (
              <img
                src={source}
                alt={
                  result
                    ? "Image with detected fire and smoke marked"
                    : "Selected image"
                }
              />
            )}
            <button
              className="clear-button"
              aria-label={"Remove " + kind}
              onClick={clear}
            >
              <X size={17} />
            </button>
          </div>
        ) : (
          <button
            className="drop-content"
            onClick={() => input.current.click()}
          >
            <span className="upload-art">
              <Icon size={35} strokeWidth={1.3} />
              <span className="upload-bubble">
                <Upload size={14} />
              </span>
            </span>
            <strong>Drop your {kind} here</strong>
            <span>
              or <em>browse files</em>
            </span>
            <small>
              {video
                ? "MP4, MOV, AVI, WebM · up to 50 MiB"
                : "JPG, PNG, WebP · up to 10 MiB"}
            </small>
          </button>
        )}
        {busy && !video && (
          <div className="processing">
            <LoaderCircle className="spin" size={30} />
            <strong>Analyzing {kind}…</strong>
            <span>Looking for fire and smoke.</span>
          </div>
        )}
      </div>
      {video && busy && (
        <div className="video-stream-status">
          <span role="status">
            {videoProgress?.type === "encoding"
              ? "Preparing the finished video…"
              : livePreview
                ? "Live analysis"
                : videoProgress?.type === "progress"
                  ? "Analyzing video…"
                  : "Uploading and starting analysis…"}
          </span>
          {videoProgress?.frames && videoProgress.type !== "encoding" && (
            <span>Frame {videoProgress.frames}{videoProgress.total ? " / " + videoProgress.total : ""}</span>
          )}
          <button type="button" onClick={stopAnalysis}>Cancel analysis</button>
        </div>
      )}
      <div className="file-line">
        <span title={file?.name}>
          {file
            ? file.name
            : video
              ? "Clips up to 60 seconds"
              : "Images up to 12 megapixels"}
        </span>
        {result && !busy && (
          <span className="result-tag">
            <CircleCheck size={13} aria-hidden="true" /> Analyzed
          </span>
        )}
        {file && (
          <button onClick={() => input.current.click()}>Change file</button>
        )}
      </div>
      {video && (
        <fieldset className="video-modes" disabled={busy}>
          <legend>Detection mode</legend>
          <div className="video-mode-buttons">
            {Object.entries(videoModes).map(([mode, { label }]) => (
              <button
                key={mode}
                type="button"
                aria-pressed={videoMode === mode}
                onClick={() => setVideoMode(mode)}
              >
                {label}
              </button>
            ))}
          </div>
          <p>{videoModes[videoMode].help}</p>
        </fieldset>
      )}
      {error && (
        <p className="error" role="alert">
          <AlertCircle size={16} />
          {error}
        </p>
      )}
      {result && (video || result.detections.length > 0 || !result.review_priority) && (
        <div className="detection-summary" role="status">
          {video ? (
            <>
              <span>{result.frames} frames processed</span>
              <span>
                {result.fire} with fire · {result.smoke} with smoke
              </span>
            </>
          ) : result.detections.length ? (
            result.detections.map((item, i) => (
              <span className={"detection-chip " + item.label} key={i}>
                {item.label} <b>{Math.round(item.confidence * 100)}%</b>
              </span>
            ))
          ) : (
            <span>No fire or smoke detected in this image.</span>
          )}
        </div>
      )}
      {!busy && <ReviewPriority priority={result?.review_priority} peak={video} />}
      <button
        className={"detect-button " + (video ? "dark-button" : "")}
        disabled={!file || busy}
        onClick={() => detect(Boolean(offerDetailedScan))}
      >
        {busy ? (
          <LoaderCircle className="spin" size={18} />
        ) : (
          <ScanLine size={18} />
        )}{" "}
        {busy ? "Processing…" : offerDetailedScan ? "Try detailed scan" : "Detect in " + kind}
      </button>
    </section>
  );
}

function Workspace() {
  const [status, setStatus] = useState("Connecting to backend");
  useEffect(() => {
    const controller = new AbortController();
    fetch(apiUrl("/api/status"), { signal: controller.signal })
      .then((r) => {
        if (!r.ok) throw Error();
        return r.json();
      })
      .then((data) =>
        setStatus(
          data.weights_available
            ? "Model available"
            : "Waiting for model weights",
        ),
      )
      .catch((error) => {
        if (error.name !== "AbortError") setStatus("Backend offline");
      });
    return () => controller.abort();
  }, []);
  return (
    <>
      <header className="topbar">
        <Brand />
        <span className="system-status">
          <span
            className={
              status === "Model available" ? "status-dot ready" : "status-dot"
            }
          />
          {status}
        </span>
      </header>
      <main className="workspace">
        <div className="workspace-title">
          <div>
            <div className="eyebrow">DETECTION WORKSPACE</div>
            <h1>
              A clearer view of <span>every threat.</span>
            </h1>
            <p>
              Analyze an image, inspect a video, or connect your live camera.
            </p>
          </div>
          <div className="title-mark">
            <ScanLine size={32} strokeWidth={1} />
          </div>
        </div>
        <div className="panels">
          <UploadPanel kind="image" />
          <UploadPanel kind="video" />
        </div>
        <section className="live-banner">
          <div className="live-art">
            <Ember />
          </div>
          <div className="live-copy">
            <span className="eyebrow">
              <Radio size={13} /> LIVE DETECTION
            </span>
            <h2>See it as it happens.</h2>
            <p>
              Open your camera in a dedicated, full-window view
              <br className="desktop-break" /> with live fire and smoke
              detection.
            </p>
          </div>
          <a
            className="live-link"
            href="/live"
            target="_blank"
            rel="noopener noreferrer"
          >
            <Camera size={18} /> Open live detection
          </a>
        </section>
        <section className="cctv-banner">
          <div className="cctv-banner-icon"><Cctv size={24} /></div>
          <div>
            <h2>CCTV detection</h2>
            <p>Monitor an RTSP camera or demo the view with your laptop camera.</p>
          </div>
          <a className="live-link" href="/cctv" target="_blank" rel="noopener noreferrer">
            <Cctv size={18} /> Open CCTV monitor
          </a>
        </section>
        <footer>
          <span>FireGuard · Fire & smoke detection</span>
          <span>Research prototype · Always verify detections</span>
        </footer>
      </main>
    </>
  );
}

const monitorClock = new Intl.DateTimeFormat(undefined, {
  year: "numeric", month: "short", day: "2-digit", hour: "2-digit",
  minute: "2-digit", second: "2-digit", hourCycle: "h23", timeZoneName: "short",
});

function CctvOverlay({ rtsp, startedAt }) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  const elapsed = startedAt ? Math.max(0, Math.floor((now - startedAt) / 1000)) : 0;
  const duration = [Math.floor(elapsed / 3600), Math.floor(elapsed / 60) % 60, elapsed % 60]
    .map(value => String(value).padStart(2, "0")).join(":");
  return (
    <div className="cctv-hud">
      <div>
        <span className={"cctv-signal" + (startedAt ? " active" : "")}>
          <i /> {startedAt ? "LIVE" : "STANDBY"}
        </span>
        <span>CAM 01 · {rtsp ? "RTSP CAMERA" : "LAPTOP DEMO"}</span>
      </div>
      <div>
        <time dateTime={new Date(now).toISOString()}>{monitorClock.format(now)}</time>
        <span>SESSION {duration}</span>
      </div>
    </div>
  );
}

function Live({ cctv = false }) {
  const video = useRef(null);
  const stream = useRef(null);
  const socket = useRef(null);
  const timer = useRef(null);
  const watchdog = useRef(null);
  const generation = useRef(0);
  const [phase, setPhase] = useState("idle");
  const [image, setImage] = useState("");
  const [detections, setDetections] = useState([]);
  const [priority, setPriority] = useState(null);
  const [error, setError] = useState("");
  const [source, setSource] = useState("demo");
  const [rtspStatus, setRtspStatus] = useState("checking");
  const [startedAt, setStartedAt] = useState(0);
  const rtsp = cctv && source === "rtsp";
  function stop() {
    generation.current++;
    clearTimeout(timer.current);
    clearTimeout(watchdog.current);
    const ws = socket.current;
    socket.current = null;
    if (ws) {
      ws.onclose = null;
      ws.onopen = null;
      ws.onerror = null;
      ws.onmessage = null;
      ws.close();
    }
    stream.current?.getTracks().forEach((track) => track.stop());
    stream.current = null;
    if (video.current) video.current.srcObject = null;
    setPhase("idle");
    setImage("");
    setDetections([]);
    setPriority(null);
    setStartedAt(0);
  }
  useEffect(() => {
    document.title = cctv ? "FireGuard · CCTV Monitor" : "FireGuard · Live Detection";
    window.addEventListener("pagehide", stop);
    return () => {
      window.removeEventListener("pagehide", stop);
      stop();
    };
  }, [cctv]);
  useEffect(() => {
    if (!rtsp) return;
    const controller = new AbortController();
    setRtspStatus("checking");
    fetch(apiUrl("/api/cctv/status"), { signal: controller.signal })
      .then(response => {
        if (!response.ok) throw Error();
        return response.json();
      })
      .then(({ configured }) => setRtspStatus(configured ? "configured" : "missing"))
      .catch(error => {
        if (error.name !== "AbortError") setRtspStatus("offline");
      });
    return () => controller.abort();
  }, [rtsp]);

  function changeSource(next) {
    if (source === next) return;
    stop();
    setError("");
    setSource(next);
  }

  async function start() {
    stop();
    setError("");
    setPhase("connecting");
    const current = generation.current;
    const fail = (message) => {
      if (current === generation.current) {
        stop();
        setError(message);
      }
    };
    try {
      if (!rtsp) {
        if (!navigator.mediaDevices?.getUserMedia)
          throw Error("Camera access requires localhost or HTTPS.");
        const camera = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 960 }, height: { ideal: 540 } },
          audio: false,
        });
        if (current !== generation.current) {
          camera.getTracks().forEach((track) => track.stop());
          return;
        }
        stream.current = camera;
        camera.getVideoTracks()[0].onended = () =>
          fail("The camera disconnected. Reconnect it and try again.");
        video.current.srcObject = camera;
        await video.current.play();
        if (current !== generation.current) return;
      }
      const ws = new WebSocket(
        wsUrl(rtsp ? "/api/detect/cctv" : "/api/detect/live"),
      );
      socket.current = ws;
      const canvas = rtsp ? null : document.createElement("canvas");
      function sendPayload(payload) {
        ws.send(payload);
        watchdog.current = setTimeout(
          () => fail("Detection timed out. Check the video source and try again."),
          30000,
        );
      }
      let frameRetries = 0;
      function send() {
        if (current !== generation.current || ws.readyState !== WebSocket.OPEN)
          return;
        if (rtsp) {
          sendPayload("next");
          return;
        }
        const { videoWidth, videoHeight } = video.current;
        if (!videoWidth || !videoHeight) {
          if (frameRetries < 20) {
            frameRetries++;
            timer.current = setTimeout(send, 150);
          } else {
            fail("The camera hasn’t provided a video frame. Start it again to retry.");
          }
          return;
        }
        frameRetries = 0;
        const scale = Math.min(1, 960 / videoWidth);
        canvas.width = Math.round(videoWidth * scale);
        canvas.height = Math.round(videoHeight * scale);
        canvas
          .getContext("2d")
          .drawImage(video.current, 0, 0, canvas.width, canvas.height);
        canvas.toBlob(
          (blob) => {
            if (
              current !== generation.current ||
              ws.readyState !== WebSocket.OPEN
            )
              return;
            if (!blob) {
              fail("Unable to capture a camera frame.");
              return;
            }
            sendPayload(blob);
          },
          "image/jpeg",
          0.8,
        );
      }
      watchdog.current = setTimeout(
        () => fail("Cannot connect to the detection server."),
        45000,
      );
      ws.onopen = () => {
        clearTimeout(watchdog.current);
        if (current === generation.current) {
          send();
        }
      };
      ws.onmessage = (event) => {
        if (current !== generation.current) return;
        clearTimeout(watchdog.current);
        try {
          const reply = JSON.parse(event.data);
          if (reply.type === "error") {
            fail(reply.detail);
            return;
          }
          if (reply.type !== "detection" || !reply.annotated_image || !Array.isArray(reply.detections)) {
            throw Error("Invalid detection response");
          }
          setPhase("live");
          if (cctv) {
            const receivedAt = Date.now();
            setStartedAt(value => value || receivedAt);
          }
          setImage(reply.annotated_image);
          setDetections(reply.detections);
          setPriority(reply.review_priority ?? null);
          timer.current = setTimeout(send, 100);
        } catch {
          fail("The detection server returned an invalid response.");
        }
      };
      ws.onerror = () =>
        fail("Cannot connect to the backend. Check that it is running.");
      ws.onclose = () =>
        fail("The live connection closed. Start the camera to reconnect.");
    } catch (err) {
      fail(
        err.name === "NotAllowedError"
          ? "Allow camera access in your browser to use live detection."
          : err.name === "NotFoundError"
            ? "No camera was found on this device."
            : err.message,
      );
    }
  }
  async function fullscreen() {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch {
      setError(
        "Fullscreen is unavailable in this browser. The camera view still fills this tab.",
      );
    }
  }
  return (
    <main className={"camera-page" + (cctv ? " cctv-page" : "")}>
      <div className="camera-top">
        <Brand />
        <span className={"live-status " + (phase === "live" ? "active" : "")}>
          <span />
          {phase === "live"
            ? "Camera connected"
            : phase === "connecting"
              ? "Connecting camera"
              : "Camera standby"}
        </span>
      </div>
      {cctv && (
        <div className="cctv-toolbar">
          <h1><Cctv size={20} /> CCTV detection</h1>
          <div className="cctv-sources" role="group" aria-label="Video source">
            <button aria-pressed={!rtsp} onClick={() => changeSource("demo")}>Laptop demo</button>
            <button aria-pressed={rtsp} onClick={() => changeSource("rtsp")}>RTSP camera</button>
          </div>
        </div>
      )}
      <div className="camera-stage">
        <video
          ref={video}
          muted
          playsInline
          className="capture-video"
          aria-hidden="true"
        />
        {image ? (
          <img
            className="camera-result"
            src={image}
            alt="Live camera with fire and smoke detections"
          />
        ) : (
          <div className="camera-empty">
            <Ember />
            <h1>
              {phase === "connecting" ? "Connecting to video source…" : cctv ? "Monitor on standby" : "Your live view starts here."}
            </h1>
            <p>{rtsp
              ? "Start the configured camera feed for live fire and smoke detection."
              : "Enable your laptop camera to detect fire and smoke in real time."}</p>
          </div>
        )}
        <div className="view-corner tl" />
        <div className="view-corner tr" />
        <div className="view-corner bl" />
        <div className="view-corner br" />
        {cctv && <CctvOverlay rtsp={rtsp} startedAt={startedAt} />}
        {priority && (
          <div className="camera-priority">
            <ReviewPriority priority={priority} />
          </div>
        )}
        {image && (
          <div className="camera-detections" aria-live="polite">
            {detections.length ? (
              detections.map((item, i) => (
                <span className={"detection-chip " + item.label} key={i}>
                  {item.label} <b>{Math.round(item.confidence * 100)}%</b>
                </span>
              ))
            ) : (
              <span className="no-detections">No detections in this frame</span>
            )}
          </div>
        )}
      </div>
      <div className="camera-controls">
        {error && (
          <p className="error" role="alert">
            <AlertCircle size={18} />
            {error}
          </p>
        )}
        <div className="camera-control-row">
          <span className="camera-hint">{cctv ? "Live monitoring · No recording" : "Fire & smoke · Live analysis"}</span>
          <button
            className={
              "detect-button " + (phase !== "idle" ? "stop-button" : "")
            }
            onClick={phase === "idle" ? start : stop}
            disabled={rtsp && phase === "idle" && rtspStatus !== "configured"}
          >
            {phase === "idle" ? <Camera size={19} /> : <Square size={17} />}{" "}
            {phase === "idle" ? (rtsp ? "Connect CCTV" : cctv ? "Start demo" : "Start camera") : "Stop camera"}
          </button>
          <button className="fullscreen-button" onClick={fullscreen}>
            <Maximize size={17} /> Fullscreen
          </button>
        </div>
        {cctv && rtsp && (
          <details className="cctv-setup" open={rtspStatus === "missing" || undefined}>
            <summary>{{
              checking: "Checking backend configuration…",
              configured: "RTSP source configured",
              missing: "RTSP source not configured",
              offline: "Backend unavailable",
            }[rtspStatus]}</summary>
            <p>Set <code>FIRE_CCTV_URL</code> on the computer running FireGuard to your camera or recorder’s RTSP channel URL. Restart the backend and refresh this page. Keep any camera credentials in the backend configuration.</p>
          </details>
        )}
      </div>
    </main>
  );
}

const page = location.pathname.replace(/\/$/, "");

createRoot(document.getElementById("root")).render(
  page === "/cctv" ? <Live cctv /> : page === "/live" ? <Live /> : <Workspace />,
);
