import { useCallback, useEffect, useRef, useState } from 'react';
import { Camera, Check, Code2, Copy, Download, X } from 'lucide-react';
import { realtimeLocalVision } from './lib/realtimeDetector';
import { downloadPythonProjectZip } from './lib/downloadPythonZip';
import { PYTHON_PROJECT_FILES } from './data/pythonProjectFiles';
import { getBoxColor, type DetectionBox } from './types/detection';

interface SmoothedBox extends DetectionBox {
  targetXmin: number;
  targetYmin: number;
  targetXmax: number;
  targetYmax: number;
  lastSeen: number;
}

function iou(a: DetectionBox, b: DetectionBox): number {
  const ix1 = Math.max(a.xmin, b.xmin);
  const iy1 = Math.max(a.ymin, b.ymin);
  const ix2 = Math.min(a.xmax, b.xmax);
  const iy2 = Math.min(a.ymax, b.ymax);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, (a.xmax - a.xmin) * (a.ymax - a.ymin));
  const areaB = Math.max(0, (b.xmax - b.xmin) * (b.ymax - b.ymin));
  return inter / (areaA + areaB - inter || 1);
}

function mergeSmoothed(
  existing: SmoothedBox[],
  incoming: DetectionBox[],
  now: number,
  maxAgeMs: number
): SmoothedBox[] {
  const updated: SmoothedBox[] = existing.map((b) => ({ ...b }));
  const used = new Set<number>();

  for (const det of incoming) {
    let bestIdx = -1;
    let bestScore = 0.22;
    for (let i = 0; i < updated.length; i++) {
      if (used.has(i)) continue;
      const cand = updated[i];
      if (cand.category !== det.category) continue;
      const sameLabel = cand.label.toLowerCase() === det.label.toLowerCase();
      const overlap = iou(cand, det);
      const score = overlap + (sameLabel ? 0.28 : 0);
      if (score > bestScore) {
        bestScore = score;
        bestIdx = i;
      }
    }

    if (bestIdx !== -1) {
      used.add(bestIdx);
      const item = updated[bestIdx];
      item.label = det.label;
      item.confidence = det.confidence;
      item.targetXmin = det.xmin;
      item.targetYmin = det.ymin;
      item.targetXmax = det.xmax;
      item.targetYmax = det.ymax;
      item.lastSeen = now;
    } else {
      updated.push({
        ...det,
        targetXmin: det.xmin,
        targetYmin: det.ymin,
        targetXmax: det.xmax,
        targetYmax: det.ymax,
        lastSeen: now,
      });
    }
  }

  return updated.filter((b) => now - b.lastSeen <= maxAgeMs);
}

function drawLabelAndBox(
  ctx: CanvasRenderingContext2D,
  box: SmoothedBox,
  rectX: number,
  rectY: number,
  rectW: number,
  rectH: number,
  mirrored: boolean
) {
  const nx1 = mirrored ? 1 - box.xmax : box.xmin;
  const nx2 = mirrored ? 1 - box.xmin : box.xmax;

  const x = rectX + nx1 * rectW;
  const y = rectY + box.ymin * rectH;
  const w = Math.max(12, (nx2 - nx1) * rectW);
  const h = Math.max(12, (box.ymax - box.ymin) * rectH);

  const color = getBoxColor(box.category, box.label);

  ctx.strokeStyle = color;
  ctx.lineWidth = box.category === 'finger' ? 2.5 : 2;
  ctx.strokeRect(x, y, w, h);

  const text = `${box.label} ${Math.round(box.confidence * 100)}%`;
  ctx.font = '600 12.5px "DM Sans", system-ui, sans-serif';
  const metrics = ctx.measureText(text);
  const padX = 7;
  const bannerH = 22;
  const bannerW = Math.ceil(metrics.width + padX * 2);

  let bannerX = x - 1;
  if (bannerX + bannerW > rectX + rectW) {
    bannerX = Math.max(rectX, rectX + rectW - bannerW);
  }
  const bannerY = y - bannerH < rectY ? y : y - bannerH;

  ctx.fillStyle = color;
  ctx.fillRect(bannerX, bannerY, bannerW, bannerH);

  ctx.fillStyle = '#FFFFFF';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, bannerX + padX, bannerY + bannerH / 2 + 0.5);
}

/** Tiny 40x22 grayscale fingerprint to detect even small handheld items (like a pen). */
function sampleMotionBuffer(video: HTMLVideoElement, canvas: HTMLCanvasElement): Uint8Array | null {
  if (!video.videoWidth || !video.videoHeight || video.readyState < 2) return null;
  const w = 40;
  const h = 22;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  ctx.drawImage(video, 0, 0, w, h);
  const pixels = ctx.getImageData(0, 0, w, h).data;
  const gray = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const p = i * 4;
    gray[i] = (pixels[p] * 77 + pixels[p + 1] * 150 + pixels[p + 2] * 29) >> 8;
  }
  return gray;
}

/** Returns the fraction [0..1] of cells that changed noticeably (catches thin pens and cards). */
function changedCellRatio(a: Uint8Array | null, b: Uint8Array | null): number {
  if (!a || !b || a.length !== b.length) return 1;
  let changed = 0;
  for (let i = 0; i < a.length; i++) {
    if (Math.abs(a[i] - b[i]) > 16) changed++;
  }
  return changed / a.length;
}

export default function App() {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const scanAbortRef = useRef<AbortController | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const motionCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastScannedGrayRef = useRef<Uint8Array | null>(null);
  const activeRef = useRef(false);

  const faceTracksRef = useRef<SmoothedBox[]>([]);
  const handTracksRef = useRef<SmoothedBox[]>([]);
  const objectTracksRef = useRef<SmoothedBox[]>([]);
  const localFlagsRef = useRef({ faceReady: false, handReady: false });

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [rateNotice, setRateNotice] = useState<string | null>(null);

  const [showCode, setShowCode] = useState(false);
  const [selectedFile, setSelectedFile] = useState(PYTHON_PROJECT_FILES[0].path);
  const [copied, setCopied] = useState(false);

  const activeFile =
    PYTHON_PROJECT_FILES.find((f) => f.path === selectedFile) || PYTHON_PROJECT_FILES[0];

  const stopCamera = useCallback(() => {
    activeRef.current = false;
    if (scanAbortRef.current) {
      scanAbortRef.current.abort();
      scanAbortRef.current = null;
    }
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    faceTracksRef.current = [];
    handTracksRef.current = [];
    objectTracksRef.current = [];
    lastScannedGrayRef.current = null;
    setCameraActive(false);
  }, []);

  const startCamera = useCallback(async () => {
    setCameraError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('Webcam is not supported in this browser. Download detect.py to run it in Python.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30 },
        },
        audio: false,
      });
      streamRef.current = stream;
      activeRef.current = true;
      setCameraActive(true);

      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play().catch(() => {});
        }
      });

      void realtimeLocalVision.init().then((flags) => {
        localFlagsRef.current = flags;
      });
    } catch (err) {
      const msg =
        err instanceof Error && err.name === 'NotAllowedError'
          ? 'Allow camera permission to start live detection, or click Open Camera below.'
          : 'Could not access webcam. Make sure no other app is using it.';
      setCameraError(msg);
      setCameraActive(false);
    }
  }, []);

  // Open camera directly on launch
  useEffect(() => {
    void startCamera();
    return () => stopCamera();
  }, [startCamera, stopCamera]);

  // Smooth 60fps canvas loop + continuous local Human Face, Hand & Pointing Finger tracking
  useEffect(() => {
    if (!cameraActive) return;

    let cancelled = false;
    let lastLocalRun = 0;

    const renderLoop = (now: number) => {
      if (cancelled) return;

      const stage = stageRef.current;
      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (stage && video && canvas && video.videoWidth > 0 && video.videoHeight > 0) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const cssW = stage.clientWidth;
        const cssH = stage.clientHeight;
        const targetW = Math.round(cssW * dpr);
        const targetH = Math.round(cssH * dpr);

        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW;
          canvas.height = targetH;
        }

        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, cssW, cssH);

          const stageRatio = cssW / cssH;
          const videoRatio = video.videoWidth / video.videoHeight;
          let rectW = cssW;
          let rectH = cssH;
          let rectX = 0;
          let rectY = 0;
          if (videoRatio > stageRatio) {
            rectH = cssW / videoRatio;
            rectY = (cssH - rectH) / 2;
          } else {
            rectW = cssH * videoRatio;
            rectX = (cssW - rectW) / 2;
          }

          // Run fast local Face + Hand + Pointing Finger detector at ~22fps (zero lag, zero quota)
          if (
            (localFlagsRef.current.faceReady || localFlagsRef.current.handReady) &&
            now - lastLocalRun > 44
          ) {
            lastLocalRun = now;
            const { faces, handsAndFingers } = realtimeLocalVision.detectFrame(video);
            if (localFlagsRef.current.faceReady) {
              faceTracksRef.current = mergeSmoothed(faceTracksRef.current, faces, now, 320);
            }
            if (localFlagsRef.current.handReady) {
              handTracksRef.current = mergeSmoothed(handTracksRef.current, handsAndFingers, now, 260);
            }
          }

          const smooth = (list: SmoothedBox[], alpha: number) => {
            for (const b of list) {
              b.xmin += (b.targetXmin - b.xmin) * alpha;
              b.ymin += (b.targetYmin - b.ymin) * alpha;
              b.xmax += (b.targetXmax - b.xmax) * alpha;
              b.ymax += (b.targetYmax - b.ymax) * alpha;
            }
          };

          smooth(objectTracksRef.current, 0.28);
          smooth(faceTracksRef.current, 0.42);
          smooth(handTracksRef.current, 0.48);

          // Layer order: objects -> person/face -> hand -> pointing finger on top
          for (const box of objectTracksRef.current) {
            drawLabelAndBox(ctx, box, rectX, rectY, rectW, rectH, true);
          }
          for (const box of faceTracksRef.current) {
            drawLabelAndBox(ctx, box, rectX, rectY, rectW, rectH, true);
          }
          for (const box of handTracksRef.current.filter((b) => b.category === 'hand')) {
            drawLabelAndBox(ctx, box, rectX, rectY, rectW, rectH, true);
          }
          for (const box of handTracksRef.current.filter((b) => b.category === 'finger')) {
            drawLabelAndBox(ctx, box, rectX, rectY, rectW, rectH, true);
          }
        }
      }

      rafRef.current = requestAnimationFrame(renderLoop);
    };

    rafRef.current = requestAnimationFrame(renderLoop);
    return () => {
      cancelled = true;
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [cameraActive]);

  // Continuous, automatic, hands-free object detection (Uno card, pen, pencil, etc.)
  // Uses motion gating so unchanged scenes don't burn quota and backs off cleanly on 429.
  useEffect(() => {
    if (!cameraActive) return;

    let timer: number | null = null;
    let lastScanAt = 0;

    const scheduleNext = (delayMs: number) => {
      if (!activeRef.current) return;
      timer = window.setTimeout(() => void loop(), delayMs);
    };

    const loop = async () => {
      if (!activeRef.current) return;
      const video = videoRef.current;
      if (!video || video.videoWidth === 0 || video.readyState < 2) {
        scheduleNext(300);
        return;
      }

      if (!motionCanvasRef.current) {
        motionCanvasRef.current = document.createElement('canvas');
      }
      const currentGray = sampleMotionBuffer(video, motionCanvasRef.current);
      const changedRatio = changedCellRatio(lastScannedGrayRef.current, currentGray);
      const elapsed = Date.now() - lastScanAt;

      // Trigger immediately when >= 3.5% of the frame changes (catches pens, books, Uno cards),
      // or periodically every 4.5s as a safety refresh.
      if (lastScannedGrayRef.current && changedRatio < 0.035 && elapsed < 4500) {
        scheduleNext(180);
        return;
      }

      if (!captureCanvasRef.current) {
        captureCanvasRef.current = document.createElement('canvas');
      }
      const cap = captureCanvasRef.current;
      const maxEdge = 448;
      const scale = Math.min(1, maxEdge / Math.max(video.videoWidth, video.videoHeight));
      cap.width = Math.round(video.videoWidth * scale);
      cap.height = Math.round(video.videoHeight * scale);
      const ctx = cap.getContext('2d');
      if (!ctx) {
        scheduleNext(400);
        return;
      }
      ctx.drawImage(video, 0, 0, cap.width, cap.height);

      lastScannedGrayRef.current = currentGray;
      lastScanAt = Date.now();

      const controller = new AbortController();
      scanAbortRef.current = controller;

      try {
        const res = await fetch('/api/detect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: controller.signal,
          body: JSON.stringify({
            image: cap.toDataURL('image/jpeg', 0.65),
            mimeType: 'image/jpeg',
            detectFaces: !localFlagsRef.current.faceReady,
            detectPeople: true,
          }),
        });

        if (res.status === 404 || res.status === 405) {
          // Static hosting (e.g., GitHub Pages) has no /api/detect backend;
          // keep continuous local Face, Hand & Finger tracking running smoothly.
          return;
        }

        if (res.status === 429) {
          setRateNotice(
            'Object scan rate limit hit — Face, Hand & Finger tracking stays live. For unlimited object FPS, run python detect.py locally.'
          );
          scheduleNext(20000);
          return;
        }

        if (res.ok && activeRef.current) {
          setRateNotice(null);
          const data = (await res.json()) as { detections?: DetectionBox[] };
          const incoming = Array.isArray(data.detections) ? data.detections : [];
          const now = performance.now();

          if (!localFlagsRef.current.faceReady) {
            const faces = incoming.filter((d) => d.category === 'face');
            faceTracksRef.current = mergeSmoothed(faceTracksRef.current, faces, now, 6000);
          }

          // Exclude face/hand/finger from server list so local 60fps boxes own them cleanly
          const objects = incoming.filter(
            (d) => d.category !== 'face' && d.category !== 'hand' && d.category !== 'finger'
          );

          // Automatically swap to the newly detected objects (no Cancel/Clear click needed)
          objectTracksRef.current = mergeSmoothed(
            objectTracksRef.current,
            objects,
            now,
            objects.length > 0 ? 1500 : 400
          );
        }
      } catch {
        // Keep local Face, Hand & Finger tracking running smoothly
      } finally {
        if (scanAbortRef.current === controller) {
          scanAbortRef.current = null;
        }
      }

      scheduleNext(700);
    };

    scheduleNext(150);

    return () => {
      if (timer !== null) window.clearTimeout(timer);
      if (scanAbortRef.current) {
        scanAbortRef.current.abort();
        scanAbortRef.current = null;
      }
    };
  }, [cameraActive]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Ignore clipboard failures
    }
  };

  return (
    <div className="relative w-screen h-screen bg-black overflow-hidden select-none">
      {/* Direct Full-Screen Camera Viewport */}
      <div ref={stageRef} className="relative w-full h-full flex items-center justify-center">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className={`w-full h-full object-contain -scale-x-100 ${cameraActive ? 'block' : 'hidden'}`}
        />

        {/* Smooth 60fps canvas overlay for Face, Hand, Pointing Finger & Objects */}
        <canvas
          ref={canvasRef}
          className={`pointer-events-none absolute inset-0 w-full h-full ${cameraActive ? 'block' : 'hidden'}`}
        />

        {!cameraActive && (
          <div className="flex flex-col items-center gap-4 px-6 text-center">
            <button
              type="button"
              onClick={() => void startCamera()}
              className="inline-flex items-center gap-2.5 px-6 py-3 text-sm font-semibold text-white bg-[#2563EB] hover:bg-[#1D4ED8] rounded-lg transition-colors cursor-pointer"
            >
              <Camera className="w-4 h-4" />
              <span>Open Camera</span>
            </button>
            {cameraError && (
              <p className="max-w-sm text-xs text-white/75 leading-relaxed">{cameraError}</p>
            )}
          </div>
        )}
      </div>

      {/* Subtle dismissible rate-limit note only when triggered */}
      {rateNotice && (
        <div className="fixed top-4 left-1/2 -translate-x-1/2 z-30 max-w-md w-[calc(100%-2rem)] bg-[#0F172A]/90 text-white border border-white/15 rounded-lg px-4 py-2.5 flex items-start justify-between gap-3 text-xs leading-relaxed">
          <span>{rateNotice}</span>
          <button
            type="button"
            onClick={() => setRateNotice(null)}
            className="text-white/60 hover:text-white cursor-pointer shrink-0 mt-0.5"
            aria-label="Dismiss notice"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Single quiet corner trigger for the Python script */}
      <button
        type="button"
        onClick={() => setShowCode(true)}
        className="fixed bottom-4 right-4 z-20 inline-flex items-center gap-2 px-3.5 py-2 text-xs font-mono font-medium text-white/90 bg-black/70 hover:bg-black/90 border border-white/20 rounded-md transition-colors cursor-pointer"
      >
        <Code2 className="w-3.5 h-3.5" />
        <span>detect.py</span>
      </button>

      {/* Slide-over viewer for the Python terminal script */}
      {showCode && (
        <div
          className="fixed inset-0 z-40 flex justify-end bg-black/60"
          onClick={() => setShowCode(false)}
        >
          <div
            className="w-full max-w-2xl h-full bg-[#0F172A] text-[#E2E8F0] border-l border-[#1E293B] flex flex-col"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-5 py-3.5 border-b border-[#1E293B] flex items-center justify-between gap-4">
              <div className="flex items-center gap-1.5 overflow-x-auto">
                {PYTHON_PROJECT_FILES.map((file) => (
                  <button
                    key={file.path}
                    type="button"
                    onClick={() => setSelectedFile(file.path)}
                    className={`px-2.5 py-1 text-xs font-mono rounded-md whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
                      activeFile.path === file.path
                        ? 'bg-[#2563EB] text-white'
                        : 'text-[#94A3B8] hover:text-white hover:bg-[#1E293B]'
                    }`}
                  >
                    {file.path}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => setShowCode(false)}
                className="text-[#94A3B8] hover:text-white cursor-pointer shrink-0"
                aria-label="Close code viewer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="px-5 py-2.5 bg-[#111827] border-b border-[#1E293B] flex flex-wrap items-center justify-between gap-3 text-xs">
              <code className="font-mono text-[#CBD5E1]">
                pip install -r requirements.txt &amp;&amp; python detect.py
              </code>
              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={() => void handleCopy()}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 bg-[#1E293B] hover:bg-[#334155] text-white rounded-md cursor-pointer"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-[#34D399]" /> : <Copy className="w-3.5 h-3.5" />}
                  <span>{copied ? 'Copied' : 'Copy'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => void downloadPythonProjectZip()}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 bg-[#2563EB] hover:bg-[#1D4ED8] text-white rounded-md cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Download Zip</span>
                </button>
              </div>
            </div>

            <pre className="flex-1 p-5 text-[12.5px] leading-relaxed font-mono overflow-auto slim-scroll">
              <code>{activeFile.content}</code>
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}
