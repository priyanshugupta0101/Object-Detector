import { FilesetResolver, FaceDetector, HandLandmarker } from '@mediapipe/tasks-vision';
import type { DetectionBox } from '../types/detection';

const WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/wasm';
const FACE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite';
const HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

interface Point2D {
  x: number;
  y: number;
}

function dist(a: Point2D, b: Point2D): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
}

function boundingBoxFromPoints(
  points: Point2D[],
  padX: number,
  padY: number
): { xmin: number; ymin: number; xmax: number; ymax: number } {
  let xmin = 1;
  let ymin = 1;
  let xmax = 0;
  let ymax = 0;
  for (const p of points) {
    if (p.x < xmin) xmin = p.x;
    if (p.y < ymin) ymin = p.y;
    if (p.x > xmax) xmax = p.x;
    if (p.y > ymax) ymax = p.y;
  }
  return {
    xmin: Math.max(0, xmin - padX),
    ymin: Math.max(0, ymin - padY),
    xmax: Math.min(1, xmax + padX),
    ymax: Math.min(1, ymax + padY),
  };
}

function isFingerExtended(
  landmarks: Point2D[],
  pipIdx: number,
  dipIdx: number,
  tipIdx: number
): boolean {
  const wrist = landmarks[0];
  const pip = landmarks[pipIdx];
  const dip = landmarks[dipIdx];
  const tip = landmarks[tipIdx];
  const dPip = dist(wrist, pip);
  const dDip = dist(wrist, dip);
  const dTip = dist(wrist, tip);
  return dTip > dPip * 1.18 && dTip > dDip * 1.04;
}

function isThumbExtended(landmarks: Point2D[]): boolean {
  const pinkyMcp = landmarks[17];
  const mcp = landmarks[2];
  const ip = landmarks[3];
  const tip = landmarks[4];
  return dist(pinkyMcp, tip) > dist(pinkyMcp, ip) * 1.12 && dist(pinkyMcp, tip) > dist(pinkyMcp, mcp) * 1.18;
}

/**
 * High-FPS, 100% local on-device detector for:
 *  - Human Face (BlazeFace)
 *  - Hands & Pointing Fingers (HandLandmarker, 21 landmarks per hand)
 * Zero API calls, zero rate limits, zero stutter.
 */
class RealtimeLocalVision {
  private faceDetector: FaceDetector | null = null;
  private handLandmarker: HandLandmarker | null = null;
  private loadingPromise: Promise<{ faceReady: boolean; handReady: boolean }> | null = null;
  private lastTimestamp = -1;

  async init(): Promise<{ faceReady: boolean; handReady: boolean }> {
    if (this.faceDetector || this.handLandmarker) {
      return {
        faceReady: Boolean(this.faceDetector),
        handReady: Boolean(this.handLandmarker),
      };
    }
    if (this.loadingPromise) return this.loadingPromise;

    this.loadingPromise = (async () => {
      let faceReady = false;
      let handReady = false;

      try {
        const vision = await FilesetResolver.forVisionTasks(WASM_CDN);

        const [faceRes, handRes] = await Promise.allSettled([
          FaceDetector.createFromOptions(vision, {
            baseOptions: { modelAssetPath: FACE_MODEL_URL, delegate: 'GPU' },
            minDetectionConfidence: 0.5,
            runningMode: 'VIDEO',
          }).catch(() =>
            FaceDetector.createFromOptions(vision, {
              baseOptions: { modelAssetPath: FACE_MODEL_URL, delegate: 'CPU' },
              minDetectionConfidence: 0.5,
              runningMode: 'VIDEO',
            })
          ),
          HandLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'GPU' },
            runningMode: 'VIDEO',
            numHands: 2,
            minHandDetectionConfidence: 0.45,
            minHandPresenceConfidence: 0.45,
            minTrackingConfidence: 0.45,
          }).catch(() =>
            HandLandmarker.createFromOptions(vision, {
              baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'CPU' },
              runningMode: 'VIDEO',
              numHands: 2,
              minHandDetectionConfidence: 0.45,
              minHandPresenceConfidence: 0.45,
              minTrackingConfidence: 0.45,
            })
          ),
        ]);

        if (faceRes.status === 'fulfilled') {
          this.faceDetector = faceRes.value;
          faceReady = true;
        }
        if (handRes.status === 'fulfilled') {
          this.handLandmarker = handRes.value;
          handReady = true;
        }
      } catch {
        // Leave unavailable flags false; caller falls back cleanly
      }

      return { faceReady, handReady };
    })();

    return this.loadingPromise;
  }

  detectFrame(video: HTMLVideoElement): {
    faces: DetectionBox[];
    handsAndFingers: DetectionBox[];
  } {
    const empty = { faces: [], handsAndFingers: [] };
    if (!video.videoWidth || !video.videoHeight || video.readyState < 2) return empty;

    const now = performance.now();
    const timestamp = now <= this.lastTimestamp ? this.lastTimestamp + 1 : now;
    this.lastTimestamp = timestamp;

    const width = video.videoWidth;
    const height = video.videoHeight;
    const faces: DetectionBox[] = [];
    const handsAndFingers: DetectionBox[] = [];

    // 1. Human Face
    if (this.faceDetector) {
      try {
        const res = this.faceDetector.detectForVideo(video, timestamp);
        res.detections.forEach((det, idx) => {
          const bbox = det.boundingBox;
          const score = det.categories?.[0]?.score ?? 0.9;
          if (!bbox || score < 0.5) return;
          faces.push({
            id: `face-${idx}`,
            label: 'Human Face',
            category: 'face',
            confidence: score,
            xmin: Math.max(0, Math.min(1, bbox.originX / width)),
            ymin: Math.max(0, Math.min(1, bbox.originY / height)),
            xmax: Math.max(0, Math.min(1, (bbox.originX + bbox.width) / width)),
            ymax: Math.max(0, Math.min(1, (bbox.originY + bbox.height) / height)),
            source: 'live-local',
          });
        });
      } catch {
        // Ignore transient video frame errors
      }
    }

    // 2. Hands & Pointing Fingers (21 landmarks per hand)
    if (this.handLandmarker) {
      try {
        const res = this.handLandmarker.detectForVideo(video, timestamp);
        res.landmarks.forEach((lm, handIdx) => {
          if (!lm || lm.length < 21) return;

          const score = res.handedness?.[handIdx]?.[0]?.score ?? 0.92;
          const handBox = boundingBoxFromPoints(lm, 0.02, 0.025);

          const indexUp = isFingerExtended(lm, 6, 7, 8);
          const middleUp = isFingerExtended(lm, 10, 11, 12);
          const ringUp = isFingerExtended(lm, 14, 15, 16);
          const pinkyUp = isFingerExtended(lm, 18, 19, 20);
          const thumbUp = isThumbExtended(lm);

          const extendedNonThumb = [
            { name: 'Index Finger', up: indexUp, pts: [lm[5], lm[6], lm[7], lm[8]] },
            { name: 'Middle Finger', up: middleUp, pts: [lm[9], lm[10], lm[11], lm[12]] },
            { name: 'Ring Finger', up: ringUp, pts: [lm[13], lm[14], lm[15], lm[16]] },
            { name: 'Pinky Finger', up: pinkyUp, pts: [lm[17], lm[18], lm[19], lm[20]] },
          ].filter((f) => f.up);

          // Full hand rectangle
          handsAndFingers.push({
            id: `hand-${handIdx}`,
            label: 'Hand',
            category: 'hand',
            confidence: score,
            ...handBox,
            source: 'live-local',
          });

          // Pointing finger detection (tight rectangle directly on the raised finger)
          if (extendedNonThumb.length === 1 && extendedNonThumb[0].name === 'Index Finger') {
            const fingerBox = boundingBoxFromPoints(extendedNonThumb[0].pts, 0.014, 0.018);
            handsAndFingers.push({
              id: `finger-${handIdx}-index`,
              label: 'Pointing Finger',
              category: 'finger',
              confidence: Math.min(0.99, score),
              ...fingerBox,
              source: 'live-local',
            });
          } else if (extendedNonThumb.length === 1) {
            const fingerBox = boundingBoxFromPoints(extendedNonThumb[0].pts, 0.014, 0.018);
            handsAndFingers.push({
              id: `finger-${handIdx}-${extendedNonThumb[0].name}`,
              label: extendedNonThumb[0].name,
              category: 'finger',
              confidence: Math.min(0.99, score),
              ...fingerBox,
              source: 'live-local',
            });
          } else if (extendedNonThumb.length === 0 && thumbUp) {
            const thumbBox = boundingBoxFromPoints([lm[2], lm[3], lm[4]], 0.016, 0.018);
            handsAndFingers.push({
              id: `finger-${handIdx}-thumb`,
              label: 'Thumb',
              category: 'finger',
              confidence: Math.min(0.99, score),
              ...thumbBox,
              source: 'live-local',
            });
          } else if (extendedNonThumb.length === 2) {
            for (const f of extendedNonThumb) {
              const fBox = boundingBoxFromPoints(f.pts, 0.012, 0.016);
              handsAndFingers.push({
                id: `finger-${handIdx}-${f.name}`,
                label: f.name,
                category: 'finger',
                confidence: Math.min(0.99, score),
                ...fBox,
                source: 'live-local',
              });
            }
          }
        });
      } catch {
        // Ignore transient video frame errors
      }
    }

    return { faces, handsAndFingers };
  }
}

export const realtimeLocalVision = new RealtimeLocalVision();
