export type DetectionCategory = 'face' | 'person' | 'hand' | 'finger' | 'object';

export type DetectionSource = 'live-local' | 'open-vocab';

export interface DetectionBox {
  id: string;
  label: string;
  category: DetectionCategory;
  confidence: number;
  /** Normalized coordinates [0..1] relative to the displayed image/video frame */
  ymin: number;
  xmin: number;
  ymax: number;
  xmax: number;
  source: DetectionSource;
}

export type DetectionMode = 'hybrid' | 'live-local' | 'open-vocab';

export type AppView = 'camera' | 'python' | 'guide';

export interface SamplePhoto {
  id: string;
  title: string;
  description: string;
  src: string;
}

export interface SnapshotEntry {
  id: string;
  timestamp: string;
  dataUrl: string;
  count: number;
  topLabels: string[];
}

export function getBoxColor(category: DetectionCategory, label: string): string {
  if (category === 'face') return '#D97706';   // Amber
  if (category === 'person') return '#2563EB'; // Cobalt
  if (category === 'hand') return '#0284C7';   // Sky
  if (category === 'finger') return '#E11D48'; // Crimson (pops clearly inside Hand box!)
  const palette = ['#059669', '#7C3AED', '#0D9488', '#CA8A04', '#DB2777'];
  let hash = 0;
  for (let i = 0; i < label.length; i++) {
    hash = (hash * 31 + label.charCodeAt(i)) >>> 0;
  }
  return palette[hash % palette.length];
}
