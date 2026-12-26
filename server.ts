import express, { type Request, type Response } from 'express';
import path from 'path';
import fs from 'fs';
import dotenv from 'dotenv';
import { GoogleGenAI } from '@google/genai';

dotenv.config();

const app = express();
const PORT = Number(process.env.PORT) || 3000;

app.use(express.json({ limit: '12mb' }));

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured in the server environment.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

interface RawDetection {
  label?: string;
  category?: string;
  confidence?: number;
  box_2d?: number[];
}

interface ValidDetection {
  id: string;
  label: string;
  category: 'face' | 'person' | 'object';
  confidence: number;
  ymin: number;
  xmin: number;
  ymax: number;
  xmax: number;
  source: 'open-vocab';
}

function classifyCategory(label: string, rawCategory?: string): 'face' | 'person' | 'object' {
  const lower = label.toLowerCase();
  if (rawCategory === 'face' || lower.includes('face') || lower === 'head') {
    return 'face';
  }
  if (
    rawCategory === 'person' ||
    lower === 'person' ||
    lower === 'human' ||
    lower === 'man' ||
    lower === 'woman' ||
    lower === 'boy' ||
    lower === 'girl' ||
    lower === 'human body'
  ) {
    return 'person';
  }
  return 'object';
}

function normalizeLabel(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return 'Object';
  return trimmed.charAt(0).toUpperCase() + trimmed.slice(1);
}

app.get('/api/health', (_req: Request, res: Response) => {
  res.json({ ok: true });
});

app.post('/api/detect', async (req: Request, res: Response) => {
  try {
    const { image, mimeType, detectFaces = true, detectPeople = true, focusLabels } = req.body as {
      image?: string;
      mimeType?: string;
      detectFaces?: boolean;
      detectPeople?: boolean;
      focusLabels?: string[];
    };

    if (!image || typeof image !== 'string') {
      res.status(400).json({ error: 'Missing image data.' });
      return;
    }

    if (image.length > 8_000_000) {
      res.status(413).json({ error: 'Image frame is too large.' });
      return;
    }

    const base64Data = image.includes(',') ? image.split(',')[1] : image;
    if (!base64Data || !/^[A-Za-z0-9+/=\s]+$/.test(base64Data)) {
      res.status(400).json({ error: 'Invalid image encoding.' });
      return;
    }

    const validMime =
      mimeType && /^image\/(jpeg|jpg|png|webp)$/i.test(mimeType)
        ? mimeType.toLowerCase() === 'image/jpg'
          ? 'image/jpeg'
          : mimeType.toLowerCase()
        : 'image/jpeg';

    const rules: string[] = [
      'Identify EVERY clearly visible object using its SPECIFIC real-world name, NOT generic dataset categories.',
      'Important accuracy rules: A handheld playing card or Uno card MUST be labeled "Uno Card" or "Playing Card" (never "Book" or "Cell Phone"). A writing pen MUST be labeled "Pen" or "Ballpoint Pen", and a pencil MUST be labeled "Pencil" (never "Toothbrush"). Be equally exact for earbuds, chargers, coins, cards, remotes, glasses, watches, keys, mugs, notebooks, and phones.',
      'Do not guess or include faint background clutter. Focus on clearly visible foreground and held items.',
    ];
    if (detectFaces) {
      rules.push(
        'If a human face is visible, include a tight box around the face labeled exactly "Human Face" with category "face".'
      );
    } else {
      rules.push('Do NOT detect or box human faces.');
    }
    if (detectPeople) {
      rules.push(
        'If a human body or torso is clearly visible, include a box labeled "Person" with category "person".'
      );
    } else {
      rules.push('Do NOT detect full human bodies/people.');
    }
    if (Array.isArray(focusLabels) && focusLabels.length > 0) {
      const cleaned = focusLabels
        .map((l) => String(l).trim())
        .filter(Boolean)
        .slice(0, 20);
      if (cleaned.length > 0) {
        rules.push(
          `Pay special attention to locating these specific items if present: ${cleaned.join(', ')}.`
        );
      }
    }

    const prompt = `${rules.join(' ')}

Return tight bounding boxes using normalized 0-1000 coordinates [ymin, xmin, ymax, xmax] where 0,0 is top-left and 1000,1000 is bottom-right. Keep labels short and exact (1-3 words, Title Case). Return 0 to 12 highest-confidence detections with no duplicates.`;

    const ai = getGeminiClient();

    const interaction = await ai.interactions.create({
      model: 'gemini-3.5-flash-lite',
      input: [
        {
          type: 'image',
          mime_type: validMime,
          data: base64Data,
        },
        {
          type: 'text',
          text: prompt,
        },
      ],
      generation_config: {
        thinking_level: 'minimal',
      },
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: {
          type: 'object',
          properties: {
            detections: {
              type: 'array',
              items: {
                type: 'object',
                properties: {
                  label: {
                    type: 'string',
                    description: 'Concise object name such as Pencil, Human Face, Coffee Mug, Smartphone.',
                  },
                  category: {
                    type: 'string',
                    enum: ['face', 'person', 'object'],
                    description: 'Whether this box is a human face, a person/body, or another object.',
                  },
                  confidence: {
                    type: 'number',
                    description: 'Estimated confidence score between 0 and 1.',
                  },
                  box_2d: {
                    type: 'array',
                    items: { type: 'number' },
                    description: 'Normalized bounding box [ymin, xmin, ymax, xmax] scaled from 0 to 1000.',
                  },
                },
                required: ['label', 'category', 'confidence', 'box_2d'],
              },
            },
          },
          required: ['detections'],
        },
      },
      store: false,
    });

    const rawText = interaction.output_text?.trim() || '{"detections":[]}';
    let parsed: { detections?: RawDetection[] } = { detections: [] };
    try {
      parsed = JSON.parse(rawText) as { detections?: RawDetection[] };
    } catch {
      const start = rawText.indexOf('{');
      const end = rawText.lastIndexOf('}');
      if (start !== -1 && end > start) {
        parsed = JSON.parse(rawText.slice(start, end + 1)) as { detections?: RawDetection[] };
      }
    }

    const detections: ValidDetection[] = [];
    const items = Array.isArray(parsed.detections) ? parsed.detections : [];

    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      if (!item || !Array.isArray(item.box_2d) || item.box_2d.length < 4) continue;
      const [rawYmin, rawXmin, rawYmax, rawXmax] = item.box_2d.map((n) => Number(n));
      if ([rawYmin, rawXmin, rawYmax, rawXmax].some((n) => Number.isNaN(n))) continue;

      const ymin = Math.max(0, Math.min(1, rawYmin / 1000));
      const xmin = Math.max(0, Math.min(1, rawXmin / 1000));
      const ymax = Math.max(0, Math.min(1, rawYmax / 1000));
      const xmax = Math.max(0, Math.min(1, rawXmax / 1000));

      if (ymax - ymin < 0.015 || xmax - xmin < 0.015) continue;

      const label = normalizeLabel(String(item.label || 'Object'));
      const category = classifyCategory(label, item.category);
      if (category === 'face' && !detectFaces) continue;
      if (category === 'person' && !detectPeople) continue;

      const rawConf = typeof item.confidence === 'number' ? item.confidence : 0.85;
      const confidence = Math.max(0.1, Math.min(0.99, rawConf > 1 ? rawConf / 100 : rawConf));

      detections.push({
        id: `ov-${Date.now()}-${i}`,
        label: category === 'face' ? 'Human Face' : label,
        category,
        confidence,
        ymin,
        xmin,
        ymax,
        xmax,
        source: 'open-vocab',
      });
    }

    res.json({ detections });
  } catch (err: unknown) {
    const rawMessage = err instanceof Error ? err.message : 'Unknown error';
    const statusFromErr =
      typeof err === 'object' && err !== null && 'status' in err && typeof (err as { status?: unknown }).status === 'number'
        ? (err as { status: number }).status
        : undefined;
    const isRateLimit =
      statusFromErr === 429 ||
      rawMessage.includes('429') ||
      rawMessage.toLowerCase().includes('rate limit') ||
      rawMessage.toLowerCase().includes('resource_exhausted') ||
      rawMessage.toLowerCase().includes('quota');

    const httpStatus = isRateLimit ? 429 : statusFromErr && statusFromErr >= 400 && statusFromErr < 600 ? statusFromErr : 500;
    const clientMessage = isRateLimit
      ? 'Free-tier scan limit reached. Face, Hand & Finger tracking stays live, and python detect.py runs locally with no limit.'
      : 'Object detection is temporarily unavailable. Please try again.';

    console.error('[/api/detect error]', httpStatus);
    res.status(httpStatus).json({ error: clientMessage, rateLimited: isRateLimit });
  }
});

async function startServer() {
  const isProd = process.env.NODE_ENV === 'production';

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req: Request, res: Response) => {
      const indexFile = path.join(distPath, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found. Run npm run build first.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`BoxSight server running at http://localhost:${PORT}`);
  });
}

startServer();
