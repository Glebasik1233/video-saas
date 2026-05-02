/**
 * worker/videoWorker.ts
 * ─────────────────────────────────────────────────────────────────────────────
 * Standalone Node.js process. Run with:
 *   npx tsx worker/videoWorker.ts
 *
 * Pipeline per job:
 *   1.  Mark DB → processing
 *   2.  OpenAI GPT-4o-mini → JSON script (narration + Pexels queries)
 *   3.  ElevenLabs          → audio.mp3
 *   4.  Pexels              → download 3-4 trimmed MP4 clips
 *   5.  fluent-ffmpeg       → concat clips → merge audio → final.mp4
 *   6.  AWS S3 / R2         → upload final.mp4, get public URL
 *   7.  Mark DB → completed + video_url
 *   On any failure → Mark DB → failed + error_msg
 * ─────────────────────────────────────────────────────────────────────────────
 */

import 'dotenv/config';
import path from 'path';
import fs from 'fs';
import fsp from 'fs/promises';
import os from 'os';
import { Readable } from 'stream';
import { pipeline } from 'stream/promises';

import { Worker, type Job } from 'bullmq';
import IORedis from 'ioredis';
import { createClient } from '@supabase/supabase-js';
import OpenAI from 'openai';
import ffmpeg from 'fluent-ffmpeg';
import {
  S3Client,
  PutObjectCommand,
  type PutObjectCommandInput,
} from '@aws-sdk/client-s3';

// ─── Shared constants (mirrors lib/queue.ts) ──────────────────────────────────
const VIDEO_QUEUE_NAME = 'video-generation';

interface VideoJobPayload {
  jobId: string;
  prompt: string;
  userId: string;
}

// ─── Env validation ───────────────────────────────────────────────────────────
const REQUIRED_ENV = [
  'REDIS_URL',
  'NEXT_PUBLIC_SUPABASE_URL',
  'SUPABASE_SERVICE_ROLE_KEY',
  'OPENAI_API_KEY',
  'ELEVENLABS_API_KEY',
  'ELEVENLABS_VOICE_ID',
  'PEXELS_API_KEY',
  'AWS_ACCESS_KEY_ID',
  'AWS_SECRET_ACCESS_KEY',
  'AWS_REGION',
  'S3_BUCKET_NAME',
  'S3_PUBLIC_BASE_URL',
] as const;

for (const key of REQUIRED_ENV) {
  if (!process.env[key]) {
    console.error(`[worker] ❌ Missing required env variable: ${key}`);
    process.exit(1);
  }
}

// ─── Clients ──────────────────────────────────────────────────────────────────
const redis = new IORedis(process.env.REDIS_URL!, {
  maxRetriesPerRequest: null,
  tls: process.env.REDIS_URL!.startsWith('rediss://')
    ? { rejectUnauthorized: false }
    : undefined,
});

// Service-role key bypasses RLS so worker can UPDATE any row
const supabase = createClient(
  process.env.NEXT_PUBLIC_SUPABASE_URL!,
  process.env.SUPABASE_SERVICE_ROLE_KEY!,
  { auth: { persistSession: false } }
);

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

// Works for AWS S3 AND Cloudflare R2 (S3-compatible).
// For R2, set S3_ENDPOINT=https://<account-id>.r2.cloudflarestorage.com
const s3 = new S3Client({
  region: process.env.AWS_REGION!,
  credentials: {
    accessKeyId: process.env.AWS_ACCESS_KEY_ID!,
    secretAccessKey: process.env.AWS_SECRET_ACCESS_KEY!,
  },
  ...(process.env.S3_ENDPOINT ? { endpoint: process.env.S3_ENDPOINT } : {}),
});

// ─── Types ────────────────────────────────────────────────────────────────────
interface VideoScript {
  narration: string;
  clips: { query: string; durationSeconds: number }[];
}

interface PexelsVideoFile {
  link: string;
  quality: string;
  width: number;
}

interface PexelsVideo {
  id: number;
  video_files: PexelsVideoFile[];
}

// ─────────────────────────────────────────────────────────────────────────────
// STEP 1 — DB helper
// ─────────────────────────────────────────────────────────────────────────────
async function setJobStatus(
  jobId: string,
  status: 'processing' | 'completed' | 'failed',
  extras: { video_url?: string; error_msg?: string } = {}
): Promise<void> {
  const { error } = await supabase
    .from('video_jobs')
    .update({ status, updated_at: new Date().toISOString(), ...extras })
    .eq('id', jobId);

  if (error) {
    // Log but don't throw — we don't want a DB update failure to hide the real error
    console.error(`[worker] ⚠️  DB status update failed (${status}) for ${jobId}:`, error.message);
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// STEP 2 — OpenAI: generate script
// ─────────────────────────────────────────────────────────────────────────────
async function generateScript(prompt: string): Promise<VideoScript> {
  console.log('[worker] 🤖 Calling OpenAI GPT-4o-mini…');

  const completion = await openai.chat.completions.create({
    model: 'gpt-4o-mini',
    temperature: 0.7,
    response_format: { type: 'json_object' },
    messages: [
      {
        role: 'system',
        content: `You are a video director AI. Given a user's video prompt, return ONLY valid JSON with this exact shape:
{
  "narration": "<30–60 word voice-over script, vivid and cinematic, no special characters>",
  "clips": [
    { "query": "<2–4 word Pexels search query>", "durationSeconds": <integer 3–6> },
    { "query": "<2–4 word Pexels search query>", "durationSeconds": <integer 3–6> },
    { "query": "<2–4 word Pexels search query>", "durationSeconds": <integer 3–6> },
    { "query": "<2–4 word Pexels search query>", "durationSeconds": <integer 3–6> }
  ]
}
Rules:
- Exactly 3 or 4 clips.
- Sum of durationSeconds must be between 12 and 24.
- No markdown, no explanation, raw JSON only.`,
      },
      { role: 'user', content: prompt },
    ],
  });

  const raw = completion.choices[0]?.message?.content ?? '';

  let parsed: VideoScript;
  try {
    // Strip accidental markdown fences if the model misbehaves
    const clean = raw.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '').trim();
    parsed = JSON.parse(clean);
  } catch {
    throw new Error(`OpenAI returned invalid JSON. Raw: ${raw.slice(0, 300)}`);
  }

  if (typeof parsed.narration !== 'string' || !Array.isArray(parsed.clips) || parsed.clips.length < 1) {
    throw new Error(`OpenAI JSON missing fields. Raw: ${raw.slice(0, 300)}`);
  }

  console.log(`[worker] 📝 Narration: "${parsed.narration.slice(0, 70)}…"`);
  console.log(`[worker] 🎬 Clips: ${parsed.clips.map(c => `"${c.query}"(${c.durationSeconds}s)`).join(', ')}`);
  return parsed;
}

// ─────────────────────────────────────────────────────────────────────────────
// STEP 3 — ElevenLabs: text-to-speech
// ─────────────────────────────────────────────────────────────────────────────
async function generateAudio(narration: string, outputPath: string): Promise<void> {
  console.log('[worker] 🎙  Calling ElevenLabs…');

  const response = await fetch(
    `https://api.elevenlabs.io/v1/text-to-speech/${process.env.ELEVENLABS_VOICE_ID}`,
    {
      method: 'POST',
      headers: {
        'xi-api-key': process.env.ELEVENLABS_API_KEY!,
        'Content-Type': 'application/json',
        Accept: 'audio/mpeg',
      },
      body: JSON.stringify({
        text: narration,
        model_id: 'eleven_multilingual_v2',
        voice_settings: { stability: 0.5, similarity_boost: 0.75, style: 0.3 },
      }),
    }
  );

  if (!response.ok) {
    const errText = await response.text().catch(() => '');
    throw new Error(`ElevenLabs HTTP ${response.status}: ${errText.slice(0, 300)}`);
  }

  const buffer = Buffer.from(await response.arrayBuffer());
  if (buffer.length < 1000) {
    throw new Error(`ElevenLabs returned suspiciously small audio (${buffer.length} bytes)`);
  }

  await fsp.writeFile(outputPath, buffer);
  console.log(`[worker] 🔊 Audio ready: ${(buffer.length / 1024).toFixed(1)} KB`);
}

// ─────────────────────────────────────────────────────────────────────────────
// STEP 4 — Pexels: search + download clips
// ─────────────────────────────────────────────────────────────────────────────
async function findPexelsVideoUrl(query: string): Promise<string> {
  const url = `https://api.pexels.com/videos/search?query=${encodeURIComponent(query)}&per_page=8&orientation=portrait`;
  const res = await fetch(url, {
    headers: { Authorization: process.env.PEXELS_API_KEY! },
  });

  if (!res.ok) {
    throw new Error(`Pexels search "${query}" → HTTP ${res.status}`);
  }

  const data = await res.json() as { videos?: PexelsVideo[] };

  if (!data.videos || data.videos.length === 0) {
    throw new Error(`Pexels: no videos found for "${query}"`);
  }

  // Pick best quality file ≤ 1280px wide (avoids giant 4K downloads)
  for (const video of data.videos) {
    const hd = video.video_files
      .filter(f => f.width <= 1280 && f.link.endsWith('.mp4'))
      .sort((a, b) => b.width - a.width)[0];
    if (hd) return hd.link;
  }

  // Fallback: any .mp4
  const fallback = data.videos[0].video_files.find(f => f.link.endsWith('.mp4'));
  if (!fallback) throw new Error(`Pexels: no .mp4 file for "${query}"`);
  return fallback.link;
}

async function downloadFile(url: string, destPath: string): Promise<void> {
  const res = await fetch(url, { headers: { 'User-Agent': 'VoidcastWorker/1.0' } });
  if (!res.ok || !res.body) {
    throw new Error(`Download failed: HTTP ${res.status} for ${url}`);
  }
  const dest = fs.createWriteStream(destPath);
  // Cast needed because Node fetch body is Web Streams API
  await pipeline(Readable.fromWeb(res.body as Parameters<typeof Readable.fromWeb>[0]), dest);
}

async function downloadAndTrimClips(
  clips: VideoScript['clips'],
  workDir: string
): Promise<string[]> {
  const trimmedPaths: string[] = [];

  for (let i = 0; i < clips.length; i++) {
    const { query, durationSeconds } = clips[i];
    console.log(`[worker]    Clip ${i + 1}/${clips.length}: "${query}" (${durationSeconds}s)`);

    const videoUrl = await findPexelsVideoUrl(query);
    const rawPath = path.join(workDir, `raw_${i}.mp4`);
    const trimmedPath = path.join(workDir, `clip_${i}.mp4`);

    await downloadFile(videoUrl, rawPath);
    await trimClip(rawPath, trimmedPath, durationSeconds);
    await fsp.unlink(rawPath);

    trimmedPaths.push(trimmedPath);
  }

  return trimmedPaths;
}

// ─────────────────────────────────────────────────────────────────────────────
// STEP 5 — ffmpeg helpers
// ─────────────────────────────────────────────────────────────────────────────

/** Trim + normalize a clip: 1080×1920 (9:16), 30fps, H.264/AAC */
function trimClip(input: string, output: string, duration: number): Promise<void> {
  return new Promise((resolve, reject) => {
    ffmpeg(input)
      .setDuration(duration)
      .videoCodec('libx264')
      .audioCodec('aac')
      // Scale + pad to 9:16 vertical (Shorts/Reels). Change to '1920x1080' for landscape.
      .videoFilter([
        'scale=1080:1920:force_original_aspect_ratio=decrease',
        'pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black',
      ])
      .outputOptions([
        '-preset fast',
        '-crf 23',
        '-r 30',
        '-pix_fmt yuv420p',
        '-movflags +faststart',
        '-avoid_negative_ts make_zero',
      ])
      .on('end', () => resolve())
      .on('error', (err: Error) => reject(new Error(`trimClip: ${err.message}`)))
      .save(output);
  });
}

/** Concatenate clips using the concat demuxer (no re-encode of video stream) */
function concatClips(clipPaths: string[], output: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const listPath = output.replace('.mp4', '_list.txt');
    // ffmpeg concat list requires absolute paths with escaped single quotes
    const lines = clipPaths.map(p => `file '${p.replace(/'/g, "'\\''")}'`).join('\n');
    fs.writeFileSync(listPath, lines, 'utf8');

    ffmpeg()
      .input(listPath)
      .inputOptions(['-f concat', '-safe 0'])
      .videoCodec('copy')   // stream-copy since clips are already normalized
      .audioCodec('aac')
      .outputOptions(['-movflags +faststart'])
      .on('end', () => { try { fs.unlinkSync(listPath); } catch {} resolve(); })
      .on('error', (err: Error) => {
        try { fs.unlinkSync(listPath); } catch {}
        reject(new Error(`concatClips: ${err.message}`));
      })
      .save(output);
  });
}

/**
 * Mix video's ambient audio (20%) with narration (100%).
 * Uses -shortest so output ends when the shorter stream ends.
 */
function mergeAudio(videoPath: string, audioPath: string, output: string): Promise<void> {
  return new Promise((resolve, reject) => {
    ffmpeg()
      .input(videoPath)
      .input(audioPath)
      .complexFilter([
        '[0:a]volume=0.2[ambient]',
        '[1:a]volume=1.0[narration]',
        '[ambient][narration]amix=inputs=2:duration=first:dropout_transition=2[aout]',
      ])
      .outputOptions([
        '-map 0:v',
        '-map [aout]',
        '-c:v copy',
        '-c:a aac',
        '-b:a 192k',
        '-shortest',
        '-movflags +faststart',
      ])
      .on('end', () => resolve())
      .on('error', (err: Error) => reject(new Error(`mergeAudio: ${err.message}`)))
      .save(output);
  });
}

async function buildFinalVideo(
  clipPaths: string[],
  audioPath: string,
  workDir: string
): Promise<string> {
  console.log('[worker] 🎞  Concatenating clips…');
  const concatPath = path.join(workDir, 'concat.mp4');
  await concatClips(clipPaths, concatPath);

  console.log('[worker] 🎵 Merging narration audio…');
  const finalPath = path.join(workDir, 'final.mp4');
  await mergeAudio(concatPath, audioPath, finalPath);

  await fsp.unlink(concatPath);

  const stat = await fsp.stat(finalPath);
  console.log(`[worker] 🎬 final.mp4 ready (${(stat.size / 1024 / 1024).toFixed(2)} MB)`);
  return finalPath;
}

// ─────────────────────────────────────────────────────────────────────────────
// STEP 6 — Upload to S3 / Cloudflare R2
// ─────────────────────────────────────────────────────────────────────────────
async function uploadToS3(localPath: string, jobId: string): Promise<string> {
  console.log('[worker] ☁️  Uploading to S3/R2…');

  const fileBuffer = await fsp.readFile(localPath);
  const s3Key = `videos/${jobId}/final.mp4`;

  const params: PutObjectCommandInput = {
    Bucket: process.env.S3_BUCKET_NAME!,
    Key: s3Key,
    Body: fileBuffer,
    ContentType: 'video/mp4',
    ContentDisposition: 'inline',
    // Remove the ACL line if your bucket policy handles public access instead
    ...(process.env.S3_ACL ? { ACL: process.env.S3_ACL as 'public-read' } : {}),
  };

  await s3.send(new PutObjectCommand(params));

  const publicUrl = `${process.env.S3_PUBLIC_BASE_URL!.replace(/\/$/, '')}/${s3Key}`;
  console.log(`[worker] 📦 Uploaded → ${publicUrl}`);
  return publicUrl;
}

// ─────────────────────────────────────────────────────────────────────────────
// MAIN JOB PROCESSOR
// ─────────────────────────────────────────────────────────────────────────────
async function processJob(job: Job<VideoJobPayload>): Promise<void> {
  const { jobId, prompt } = job.data;

  // Create isolated temp directory for this job's files
  const workDir = await fsp.mkdtemp(path.join(os.tmpdir(), `voidcast-${jobId.slice(0, 8)}-`));

  console.log(`\n[worker] ══════════════════════════════════════════════════`);
  console.log(`[worker] 🚀 START job=${jobId}`);
  console.log(`[worker] 📄 prompt="${prompt.slice(0, 80)}"`);
  console.log(`[worker] 📁 workDir=${workDir}`);

  try {
    // ── 1. Mark processing ───────────────────────────────────────────────────
    await setJobStatus(jobId, 'processing');
    await job.updateProgress(5);

    // ── 2. Generate script ───────────────────────────────────────────────────
    const script = await generateScript(prompt);
    await job.updateProgress(15);

    // ── 3. Generate audio ────────────────────────────────────────────────────
    const audioPath = path.join(workDir, 'audio.mp3');
    await generateAudio(script.narration, audioPath);
    await job.updateProgress(30);

    // ── 4. Download video clips ──────────────────────────────────────────────
    console.log(`[worker] 📥 Downloading ${script.clips.length} clips from Pexels…`);
    const clipPaths = await downloadAndTrimClips(script.clips, workDir);
    await job.updateProgress(60);

    // ── 5. Build final video (ffmpeg) ────────────────────────────────────────
    const finalVideoPath = await buildFinalVideo(clipPaths, audioPath, workDir);
    await job.updateProgress(80);

    // ── 6. Upload to S3/R2 ───────────────────────────────────────────────────
    const videoUrl = await uploadToS3(finalVideoPath, jobId);
    await job.updateProgress(95);

    // ── 7. Mark completed ────────────────────────────────────────────────────
    await setJobStatus(jobId, 'completed', { video_url: videoUrl });
    await job.updateProgress(100);

    console.log(`[worker] 🎉 DONE job=${jobId}`);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    console.error(`[worker] ❌ FAILED job=${jobId}:`, msg);

    // Always update DB — even if we can't, we re-throw for BullMQ retry logic
    await setJobStatus(jobId, 'failed', { error_msg: msg.slice(0, 500) }).catch(() => {});

    throw err; // BullMQ will apply retry backoff (3 attempts, exponential)
  } finally {
    // Guarantee temp files are always cleaned up, even on success
    await fsp.rm(workDir, { recursive: true, force: true }).catch(() => {});
    console.log(`[worker] 🧹 Cleaned workDir=${workDir}`);
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// WORKER INSTANCE
// ─────────────────────────────────────────────────────────────────────────────
const worker = new Worker<VideoJobPayload>(VIDEO_QUEUE_NAME, processJob, {
  connection: redis,
  concurrency: Number(process.env.WORKER_CONCURRENCY ?? '2'),
  // Stall timeout: jobs longer than 10 min are considered stalled and retried
  lockDuration: 600_000,
  lockRenewTime: 150_000,
});

worker.on('active',   (job) => console.log(`[worker] ▶  active  job=${job.id}`));
worker.on('completed',(job) => console.log(`[worker] ✅ done    job=${job.id} attempts=${job.attemptsMade}`));
worker.on('failed',   (job, err) => {
  const remaining = (job?.opts?.attempts ?? 1) - (job?.attemptsMade ?? 1);
  console.error(`[worker] ❌ failed  job=${job?.id} retries_left=${remaining} err=${err.message}`);
});
worker.on('stalled',  (id) => console.warn(`[worker] ⚠️  stalled job=${id} (will retry)`));
worker.on('error',    (err) => console.error('[worker] Worker error:', err));

// ─────────────────────────────────────────────────────────────────────────────
// GRACEFUL SHUTDOWN
// ─────────────────────────────────────────────────────────────────────────────
async function shutdown(signal: string): Promise<void> {
  console.log(`\n[worker] ${signal} — shutting down gracefully…`);
  // Wait for in-flight jobs to finish (up to 30s)
  await worker.close();
  await redis.quit();
  console.log('[worker] Bye 👋');
  process.exit(0);
}

process.on('SIGTERM', () => shutdown('SIGTERM'));
process.on('SIGINT',  () => shutdown('SIGINT'));
process.on('uncaughtException', (err) => {
  console.error('[worker] Uncaught exception:', err);
  shutdown('uncaughtException');
});
process.on('unhandledRejection', (reason) => {
  console.error('[worker] Unhandled rejection:', reason);
});

console.log(`\n[worker] 🎬 Voidcast Worker ready`);
console.log(`[worker] 📡 queue="${VIDEO_QUEUE_NAME}" concurrency=${process.env.WORKER_CONCURRENCY ?? 2}`);
