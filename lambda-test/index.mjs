// ─────────────────────────────────────────────────────────────────────────────
// Lambda: stagex-blur-renderer
// Trigger: Invoked async by stagex-photo-processor
// Purpose (blur_render_flow.svg):
//   Step 2: Read faceMap from DynamoDB
//   Step 3: Classify faces — OPTED_IN → visible, OPTED_OUT/UNKNOWN → blur σ30
//   Step 4: Compute fingerprint = sha256(sorted OPTED_IN faceIndexes)
//   Step 5: Cache check in rendered bucket
//   Step 6: Load raw image from S3
//   Step 7: Sharp single-pass pipeline (rotate → stripEXIF → blur → jpeg85)
//   Step 8: LSB watermark (eventId hash)
//   Step 9: S3 PUT — produces THREE variants:
//            blurred/       → guests + public (non-consenting faces blurred)
//            unblurred/     → photographer only (no blur — sees all faces)
//            thumbs/        → 400px thumbnail (both views)
//   Step 10: Then invokes frame-compositor for framed variants
//
// NOTE: Raw image is NOT touched here — it's already deleted by photo-processor.
//       This Lambda reads from rawS3Key BEFORE the photo-processor deletes it,
//       OR the rawS3Key is passed in the payload if it hasn't been deleted yet.
//       To handle this safely, photo-processor should invoke blur-renderer BEFORE delete.
// ─────────────────────────────────────────────────────────────────────────────
import { createHash } from 'node:crypto';
import {
  S3Client,
  GetObjectCommand,
  PutObjectCommand,
  HeadObjectCommand,
  DeleteObjectCommand
} from '@aws-sdk/client-s3';
import {
  DynamoDBClient,
} from '@aws-sdk/client-dynamodb';
import {
  DynamoDBDocumentClient,
  GetCommand,
  UpdateCommand,
} from '@aws-sdk/lib-dynamodb';
import {
  LambdaClient,
  InvokeCommand,
} from '@aws-sdk/client-lambda';
import sharp from 'sharp';

const REGION              = process.env.AWS_REGION ?? 'eu-west-1';
const RAW_BUCKET          = process.env.S3_BUCKET_RAW;
const RENDERED_BUCKET     = process.env.S3_BUCKET_RENDERED;
const DYNAMO_TABLE        = process.env.DYNAMODB_TABLE;
const FRAME_LAMBDA_NAME   = process.env.FRAME_COMPOSITOR_LAMBDA ?? 'stagex-frame-compositor';
const THUMB_WIDTH         = 400;
const BLUR_SIGMA          = 30;   // per blur_render_flow.svg

const s3     = new S3Client({ region: REGION });
const dynamo = DynamoDBDocumentClient.from(new DynamoDBClient({ region: REGION }));
const lambda = new LambdaClient({ region: REGION });

// ── Key helpers ───────────────────────────────────────────────────────────────
const keys = {
  blurred:         (eventId, photoId) => `${eventId}/blurred/${photoId}.jpg`,
  unblurred:       (eventId, photoId) => `${eventId}/unblurred/${photoId}.jpg`,
  thumb:           (eventId, photoId) => `${eventId}/thumbs/${photoId}.jpg`,
};

// ── S3 helpers ────────────────────────────────────────────────────────────────
async function s3Exists(bucket, key) {
  try {
    await s3.send(new HeadObjectCommand({ Bucket: bucket, Key: key }));
    return true;
  } catch { return false; }
}

async function s3GetBuffer(bucket, key) {
  const obj = await s3.send(new GetObjectCommand({ Bucket: bucket, Key: key }));
  return Buffer.from(await obj.Body.transformToByteArray());
}

async function s3Put(bucket, key, body, extra = {}) {
  await s3.send(new PutObjectCommand({
    Bucket: bucket,
    Key: key,
    Body: body,
    ContentType: 'image/jpeg',
    ServerSideEncryption: 'aws:kms',
    CacheControl: 'max-age=31536000, immutable',
    ...extra,
  }));
  console.log(`[BlurRenderer] PUT s3://${bucket}/${key}`);
}

// ── LSB watermark ─────────────────────────────────────────────────────────────
// Embeds eventId hash across R/G/B LSBs every 100th pixel (blur_render_flow.svg Step 8)
function embedLsbWatermark(buffer, eventId) {
  const hash = createHash('sha256').update(eventId).digest();
  const arr  = new Uint8Array(buffer);
  let   h    = 0;

  for (let i = 0; i < arr.length - 3 && h < hash.length; i += 300) {
    arr[i]   = (arr[i]   & 0xFE) | ((hash[h] >> 2) & 1); // R LSB
    arr[i+1] = (arr[i+1] & 0xFE) | ((hash[h] >> 1) & 1); // G LSB
    arr[i+2] = (arr[i+2] & 0xFE) | ( hash[h]        & 1); // B LSB
    h++;
  }
  return Buffer.from(arr);
}

// ── Build blur overlays for OPTED_OUT / UNKNOWN faces ─────────────────────────
async function buildBlurOverlays(rawBuffer, faceMap) {
  const meta   = await sharp(rawBuffer).metadata();
  const width  = meta.width  ?? 1000;
  const height = meta.height ?? 1000;

  const overlays = await Promise.all(
    faceMap
      .filter(f => f.consentState !== 'OPTED_IN')   // blur everything except OPTED_IN
      .map(async (face) => {
        const box = face.boundingBox;
        if (!box) return null;

        // Add padding around the face bounding box to cover hair/chin edges
        const pad  = 0.15;
        const left = Math.max(0, Math.round((box.Left - pad * box.Width) * width));
        const top  = Math.max(0, Math.round((box.Top  - pad * box.Height) * height));
        const w    = Math.min(width  - left, Math.round((box.Width  + 2 * pad * box.Width) * width));
        const h    = Math.min(height - top,  Math.round((box.Height + 2 * pad * box.Height) * height));

        if (w <= 0 || h <= 0) return null;

        const blurred = await sharp(rawBuffer)
          .rotate()
          .extract({ left, top, width: w, height: h })
          .blur(BLUR_SIGMA)
          .toBuffer();

        return { input: blurred, left, top };
      })
  );

  return overlays.filter(Boolean);
}

// ── Sharp pipeline ────────────────────────────────────────────────────────────
// Step 7 of blur_render_flow.svg:
//   ① rotate()       — apply EXIF orientation
//   ② withMetadata() — strip all EXIF (GDPR data minimisation)
//   ③ composite()    — blur overlays  (blurred variant only)
//   ④ jpeg(85)       — encode + toBuffer()
async function renderVariant(rawBuffer, blurOverlays, applyBlur, eventId) {
  let pipeline = sharp(rawBuffer)
    .rotate()                           // ① EXIF orientation
    .withMetadata({ exif: {} });        // ② strip EXIF

  if (applyBlur && blurOverlays.length > 0) {
    pipeline = pipeline.composite(blurOverlays);   // ③ blur non-consenting faces
  }

  // Extract raw pixel data to safely apply LSB watermark before JPEG compression
  const { data, info } = await pipeline.raw().toBuffer({ resolveWithObject: true });
  const watermarkedData = embedLsbWatermark(data, eventId);

  // ④ encode back to JPEG
  return sharp(watermarkedData, {
    raw: {
      width: info.width,
      height: info.height,
      channels: info.channels,
    }
  }).jpeg({ quality: 85 }).toBuffer();
}

// ── Compute fingerprint ───────────────────────────────────────────────────────
// sha256(sorted OPTED_IN faceIndexes) — per blur_render_flow.svg Step 4
function computeFingerprint(faceMap) {
  const optedInIndexes = faceMap
    .filter(f => f.consentState === 'OPTED_IN')
    .map(f => f.faceIndex)
    .sort((a, b) => a - b);

  return createHash('sha256')
    .update(JSON.stringify(optedInIndexes))
    .digest('hex')
    .slice(0, 16);
}

// ── Main handler ──────────────────────────────────────────────────────────────
export const handler = async (event) => {
  const { photoId, eventId, rawS3Key, faceMap: payloadFaceMap, isPublic = false, photographerId } = event;

  console.log(`[BlurRenderer] START photoId=${photoId} eventId=${eventId} isPublic=${isPublic}`);

  // ── Step 2: Read faceMap from DynamoDB (or use payload for speed) ──────────
  let faceMap = payloadFaceMap;

  if (!faceMap) {
    const item = await dynamo.send(new GetCommand({
      TableName: DYNAMO_TABLE,
      Key: { PK: `EVENT#${eventId}`, SK: `PHOTO#${photoId}` },
    }));
    faceMap = item.Item?.faceMap ?? [];
  }

  // ── Step 4: Compute fingerprint ────────────────────────────────────────────
  const fingerprint = computeFingerprint(faceMap);

  // ── Step 5: Cache check ─────────────────────────────────────────────────────
  const blurredKey   = keys.blurred(eventId, photoId);
  const unblurredKey = keys.unblurred(eventId, photoId);
  const thumbKey     = keys.thumb(eventId, photoId);

  const cached = await s3Exists(RENDERED_BUCKET, blurredKey);
  if (cached) {
    console.log(`[BlurRenderer] Cache HIT — ${blurredKey}`);
    return { cached: true, blurredKey, unblurredKey };
  }

  // ── Step 6: Load raw image ─────────────────────────────────────────────────
  let rawBuffer;
  try {
    rawBuffer = await s3GetBuffer(RAW_BUCKET, rawS3Key);
  } catch (err) {
    console.error(`[BlurRenderer] Cannot load raw image ${rawS3Key}: ${err.message}`);
    return { error: 'raw_not_found' };
  }

  // ── Step 7: Build blur overlays ────────────────────────────────────────────
  const blurOverlays = isPublic ? [] : await buildBlurOverlays(rawBuffer, faceMap);

  // ── Step 7+8: Render BLURRED variant (for guests) ─────────────────────────
  const blurredWatermark = await renderVariant(rawBuffer, blurOverlays, !isPublic, eventId);

  // ── Step 7+8: Render UNBLURRED variant (for photographer only) ────────────
  const unblurredWatermark = await renderVariant(rawBuffer, [], false, eventId); // never blur for photographer

  // ── Thumbnail (from unblurred, 400px wide) ─────────────────────────────────
  const thumbBuffer = await sharp(unblurredWatermark)
    .resize({ width: THUMB_WIDTH, withoutEnlargement: true })
    .jpeg({ quality: 75 })
    .toBuffer();

  // ── Step 9: S3 PUT all variants ────────────────────────────────────────────
  const metadata = { photoId, eventId, fingerprint };
  const metaStr  = JSON.stringify(metadata);

  await Promise.all([
    s3Put(RENDERED_BUCKET, blurredKey,   blurredWatermark,   { Metadata: { ...metadata, variant: 'blurred' } }),
    s3Put(RENDERED_BUCKET, unblurredKey, unblurredWatermark, { Metadata: { ...metadata, variant: 'unblurred' } }),
    s3Put(RENDERED_BUCKET, thumbKey,     thumbBuffer,        { Metadata: { ...metadata, variant: 'thumb' }, CacheControl: 'max-age=86400' }),
  ]);

  // ── Step 10: Update DynamoDB with rendered keys ────────────────────────────
  await dynamo.send(new UpdateCommand({
    TableName: DYNAMO_TABLE,
    Key: { PK: `EVENT#${eventId}`, SK: `PHOTO#${photoId}` },
    UpdateExpression: 'SET blurredKey = :b, unblurredKey = :u, thumbKey = :t, fingerprint = :fp, renderedAt = :ts',
    ExpressionAttributeValues: {
      ':b':  blurredKey,
      ':u':  unblurredKey,
      ':t':  thumbKey,
      ':fp': fingerprint,
      ':ts': new Date().toISOString(),
    },
  }));

  // ── Step 10b: Invoke frame-compositor async ────────────────────────────────
  // Frame compositor will create framed/ and framed-unblurred/ variants
  await lambda.send(new InvokeCommand({
    FunctionName: FRAME_LAMBDA_NAME,
    InvocationType: 'Event',   // async — don't block this response
    Payload: Buffer.from(JSON.stringify({
      photoId,
      eventId,
      blurredKey,
      unblurredKey,
      photographerId,
    })),
  }));

  console.log(`[BlurRenderer] DONE — blurred=${blurredKey} unblurred=${unblurredKey}`);

  // ── Step 11: Delete raw S3 object (GDPR data minimisation) ────────────────
  // This was moved from photo-processor to prevent a race condition where
  // the raw object was deleted before this lambda could read it.
  try {
    await s3.send(new DeleteObjectCommand({ Bucket: RAW_BUCKET, Key: rawS3Key }));
    console.log(`[BlurRenderer] Raw deleted: ${rawS3Key}`);
  } catch (err) {
    console.error(`[BlurRenderer] Failed to delete raw image ${rawS3Key}:`, err.message);
  }

  return {
    cached:        false,
    fingerprint,
    blurredKey,
    unblurredKey,
    thumbKey,
  };
};
