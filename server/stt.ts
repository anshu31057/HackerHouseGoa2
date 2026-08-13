import dotenv from 'dotenv';
import fs from 'fs';
dotenv.config({ override: true });

export interface TranscribeResult {
  transcript: string;
  latencyMs: number;
  provider: string;
}

export async function transcribeAudioBuffer(
  audioBuffer: Buffer,
  filename: string = 'audio.wav'
): Promise<TranscribeResult> {
  const startTime = performance.now();

  let rawKey = process.env.SARVAM_API_KEY || '';

  // Fallback check .env or .env.example if process.env key is empty or stale
  if (fs.existsSync('.env')) {
    const envContent = fs.readFileSync('.env', 'utf8');
    const parsed = dotenv.parse(envContent);
    if (parsed.SARVAM_API_KEY) {
      rawKey = parsed.SARVAM_API_KEY;
    }
  } else if (!rawKey && fs.existsSync('.env.example')) {
    const envContent = fs.readFileSync('.env.example', 'utf8');
    const parsed = dotenv.parse(envContent);
    if (parsed.SARVAM_API_KEY) {
      rawKey = parsed.SARVAM_API_KEY;
    }
  }

  const apiKey = rawKey.trim().replace(/^["']|["']$/g, '');

  const isConfigured = Boolean(apiKey);
  const keyPrefix = apiKey ? apiKey.substring(0, 4) : '';
  const keyLength = apiKey ? apiKey.length : 0;

  console.log(`SARVAM_CONFIGURED=${isConfigured}`);
  console.log(`SARVAM_KEY_PREFIX=${keyPrefix}`);
  console.log(`SARVAM_KEY_LENGTH=${keyLength}`);

  if (!apiKey) {
    throw new Error('STT_API_KEY_MISSING');
  }

  const formData = new FormData();
  const blob = new Blob([audioBuffer], { type: 'audio/wav' });
  formData.append('file', blob, filename || 'audio.wav');
  formData.append('model', 'saaras:v3');

  const endpoint = 'https://api.sarvam.ai/speech-to-text';

  const resp = await fetch(endpoint, {
    method: 'POST',
    headers: {
      'api-subscription-key': apiKey,
    },
    body: formData,
  });

  const latencyMs = Number((performance.now() - startTime).toFixed(2));

  if (resp.status === 403) {
    const errText = await resp.text().catch(() => '');
    console.warn(`[SarvamSTT] 403 Forbidden: ${errText}`);
    throw new Error('STT_AUTHENTICATION_FAILED');
  }

  if (!resp.ok) {
    const errText = await resp.text().catch(() => '');
    if (errText.includes('invalid_api_key_error')) {
      throw new Error('STT_AUTHENTICATION_FAILED');
    }
    throw new Error(`Sarvam STT HTTP ${resp.status}: ${errText}`);
  }

  const data = await resp.json();
  if (data.transcript !== undefined) {
    return {
      transcript: (data.transcript || '').trim(),
      latencyMs,
      provider: 'Sarvam AI',
    };
  }

  return {
    transcript: '',
    latencyMs,
    provider: 'Sarvam AI',
  };
}

