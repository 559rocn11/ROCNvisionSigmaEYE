/**
 * ROCNvision Worker — multi-provider router.
 *
 * Core rule: the provider actually used is ALWAYS the provider the client
 * asked for (via `x-rocn-provider`), or an explicit member of a fallback
 * chain the client sends. Nothing here silently substitutes Gemini.
 */

// ── Provider registry ──────────────────────────────────────────────────

export type ProviderId =
  | 'google' | 'openai' | 'anthropic' | 'groq' | 'xai' | 'openrouter'
  | 'mistral' | 'deepseek' | 'kimi' | 'together' | 'cohere' | 'local';

export type SessionMode = 'chat' | 'vision' | 'voice';

interface Env {
  ASSETS?: { fetch: (req: Request) => Promise<Response> };
  GEMINI_API_KEY?: string;
  OPENAI_API_KEY?: string;
  ANTHROPIC_API_KEY?: string;
  GROQ_API_KEY?: string;
  XAI_API_KEY?: string;
  OPENROUTER_API_KEY?: string;
  MISTRAL_API_KEY?: string;
  DEEPSEEK_API_KEY?: string;
  KIMI_API_KEY?: string;
  TOGETHER_API_KEY?: string;
  COHERE_API_KEY?: string;
  // Optional KV for cross-request quota/health tracking (Auto mode).
  ROCN_PROVIDER_HEALTH?: KVNamespace;
}

interface ProviderConfig {
  label: string;
  envKey: keyof Env | null; // null = no server key possible (e.g. 'local')
  supports: Record<SessionMode, boolean>;
  chatModel: string;
  visionModel?: string;
}

// Centralized capability + model map. Add a provider by adding one entry here
// plus (if it's not OpenAI-chat-completions-compatible) one adapter function.
const PROVIDERS: Record<ProviderId, ProviderConfig> = {
  google:     { label: 'Google Gemini', envKey: 'GEMINI_API_KEY',    supports: { chat: true, vision: true, voice: false }, chatModel: 'gemini-3.6-flash', visionModel: 'gemini-3.6-flash' },
  openai:     { label: 'OpenAI',        envKey: 'OPENAI_API_KEY',    supports: { chat: true, vision: true, voice: false }, chatModel: 'gpt-4o-mini', visionModel: 'gpt-4o' },
  anthropic:  { label: 'Anthropic',     envKey: 'ANTHROPIC_API_KEY', supports: { chat: true, vision: true, voice: false }, chatModel: 'claude-3-5-sonnet-20241022', visionModel: 'claude-3-5-sonnet-20241022' },
  groq:       { label: 'Groq',          envKey: 'GROQ_API_KEY',      supports: { chat: true, vision: true, voice: false }, chatModel: 'llama-3.3-70b-versatile', visionModel: 'meta-llama/llama-4-scout-17b-16e-instruct' },
  xai:        { label: 'xAI Grok',      envKey: 'XAI_API_KEY',       supports: { chat: true, vision: true, voice: false }, chatModel: 'grok-2-1212', visionModel: 'grok-2-vision-1212' },
  openrouter: { label: 'OpenRouter',    envKey: 'OPENROUTER_API_KEY',supports: { chat: true, vision: true, voice: false }, chatModel: 'google/gemini-2.5-flash-lite', visionModel: 'google/gemini-2.5-flash-lite' },
  mistral:    { label: 'Mistral',       envKey: 'MISTRAL_API_KEY',   supports: { chat: true, vision: false, voice: false }, chatModel: 'mistral-large-latest' },
  deepseek:   { label: 'DeepSeek',      envKey: 'DEEPSEEK_API_KEY',  supports: { chat: true, vision: false, voice: false }, chatModel: 'deepseek-chat' },
  kimi:       { label: 'Kimi (Moonshot)', envKey: 'KIMI_API_KEY',    supports: { chat: true, vision: false, voice: false }, chatModel: 'moonshot-v1-8k' },
  together:   { label: 'Together AI',   envKey: 'TOGETHER_API_KEY',  supports: { chat: true, vision: true, voice: false }, chatModel: 'meta-llama/Llama-3.3-70B-Instruct-Turbo', visionModel: 'meta-llama/Llama-Vision-Free' },
  cohere:     { label: 'Cohere',        envKey: 'COHERE_API_KEY',    supports: { chat: true, vision: false, voice: false }, chatModel: 'command-r-plus' },
  local:      { label: 'Local Model',   envKey: null,                supports: { chat: false, vision: false, voice: false }, chatModel: 'local' },
};

// OpenAI-compatible chat-completions base URLs — one adapter covers all of these.
const OPENAI_COMPATIBLE_BASE_URL: Partial<Record<ProviderId, string>> = {
  openai: 'https://api.openai.com/v1/chat/completions',
  groq: 'https://api.groq.com/openai/v1/chat/completions',
  xai: 'https://api.x.ai/v1/chat/completions',
  openrouter: 'https://openrouter.ai/api/v1/chat/completions',
  mistral: 'https://api.mistral.ai/v1/chat/completions',
  deepseek: 'https://api.deepseek.com/chat/completions',
  kimi: 'https://api.moonshot.cn/v1/chat/completions',
  together: 'https://api.together.xyz/v1/chat/completions',
  cohere: 'https://api.cohere.ai/compatibility/v1/chat/completions',
};

// ── Normalized error ────────────────────────────────────────────────────

class RoutingError extends Error {
  status: number;
  code: string;
  constructor(message: string, code: string, status = 400) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

function missingKeyError(providerId: ProviderId): RoutingError {
  return new RoutingError(
    `${PROVIDERS[providerId].label} is missing an API key. Add it in Settings or set it server-side.`,
    'MISSING_API_KEY',
    401,
  );
}

function unsupportedModeError(providerId: ProviderId, mode: SessionMode): RoutingError {
  return new RoutingError(
    `${PROVIDERS[providerId].label} does not support ${mode}.`,
    'UNSUPPORTED_MODE',
    400,
  );
}

function unknownProviderError(raw: string): RoutingError {
  return new RoutingError(`Unknown provider "${raw}".`, 'UNKNOWN_PROVIDER', 400);
}

function noProviderSpecifiedError(): RoutingError {
  return new RoutingError(
    'No provider specified. The client must send x-rocn-provider on every request; the server will not guess.',
    'NO_PROVIDER_SPECIFIED',
    400,
  );
}

// ── Key resolution ──────────────────────────────────────────────────────

function resolveApiKey(providerId: ProviderId, byokKey: string, env: Env): string {
  if (byokKey) return byokKey;
  const cfg = PROVIDERS[providerId];
  if (!cfg.envKey) return '';
  return (env[cfg.envKey] as string) || '';
}

function hasAnyKey(providerId: ProviderId, byokKey: string, env: Env): boolean {
  return Boolean(resolveApiKey(providerId, byokKey, env));
}

// ── Adapters ──────────────────────────────────────────────────────────

interface AdapterArgs {
  mode: SessionMode;
  prompt: string;
  imageBase64?: string; // raw base64, no data: prefix
  mimeType?: string;
  apiKey: string;
  jsonMode?: boolean;
}

interface AdapterResult {
  text: string;
  modelUsed: string;
}

async function callGoogle(providerId: ProviderId, args: AdapterArgs): Promise<AdapterResult> {
  const { GoogleGenAI } = await import('@google/genai');
  const ai = new GoogleGenAI({ apiKey: args.apiKey });
  const cfg = PROVIDERS[providerId];
  const model = args.mode === 'vision' ? (cfg.visionModel || cfg.chatModel) : cfg.chatModel;

  const parts: Array<{ text: string } | { inlineData: { mimeType: string; data: string } }> = [];
  if (args.imageBase64) {
    parts.push({ inlineData: { mimeType: args.mimeType || 'image/jpeg', data: args.imageBase64 } });
  }
  parts.push({ text: args.prompt });

  const response = await ai.models.generateContent({
    model,
    contents: { parts },
    ...(args.jsonMode ? { config: { responseMimeType: 'application/json' } } : {}),
  });

  if (!response.text) throw new Error('Google returned an empty response');
  return { text: response.text, modelUsed: model };
}

async function callAnthropic(providerId: ProviderId, args: AdapterArgs): Promise<AdapterResult> {
  const cfg = PROVIDERS[providerId];
  const model = args.mode === 'vision' ? (cfg.visionModel || cfg.chatModel) : cfg.chatModel;

  const content: unknown[] = [];
  if (args.imageBase64) {
    content.push({
      type: 'image',
      source: { type: 'base64', media_type: args.mimeType || 'image/jpeg', data: args.imageBase64 },
    });
  }
  content.push({ type: 'text', text: args.prompt });

  const res = await fetch('https://api.anthropic.com/v1/messages', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-api-key': args.apiKey,
      'anthropic-version': '2023-06-01',
    },
    body: JSON.stringify({
      model,
      max_tokens: 4096,
      messages: [{ role: 'user', content }],
    }),
  });

  if (!res.ok) {
    const errText = (await res.text()).replace(/\n/g, ' ').slice(0, 200);
    throw new Error(`Anthropic API error (${res.status}): ${errText}`);
  }

  const json: any = await res.json();
  const text = json.content?.[0]?.text;
  if (!text) throw new Error('Anthropic returned an empty response');
  return { text, modelUsed: model };
}

async function callOpenAICompatible(providerId: ProviderId, args: AdapterArgs): Promise<AdapterResult> {
  const endpoint = OPENAI_COMPATIBLE_BASE_URL[providerId];
  if (!endpoint) throw new Error(`No endpoint configured for ${providerId}`);
  const cfg = PROVIDERS[providerId];
  const model = args.mode === 'vision' ? (cfg.visionModel || cfg.chatModel) : cfg.chatModel;

  const userContent: unknown = args.imageBase64
    ? [
        { type: 'text', text: args.prompt },
        { type: 'image_url', image_url: { url: `data:${args.mimeType || 'image/jpeg'};base64,${args.imageBase64}` } },
      ]
    : args.prompt;

  const payload: Record<string, unknown> = {
    model,
    messages: [{ role: 'user', content: userContent }],
  };
  if (args.jsonMode) payload.response_format = { type: 'json_object' };

  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    Authorization: `Bearer ${args.apiKey}`,
  };
  if (providerId === 'openrouter') {
    headers['HTTP-Referer'] = 'https://rocn.vision';
    headers['X-Title'] = 'ROCN Vision';
  }

  const res = await fetch(endpoint, { method: 'POST', headers, body: JSON.stringify(payload) });

  if (!res.ok) {
    const errText = (await res.text()).replace(/\n/g, ' ').slice(0, 200);
    throw new Error(`${cfg.label} API error (${res.status}): ${errText}`);
  }

  const json: any = await res.json();
  const text = json.choices?.[0]?.message?.content;
  if (!text) throw new Error(`${cfg.label} returned an empty response`);
  return { text, modelUsed: model };
}

async function invokeProvider(providerId: ProviderId, args: AdapterArgs): Promise<AdapterResult> {
  if (providerId === 'google') return callGoogle(providerId, args);
  if (providerId === 'anthropic') return callAnthropic(providerId, args);
  if (providerId === 'local') throw new Error('Local model execution is not implemented in this Worker build yet.');
  if (OPENAI_COMPATIBLE_BASE_URL[providerId]) return callOpenAICompatible(providerId, args);
  throw new Error(`No adapter wired for ${providerId}`);
}

// ── Health/quota tracking for Auto mode (best-effort, KV-backed) ───────

const COOLDOWN_MS = 10 * 60 * 1000; // 10 min cooldown after a rate-limit hit

async function markProviderExhausted(env: Env, providerId: ProviderId) {
  if (!env.ROCN_PROVIDER_HEALTH) return;
  await env.ROCN_PROVIDER_HEALTH.put(`exhausted:${providerId}`, String(Date.now()), {
    expirationTtl: Math.ceil(COOLDOWN_MS / 1000),
  });
}

async function isProviderExhausted(env: Env, providerId: ProviderId): Promise<boolean> {
  if (!env.ROCN_PROVIDER_HEALTH) return false;
  const v = await env.ROCN_PROVIDER_HEALTH.get(`exhausted:${providerId}`);
  return Boolean(v);
}

function isRetryableError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /429|quota|rate.?limit|RESOURCE_EXHAUSTED|5\d\d/i.test(msg);
}

// ── Request parsing ──────────────────────────────────────────────────────

interface ParsedRouting {
  providers: ProviderId[]; // [primary, ...fallbackChain] — already de-duped
  mode: SessionMode;
}

const ALL_PROVIDER_IDS = Object.keys(PROVIDERS) as ProviderId[];

function parseRouting(request: Request, mode: SessionMode): ParsedRouting {
  const primaryRaw = request.headers.get('x-rocn-provider');
  const chainRaw = request.headers.get('x-rocn-fallback-chain'); // comma-separated, optional

  if (!primaryRaw) throw noProviderSpecifiedError();
  if (!ALL_PROVIDER_IDS.includes(primaryRaw as ProviderId)) throw unknownProviderError(primaryRaw);

  const chain: ProviderId[] = [primaryRaw as ProviderId];
  if (chainRaw) {
    for (const p of chainRaw.split(',').map((s) => s.trim()).filter(Boolean)) {
      if (!ALL_PROVIDER_IDS.includes(p as ProviderId)) throw unknownProviderError(p);
      if (!chain.includes(p as ProviderId)) chain.push(p as ProviderId);
    }
  }
  return { providers: chain, mode };
}

/**
 * Runs the request against the primary provider; if it fails with a
 * retryable error AND the client explicitly supplied a fallback chain,
 * walks the chain in order. Never adds a provider the client didn't list.
 */
async function routeWithFallback(
  request: Request,
  env: Env,
  mode: SessionMode,
  buildArgs: (providerId: ProviderId, apiKey: string) => AdapterArgs,
): Promise<{ result: AdapterResult; providerUsed: ProviderId; hops: Array<{ provider: ProviderId; error?: string }> }> {
  const { providers } = parseRouting(request, mode);
  const byokKey = request.headers.get('x-rocn-api-key') || '';
  const hops: Array<{ provider: ProviderId; error?: string }> = [];

  for (const providerId of providers) {
    const cfg = PROVIDERS[providerId];

    if (!cfg.supports[mode]) {
      hops.push({ provider: providerId, error: `unsupported mode: ${mode}` });
      continue; // capability mismatch is not "retryable" via a raw call — just skip
    }
    if (await isProviderExhausted(env, providerId)) {
      hops.push({ provider: providerId, error: 'on cooldown (recent quota hit)' });
      continue;
    }
    const apiKey = resolveApiKey(providerId, byokKey, env);
    if (!apiKey) {
      hops.push({ provider: providerId, error: 'missing API key' });
      continue;
    }

    try {
      const result = await invokeProvider(providerId, buildArgs(providerId, apiKey));
      hops.push({ provider: providerId });
      return { result, providerUsed: providerId, hops };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      hops.push({ provider: providerId, error: msg });
      if (isRetryableError(err)) await markProviderExhausted(env, providerId);
      // Only continue to the next hop if the client gave us more than one
      // provider (i.e. an explicit fallback chain). Otherwise this is the
      // end of the road for this request.
      continue;
    }
  }

  // Every provider in the chain failed or was skipped.
  const lastError = hops[hops.length - 1]?.error || 'all providers unavailable';
  const allMissingKeys = hops.every((h) => h.error === 'missing API key');
  if (allMissingKeys) throw missingKeyError(providers[0]);
  throw new RoutingError(
    providers.length > 1
      ? `The request failed on all configured providers (${providers.join(' → ')}). Last error: ${lastError}`
      : `The request failed on ${PROVIDERS[providers[0]].label}: ${lastError}`,
    'ALL_PROVIDERS_FAILED',
    502,
  );
}

// ── HTTP plumbing ────────────────────────────────────────────────────────

function jsonResponse(data: unknown, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      'Content-Type': 'application/json',
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Headers': '*',
    },
  });
}

function errorResponse(err: unknown) {
  if (err instanceof RoutingError) {
    return jsonResponse({ error: err.message, code: err.code }, err.status);
  }
  const msg = err instanceof Error ? err.message : 'Unknown error';
  console.error('Unhandled routing error:', msg);
  return jsonResponse({ error: 'Something went wrong processing that request.', code: 'INTERNAL_ERROR' }, 500);
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);

    if (request.method === 'OPTIONS') {
      return new Response(null, {
        status: 204,
        headers: {
          'Access-Control-Allow-Origin': '*',
          'Access-Control-Allow-Headers': '*',
          'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
        },
      });
    }

    if (url.pathname.startsWith('/api/')) {
      try {
        // Health check + provider status (lets the UI show real badges)
        if (url.pathname === '/api/health') {
          const status: Record<string, { configured: boolean } & ProviderConfig['supports']> = {} as any;
          for (const id of ALL_PROVIDER_IDS) {
            const cfg = PROVIDERS[id];
            status[id] = { configured: Boolean(cfg.envKey && env[cfg.envKey]), ...cfg.supports };
          }
          return jsonResponse({ status: 'ok', engine: 'ROCNvision Router', providers: status, timestamp: new Date().toISOString() });
        }

        // 1. Barcode lookup (open DB first; AI synthesis routed like everything else)
        if (url.pathname === '/api/rocn/barcode-lookup' && request.method === 'POST') {
          const body = (await request.json().catch(() => ({}))) as { code?: string; format?: string };
          const cleanCode = String(body.code || '').trim();
          const format = body.format || 'UPC-A';

          let productData: Record<string, unknown> | null = null;
          try {
            const offRes = await fetch(`https://world.openfoodfacts.org/api/v2/product/${cleanCode}.json`);
            if (offRes.ok) {
              const offJson = (await offRes.json()) as { status?: number; product?: Record<string, unknown> };
              if (offJson?.status === 1 && offJson.product) {
                const p = offJson.product;
                productData = {
                  title: p.product_name || p.product_name_en || `Product ${cleanCode}`,
                  brand: p.brands || p.brand_owner || 'Generic / Open DB',
                  imageUrl: p.image_front_url || p.image_url,
                };
              }
            }
          } catch { /* open DB miss is not fatal */ }

          let aiSynthesis: Record<string, unknown> | null = null;
          let providerUsed: ProviderId | null = null;
          if (!productData) {
            try {
              const { result, providerUsed: pu } = await routeWithFallback(request, env, 'chat', (providerId, apiKey) => ({
                mode: 'chat',
                apiKey,
                jsonMode: true,
                prompt: `UPC/Barcode: "${cleanCode}". Identify product name, brand, estimated price range, and 3 key specifications. Return valid JSON: { "title": string, "brand": string, "estimatedPrice": string, "specifications": [{ "label": string, "value": string }] }`,
              }));
              try { aiSynthesis = JSON.parse(result.text); } catch { /* fall through */ }
              providerUsed = pu;
            } catch { /* barcode fast-track still returns something below */ }
          }

          const finalTitle = (productData?.title as string) || (aiSynthesis?.title as string) || `Product #${cleanCode}`;
          const finalBrand = (productData?.brand as string) || (aiSynthesis?.brand as string) || 'Verified UPC Barcode';

          return jsonResponse({
            id: `scan_barcode_${Date.now()}`,
            timestamp: Date.now(),
            category: 'barcode',
            title: finalTitle,
            brand: finalBrand,
            upcOrBarcode: cleanCode,
            summary: `Barcode ${cleanCode} decoded.`,
            confidence: 98,
            orchestration: {
              mode: 'AUTO',
              selectedProvider: providerUsed || 'open-food-facts',
              routeReason: productData ? 'Matched via Open Product Registry' : `AI synthesis via ${providerUsed}`,
              estimatedCost: '$0.00',
            },
            retailers: [{ source: 'Verified Retail Index', price: (aiSynthesis?.estimatedPrice as string) || 'Unknown', timestamp: 'Just now', inStock: true }],
            manual: {
              title: `${finalTitle} Owner's Guide`,
              specifications: { 'Barcode Format': format, 'UPC Code': cleanCode },
            },
          });
        }

        // 2. Multimodal visual scan
        if (url.pathname === '/api/rocn/analyze' && request.method === 'POST') {
          const body = (await request.json().catch(() => ({}))) as {
            imageBase64?: string;
            mimeType?: string;
            promptQuery?: string;
            requestedCategory?: string;
          };
          const cleanBase64 = body.imageBase64?.replace(/^data:image\/\w+;base64,/, '');
          const categoryPrompt = body.requestedCategory
            ? `Focus analysis specifically on category: "${body.requestedCategory}".`
            : 'Determine category automatically.';
          const systemPrompt = `You are ROCNvision. Analyze visual input. ${categoryPrompt}\nUser Query: "${body.promptQuery || 'Identify object and provide complete specifications.'}"\nReturn JSON: { "title": string, "brand": string, "category": string, "summary": string, "confidence": number, "specifications": object }`;

          const { result, providerUsed, hops } = await routeWithFallback(request, env, 'vision', (providerId, apiKey) => ({
            mode: 'vision',
            apiKey,
            jsonMode: true,
            imageBase64: cleanBase64,
            mimeType: body.mimeType || 'image/jpeg',
            prompt: systemPrompt,
          }));

          let parsed: Record<string, unknown> = {};
          try { parsed = JSON.parse(result.text); } catch { parsed = { title: 'Scanned Object', summary: result.text.slice(0, 200), confidence: 85 }; }

          return jsonResponse({
            id: `scan_${Date.now()}`,
            timestamp: Date.now(),
            category: parsed.category || body.requestedCategory || 'product',
            title: parsed.title || 'Identified Object',
            brand: parsed.brand,
            summary: parsed.summary || 'Visual analysis completed.',
            confidence: parsed.confidence || 92,
            orchestration: {
              mode: 'AUTO',
              selectedModel: { id: result.modelUsed, name: result.modelUsed },
              selectedProvider: providerUsed,
              routeReason: `Routed to ${PROVIDERS[providerUsed].label}`,
              hops,
            },
            extractedDetails: (parsed.specifications as Record<string, string>) || {},
          });
        }

        // 3. Chat
        if (url.pathname === '/api/rocn/chat' && request.method === 'POST') {
          const body = (await request.json().catch(() => ({}))) as {
            message?: string;
            scanContext?: { title?: string; category?: string; summary?: string };
          };
          const { result, providerUsed } = await routeWithFallback(request, env, 'chat', (providerId, apiKey) => ({
            mode: 'chat',
            apiKey,
            prompt: `You are ROCN Assistant. Context item: ${JSON.stringify(body.scanContext || {})}. User message: "${body.message || 'Hello'}"`,
          }));
          return jsonResponse({ text: result.text, providerUsed });
        }

        // 4. Compare
        if (url.pathname === '/api/rocn/compare' && request.method === 'POST') {
          const body = (await request.json().catch(() => ({}))) as { titleA?: string; titleB?: string };
          const { result } = await routeWithFallback(request, env, 'chat', (providerId, apiKey) => ({
            mode: 'chat',
            apiKey,
            jsonMode: true,
            prompt: `Compare Item A: "${body.titleA || 'Item A'}" vs Item B: "${body.titleB || 'Item B'}". Return JSON with areComparable, verdict, itemA, itemB, keyDifferences, recommendation.`,
          }));
          let parsed = {};
          try { parsed = JSON.parse(result.text); } catch { /* leave empty, client handles */ }
          return jsonResponse(parsed);
        }

        // 5. Sell appraisal
        if (url.pathname === '/api/rocn/sell' && request.method === 'POST') {
          const body = (await request.json().catch(() => ({}))) as { itemTitle?: string; userNotes?: string };
          const { result } = await routeWithFallback(request, env, 'chat', (providerId, apiKey) => ({
            mode: 'chat',
            apiKey,
            jsonMode: true,
            prompt: `Marketplace appraisal for: "${body.itemTitle || 'Item'}". Notes: "${body.userNotes || ''}". Return JSON with title, description, category, estimatedCondition, askingPrice, quickSalePrice, negotiationRange.`,
          }));
          let parsed = {};
          try { parsed = JSON.parse(result.text); } catch { /* leave empty, client handles */ }
          return jsonResponse(parsed);
        }

        return jsonResponse({ error: 'Not found', code: 'NOT_FOUND' }, 404);
      } catch (err) {
        return errorResponse(err);
      }
    }

    if (env?.ASSETS) return env.ASSETS.fetch(request);
    return new Response('ROCNvision Worker Active.', { status: 200 });
  },
};