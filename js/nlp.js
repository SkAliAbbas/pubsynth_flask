/**
 * nlp.js — PubSynth NLP Engine (Gemini API-Powered)
 * ===================================================
 * Pipeline:
 *  1. Text Cleaning        — fix PDF octal/hex escapes, ligatures, noise
 *  2. Gemini API Call      — abstractive summary, keywords, domains, methods, datasets
 *  3. Author Analysis      — parse author string
 *  + arXiv API with CORS proxy fallback
 */
'use strict';
window.PubSynth = window.PubSynth || {};

/* ── API KEY MANAGEMENT ─────────────────────────── */
const API_KEY_STORAGE = 'pubsynth_gemini_key';

function getApiKey()  { return localStorage.getItem(API_KEY_STORAGE) || ''; }
function setApiKey(k) { localStorage.setItem(API_KEY_STORAGE, k.trim()); }
function hasApiKey()  { return !!getApiKey(); }

/* ── TEXT CLEANING ──────────────────────────────────
   Fixes garbled PDF-extracted text before any processing.
   Handles: octal escapes, hex escapes, unicode escapes,
            PDF ligatures, hyphenated line-breaks, zero-width chars
──────────────────────────────────────────────────── */
function cleanText(raw) {
  let t = raw;
  t = t.replace(/\\(\d{3})/g, (_, oct) => {
    const code = parseInt(oct, 8);
    return (code >= 32 && code < 127) ? String.fromCharCode(code) : ' ';
  });
  t = t.replace(/\\x([0-9a-fA-F]{2})/g, (_, h) => String.fromCharCode(parseInt(h, 16)));
  t = t.replace(/\\u([0-9a-fA-F]{4})/g, (_, u) => String.fromCharCode(parseInt(u, 16)));
  const ligs = {'ﬁ':'fi','ﬂ':'fl','ﬀ':'ff','ﬃ':'ffi','ﬄ':'ffl','ﬅ':'ft','ﬆ':'st'};
  for (const [l,r] of Object.entries(ligs)) t = t.split(l).join(r);
  t = t.replace(/(\w)-\s*\n\s*(\w)/g, '$1$2');
  t = t.replace(/\\(?![ntr"'\\])/g, ' ');
  t = t.replace(/[\u00a0\u200b\u200c\u200d\ufeff]/g, ' ');
  t = t.replace(/[ \t]{2,}/g, ' ');
  t = t.replace(/\n{3,}/g, '\n\n');
  return t.trim();
}

/* ── GEMINI API ─────────────────────────────────── */
const GEMINI_URL = 'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent';

async function callGemini(prompt) {
  const key = getApiKey();
  if (!key) throw new Error('No API key set. Click the ⚙ icon in the navbar to add your free Gemini API key.');

  const MAX_RETRIES = 3;
  const RETRY_DELAYS = [2000, 5000, 10000]; // backoff: 2s, 5s, 10s

  for (let attempt = 0; attempt <= MAX_RETRIES; attempt++) {
    const resp = await fetch(`${GEMINI_URL}?key=${key}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        contents: [{ parts: [{ text: prompt }] }],
        generationConfig: {
          temperature: 0.3,
          maxOutputTokens: 8192,
          responseMimeType: 'application/json',
        },
      }),
    });

    if (resp.ok) {
      const data = await resp.json();
      const text = data?.candidates?.[0]?.content?.parts?.[0]?.text;
      if (!text) throw new Error('Empty response from Gemini.');
      try {
        // Strip markdown code fences if present (```json ... ```)
        let cleaned = text.trim();
        if (cleaned.startsWith('```')) {
          cleaned = cleaned.replace(/^```(?:json)?\s*\n?/, '').replace(/\n?```\s*$/, '');
        }
        // Extract first JSON object if there's extra text
        const match = cleaned.match(/\{[\s\S]*\}/);
        if (match) return JSON.parse(match[0]);
        return JSON.parse(cleaned);
      } catch (e) {
        console.error('Gemini raw response:', text);
        throw new Error('Gemini returned malformed JSON. Try again.');
      }
    }

    const err = await resp.json().catch(() => ({}));
    const msg = err?.error?.message || `API error ${resp.status}`;

    if (resp.status === 400 && msg.includes('API key')) throw new Error('Invalid API key. Check your key in Settings.');

    // Retry on rate limit (429) or server error (5xx)
    if ((resp.status === 429 || resp.status >= 500) && attempt < MAX_RETRIES) {
      const delay = RETRY_DELAYS[attempt];
      console.warn(`Gemini ${resp.status} — retrying in ${delay/1000}s (attempt ${attempt+1}/${MAX_RETRIES})`);
      await new Promise(r => setTimeout(r, delay));
      continue;
    }

    if (resp.status === 429) throw new Error('Rate limit exceeded after retries. Wait ~30 seconds and try again.');
    throw new Error(msg);
  }
}

/* ── AUTHOR ANALYSIS ────────────────────────────── */
function analyzeAuthors(authorsStr) {
  if (!authorsStr) return { list: [], count: 0 };
  const list = authorsStr.split(/[,;&\n]+/).map(a => a.trim()).filter(Boolean);
  return { list, count: list.length };
}

/* ── MASTER PIPELINE (Gemini-Powered) ───────────── */
async function runPipeline(input, onStep) {
  const { title = '', authors = '', text = '' } = input;

  // Step 0: Clean
  onStep && onStep(0);
  const cleanedText = cleanText(text);
  const fullText = [title, cleanedText].filter(Boolean).join('. ');
  if (!fullText.trim()) return null;

  // Count basic stats from cleaned text
  const allWords = cleanedText.split(/\s+/).filter(w => w.length > 0);
  const allSentences = cleanedText.split(/[.!?]+/).filter(s => s.trim().split(/\s+/).length >= 4);

  // Step 1: Call Gemini
  onStep && onStep(1);
  const prompt = `You are an academic research paper analyst. Analyze the following research paper text and return a JSON object with these exact keys:

{
  "summary": "A detailed 8-12 sentence abstractive summary. Cover: (1) the research problem and motivation, (2) proposed methodology/approach, (3) key experiments and results, (4) main contributions and conclusions. Write in third person academic style. Be thorough and specific — include actual numbers, model names, and dataset results where available.",
  "keywords": [{"term": "keyword", "score": 0.95}, ...],
  "domains": [{"domain": "Domain Name", "hits": 5, "evidence": ["evidence phrase 1", "evidence phrase 2"]}, ...],
  "methods": ["method 1", "method 2", ...],
  "datasets": ["dataset 1", "dataset 2", ...]
}

Rules:
- "keywords": Return exactly 10 keywords ranked by relevance (score 0.0 to 1.0), most relevant first.
- "domains": Detect research domains from these categories: Education & Social Science, Linguistics & Language Studies, Natural Language Processing, Machine Learning, Computer Vision, Healthcare & Biomedical, Privacy & Security, Graph & Knowledge, Speech & Audio, Robotics & Control, Information Retrieval, Software Engineering. Include only relevant ones. "hits" = confidence 1-10, "evidence" = up to 3 matching phrases from the text.
- "methods": List specific techniques/algorithms mentioned (e.g. "attention mechanism", "fine-tuning", "contrastive learning"). Max 8.
- "datasets": List any benchmark datasets mentioned (e.g. "ImageNet", "SQuAD", "GLUE"). Max 6.
- If no methods/datasets found, return empty arrays.

${title ? `Paper title: "${title}"` : ''}
${authors ? `Authors: ${authors}` : ''}

Paper text:
${fullText}`;

  const result = await callGemini(prompt);

  // Step 2: Process results
  onStep && onStep(2);
  const authorInfo = analyzeAuthors(authors);

  // Normalize the response
  const summary = result.summary || 'No summary generated.';
  const keywords = (result.keywords || []).map(k => ({
    term: k.term || '',
    score: typeof k.score === 'number' ? k.score : 0.5,
  }));
  const domains = (result.domains || []).map(d => ({
    domain: d.domain || '',
    hits: d.hits || 1,
    evidence: d.evidence || [],
  }));
  const methods = result.methods || [];
  const datasets = result.datasets || [];

  onStep && onStep(3);

  return {
    title,
    authors: authorInfo,
    summary,
    keywords,
    ner: { domains, methods, datasets },
    wordCount: allWords.length,
    sentenceCount: allSentences.length,
    cleanedText,
  };
}

/* ── arXiv API — direct fetch + CORS proxy fallback ── */
const ARXIV_API = 'https://export.arxiv.org/api/query';
const CORS_PROXY = 'https://corsproxy.io/?url=';

async function searchArxiv(query, maxResults = 6) {
  const apiUrl = `${ARXIV_API}?search_query=all:${encodeURIComponent(query)}&start=0&max_results=${maxResults}&sortBy=relevance`;
  const urls = [apiUrl, CORS_PROXY + encodeURIComponent(apiUrl)];

  let xml = null;
  for (const url of urls) {
    try {
      const resp = await fetch(url, { signal: AbortSignal.timeout(8000) });
      if (!resp.ok) continue;
      xml = await resp.text();
      break;
    } catch (_) { /* try next */ }
  }
  if (!xml) throw new Error('Could not reach arXiv. Check your internet connection.');

  const doc = new DOMParser().parseFromString(xml, 'application/xml');
  const entries = [...doc.querySelectorAll('entry')];
  if (!entries.length) throw new Error('No results found on arXiv for that query.');

  return entries.map(e => ({
    id:       e.querySelector('id')?.textContent?.split('/abs/')?.pop() || '',
    title:    e.querySelector('title')?.textContent?.replace(/\s+/g,' ').trim() || '',
    authors:  [...e.querySelectorAll('author name')].map(a=>a.textContent).join(', '),
    abstract: e.querySelector('summary')?.textContent?.replace(/\s+/g,' ').trim() || '',
    year:     e.querySelector('published')?.textContent?.slice(0,4) || '',
    category: e.querySelector('category')?.getAttribute('term') || '',
    url:      e.querySelector('id')?.textContent?.trim() || '',
  }));
}

/* ── HELPERS ─────────────────────────────────────── */
function escapeHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
function showToast(msg, icon='OK') {
  document.querySelector('.toast')?.remove();
  const t = document.createElement('div');
  t.className = 'toast';
  t.innerHTML = `<span>${icon}</span><span>${escapeHtml(msg)}</span>`;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 4000);
}

window.PubSynth.NLP     = { runPipeline, searchArxiv, cleanText };
window.PubSynth.helpers = { escapeHtml, showToast };
window.PubSynth.apiKey  = { get: getApiKey, set: setApiKey, has: hasApiKey };
