/**
 * ml_client.js — PubSynth Local ML Client
 * ========================================
 * Calls local ML endpoints for:
 *  - Abstractive Summarization (BART)
 *  - Named Entity Recognition (spaCy)
 *  - Zero-shot Classification
 *  - Full Analysis Pipeline
 */

'use strict';
window.PubSynth = window.PubSynth || {};

// ============================================
// Summarization API
// ============================================

/**
 * Generate summary using local BART model
 * @param {string} text - Text to summarize
 * @param {number} maxLength - Max tokens (default: 150)
 * @param {number} minLength - Min tokens (default: 50)
 * @returns {Promise<Object>} - {summary_text, score, model}
 */
async function mlSummarize(text, maxLength = 150, minLength = 50) {
  try {
    const response = await fetch('/api/ml/summarize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, max_length: maxLength, min_length: minLength })
    });
    
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  } catch (error) {
    console.error('ML Summarization error:', error);
    return { error: error.message };
  }
}

// ============================================
// Named Entity Recognition API
// ============================================

/**
 * Extract entities from text (persons, organizations, locations, etc.)
 * @param {string} text - Text to analyze
 * @returns {Promise<Object>} - {entities: {LABEL: [...]}, total_count, model}
 */
async function mlExtractEntities(text) {
  try {
    const response = await fetch('/api/ml/ner', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  } catch (error) {
    console.error('ML NER error:', error);
    return { error: error.message, entities: {} };
  }
}

// ============================================
// Classification API
// ============================================

/**
 * Classify paper into categories (zero-shot)
 * @param {string} text - Paper abstract/content
 * @param {Array<string>} labels - Optional custom labels
 * @returns {Promise<Object>} - {labels, scores, model}
 */
async function mlClassifyPaper(text, labels = null) {
  try {
    const response = await fetch('/api/ml/classify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, labels })
    });
    
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  } catch (error) {
    console.error('ML Classification error:', error);
    return { error: error.message, labels: [], scores: [] };
  }
}

// ============================================
// Full Analysis Pipeline
// ============================================

/**
 * Run full ML pipeline: summarize + NER + classify
 * @param {string} text - Full paper text
 * @returns {Promise<Object>} - {summary, entities, classification}
 */
async function mlAnalyzeFull(text) {
  try {
    const response = await fetch('/api/ml/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  } catch (error) {
    console.error('ML Full Analysis error:', error);
    return { error: error.message };
  }
}

// ============================================
// UI Display Helpers
// ============================================

/**
 * Display summary results on page
 */
function displayMLSummary(summary, containerId = 'ml-summary') {
  const container = document.getElementById(containerId);
  if (!container) return;
  
  if (summary.error) {
    container.innerHTML = `<p class="error">⚠️ Error: ${summary.error}</p>`;
    return;
  }
  
  container.innerHTML = `
    <div class="ml-result">
      <h4>📝 Local ML Summary (BART)</h4>
      <p>${summary.summary_text}</p>
      <small>Model: ${summary.model || 'N/A'}</small>
    </div>
  `;
}

/**
 * Display extracted entities on page
 */
function displayMLEntities(entities, containerId = 'ml-entities') {
  const container = document.getElementById(containerId);
  if (!container) return;
  
  if (entities.error) {
    container.innerHTML = `<p class="error">⚠️ Error: ${entities.error}</p>`;
    return;
  }
  
  let html = `<div class="ml-result"><h4>🏷️ Extracted Entities</h4>`;
  
  for (const [label, items] of Object.entries(entities.entities || {})) {
    html += `<p><strong>${label}:</strong> ${items.join(', ')}</p>`;
  }
  
  html += `<small>Total: ${entities.total_count || 0}</small></div>`;
  container.innerHTML = html;
}

/**
 * Display classification results on page
 */
function displayMLClassification(classification, containerId = 'ml-classification') {
  const container = document.getElementById(containerId);
  if (!container) return;
  
  if (classification.error) {
    container.innerHTML = `<p class="error">⚠️ Error: ${classification.error}</p>`;
    return;
  }
  
  const labels = classification.labels || [];
  const scores = classification.scores || [];
  
  let html = `<div class="ml-result"><h4>🎯 Paper Category</h4>`;
  
  labels.forEach((label, i) => {
    const score = (scores[i] * 100).toFixed(1);
    html += `<p>${label} <strong>${score}%</strong></p>`;
  });
  
  html += `</div>`;
  container.innerHTML = html;
}

// Export for testing
window.PubSynth.ML = {
  summarize: mlSummarize,
  extractEntities: mlExtractEntities,
  classifyPaper: mlClassifyPaper,
  analyzeFull: mlAnalyzeFull,
  displaySummary: displayMLSummary,
  displayEntities: displayMLEntities,
  displayClassification: displayMLClassification
};
