/**
 * ML Integration Example
 * =====================
 * This file shows how to integrate the ML models into your HTML page.
 * Copy these patterns into your existing scripts.
 */

// Example 1: Simple Summarization Button
async function exampleSummarize() {
  const userText = document.getElementById('user-text').value;
  
  if (!userText.trim()) {
    alert('Please enter some text');
    return;
  }
  
  document.getElementById('ml-status').textContent = '⏳ Summarizing...';
  
  try {
    const result = await PubSynth.ML.summarize(userText);
    
    if (result.error) {
      alert('Error: ' + result.error);
    } else {
      document.getElementById('ml-output').innerHTML = `
        <div style="background: #f0f8ff; padding: 15px; border-radius: 5px;">
          <h4>Summary (${result.model})</h4>
          <p>${result.summary_text}</p>
        </div>
      `;
    }
  } catch (error) {
    alert('Request failed: ' + error.message);
  } finally {
    document.getElementById('ml-status').textContent = '';
  }
}

// Example 2: Extract Entities
async function exampleExtractEntities() {
  const userText = document.getElementById('user-text').value;
  
  if (!userText.trim()) {
    alert('Please enter some text');
    return;
  }
  
  document.getElementById('ml-status').textContent = '⏳ Extracting entities...';
  
  try {
    const result = await PubSynth.ML.extractEntities(userText);
    
    if (result.error) {
      alert('Error: ' + result.error);
    } else {
      let html = '<h4>Named Entities Found</h4>';
      for (const [label, items] of Object.entries(result.entities)) {
        html += `<p><strong>${label}:</strong> ${items.join(', ')}</p>`;
      }
      
      document.getElementById('ml-output').innerHTML = `
        <div style="background: #f0fff0; padding: 15px; border-radius: 5px;">
          ${html}
          <small>Total entities: ${result.total_count}</small>
        </div>
      `;
    }
  } catch (error) {
    alert('Request failed: ' + error.message);
  } finally {
    document.getElementById('ml-status').textContent = '';
  }
}

// Example 3: Classify Paper
async function exampleClassifyPaper() {
  const userText = document.getElementById('user-text').value;
  
  if (!userText.trim()) {
    alert('Please enter some text');
    return;
  }
  
  document.getElementById('ml-status').textContent = '⏳ Classifying...';
  
  try {
    const result = await PubSynth.ML.classifyPaper(userText);
    
    if (result.error) {
      alert('Error: ' + result.error);
    } else {
      let html = '<h4>Paper Category</h4>';
      for (let i = 0; i < result.labels.length; i++) {
        const score = (result.scores[i] * 100).toFixed(1);
        html += `<p>${result.labels[i]}: <strong>${score}%</strong></p>`;
      }
      
      document.getElementById('ml-output').innerHTML = `
        <div style="background: #fff8f0; padding: 15px; border-radius: 5px;">
          ${html}
        </div>
      `;
    }
  } catch (error) {
    alert('Request failed: ' + error.message);
  } finally {
    document.getElementById('ml-status').textContent = '';
  }
}

// Example 4: Full Analysis Pipeline
async function exampleFullAnalysis() {
  const userText = document.getElementById('user-text').value;
  
  if (!userText.trim()) {
    alert('Please enter some text');
    return;
  }
  
  document.getElementById('ml-status').textContent = '⏳ Running full analysis...';
  
  try {
    const result = await PubSynth.ML.analyzeFull(userText);
    
    if (result.error) {
      alert('Error: ' + result.error);
    } else {
      let html = `
        <h4>📊 Full Analysis Report</h4>
        
        <h5>Summary</h5>
        <p>${result.summary.summary_text}</p>
        
        <h5>Entities</h5>
      `;
      
      for (const [label, items] of Object.entries(result.entities.entities || {})) {
        html += `<p><strong>${label}:</strong> ${items.join(', ')}</p>`;
      }
      
      html += '<h5>Category</h5>';
      for (let i = 0; i < result.classification.labels.length; i++) {
        const score = (result.classification.scores[i] * 100).toFixed(1);
        html += `<p>${result.classification.labels[i]}: ${score}%</p>`;
      }
      
      document.getElementById('ml-output').innerHTML = `
        <div style="background: #f5f5f5; padding: 15px; border-radius: 5px;">
          ${html}
        </div>
      `;
    }
  } catch (error) {
    alert('Request failed: ' + error.message);
  } finally {
    document.getElementById('ml-status').textContent = '';
  }
}

// HTML to add to your page:
/*

<div style="margin-top: 30px; padding: 20px; border: 1px solid #ddd; border-radius: 8px;">
  <h3>🤖 Local ML Features</h3>
  <p>Test the ML models with your own text:</p>
  
  <textarea id="user-text" placeholder="Paste text here..." 
    style="width: 100%; height: 150px; padding: 10px; font-family: monospace;"></textarea>
  
  <div style="margin-top: 10px;">
    <button onclick="exampleSummarize()" style="margin-right: 5px; padding: 8px 15px;">📝 Summarize</button>
    <button onclick="exampleExtractEntities()" style="margin-right: 5px; padding: 8px 15px;">🏷️ Extract Entities</button>
    <button onclick="exampleClassifyPaper()" style="margin-right: 5px; padding: 8px 15px;">🎯 Classify</button>
    <button onclick="exampleFullAnalysis()" style="padding: 8px 15px;">📊 Full Analysis</button>
  </div>
  
  <p id="ml-status" style="color: #666; margin-top: 10px;"></p>
  <div id="ml-output" style="margin-top: 15px;"></div>
</div>

*/
