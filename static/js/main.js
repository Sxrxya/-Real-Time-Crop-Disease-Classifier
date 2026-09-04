document.addEventListener('DOMContentLoaded', () => {
  // Navigation tabs
  const navBtns = document.querySelectorAll('.nav-btn');
  const tabContents = document.querySelectorAll('.tab-content');

  navBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      const tabId = btn.getAttribute('data-tab');
      navBtns.forEach(b => b.classList.remove('active'));
      tabContents.forEach(c => c.classList.remove('active'));

      btn.classList.add('active');
      document.getElementById(tabId).classList.add('active');

      if (tabId === 'catalog') {
        loadCatalog();
      }
    });
  });

  // Chat Elements & Image Upload Handles
  const chatBody = document.getElementById('chatBody');
  const userInput = document.getElementById('userInput');
  const sendBtn = document.getElementById('sendBtn');
  const quickChips = document.querySelectorAll('.chip');

  const leafImageInput = document.getElementById('leafImageInput');
  const uploadImageBtn = document.getElementById('uploadImageBtn');
  const sidebarUploadBtn = document.getElementById('sidebarUploadBtn');
  const imagePreviewContainer = document.getElementById('imagePreviewContainer');
  const imagePreviewThumb = document.getElementById('imagePreviewThumb');
  const previewFileName = document.getElementById('previewFileName');
  const cancelImageBtn = document.getElementById('cancelImageBtn');

  let selectedImageFile = null;

  // Upload trigger handlers
  if (uploadImageBtn) {
    uploadImageBtn.addEventListener('click', () => leafImageInput.click());
  }
  if (sidebarUploadBtn) {
    sidebarUploadBtn.addEventListener('click', () => leafImageInput.click());
  }

  leafImageInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
      selectedImageFile = file;
      previewFileName.innerText = file.name;
      const reader = new FileReader();
      reader.onload = (evt) => {
        imagePreviewThumb.src = evt.target.result;
        imagePreviewContainer.style.display = 'flex';
      };
      reader.readAsDataURL(file);
    }
  });

  cancelImageBtn.addEventListener('click', () => {
    clearSelectedImage();
  });

  function clearSelectedImage() {
    selectedImageFile = null;
    leafImageInput.value = '';
    imagePreviewContainer.style.display = 'none';
    imagePreviewThumb.src = '';
  }

  // Quick Chips
  quickChips.forEach(chip => {
    chip.addEventListener('click', () => {
      userInput.value = chip.innerText;
      sendMessage();
    });
  });

  sendBtn.addEventListener('click', sendMessage);
  userInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') sendMessage();
  });

  async function sendMessage() {
    const text = userInput.value.trim();
    if (!text && !selectedImageFile) return;

    // Handle Image Upload Diagnostic
    if (selectedImageFile) {
      const file = selectedImageFile;
      const reader = new FileReader();
      
      reader.onload = async (e) => {
        const imageSrc = e.target.result;
        appendMessage(`Uploaded plant leaf image: ${file.name}`, 'user', imageSrc);
        clearSelectedImage();
        userInput.value = '';

        const typingId = appendTyping("Scanning plant leaf with PyTorch MobileNetV2...");
        
        try {
          const formData = new FormData();
          formData.append('image', file);

          const res = await fetch('/api/predict-image', {
            method: 'POST',
            body: formData
          });

          const data = await res.json();
          removeTyping(typingId);

          if (data.success) {
            appendVisionBotResponse(data);
          } else {
            appendMessage(`Error: ${data.error || 'Failed to classify leaf image'}`, 'bot');
          }
        } catch (err) {
          removeTyping(typingId);
          appendMessage("Failed to reach vision API server.", 'bot');
        }
      };
      
      reader.readAsDataURL(file);
      return;
    }

    // Handle Text Symptom Chat
    appendMessage(text, 'user');
    userInput.value = '';

    const typingId = appendTyping("Analyzing crop text symptoms...");

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text })
      });

      const data = await res.json();
      removeTyping(typingId);

      if (data.success) {
        appendBotResponse(data);
      } else {
        appendMessage("Sorry, an error occurred while processing your request.", 'bot');
      }
    } catch (err) {
      removeTyping(typingId);
      appendMessage("Failed to reach REST API server. Please check connection.", 'bot');
    }
  }

  function appendMessage(text, sender, imageSrc = null) {
    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${sender}`;
    const icon = sender === 'user' ? '👤' : '🌿';

    let imgHtml = imageSrc ? `<img src="${imageSrc}" class="chat-img-preview" alt="Leaf photo" />` : '';

    msgDiv.innerHTML = `
      <div class="avatar">${icon}</div>
      <div class="msg-bubble">
        ${imgHtml}
        <div>${escapeHtml(text)}</div>
      </div>
    `;

    chatBody.appendChild(msgDiv);
    chatBody.scrollTop = chatBody.scrollHeight;
  }

  function appendTyping(msg = "Analyzing crop symptoms...") {
    const id = 'typing_' + Date.now();
    const msgDiv = document.createElement('div');
    msgDiv.className = 'message bot';
    msgDiv.id = id;
    msgDiv.innerHTML = `
      <div class="avatar">🌿</div>
      <div class="msg-bubble">
        <span class="text-muted">${msg}</span>
      </div>
    `;
    chatBody.appendChild(msgDiv);
    chatBody.scrollTop = chatBody.scrollHeight;
    return id;
  }

  function removeTyping(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
  }

  function appendBotResponse(data) {
    const msgDiv = document.createElement('div');
    msgDiv.className = 'message bot';
    const d = data.disease;

    let diseaseHtml = '';
    if (d) {
      const sevClass = d.severity === 'High' ? 'badge-high' : d.severity === 'Medium' ? 'badge-medium' : 'badge-low';
      
      let orgTreat = (d.treatment.organic || []).map(t => `<li>${escapeHtml(t)}</li>`).join('');
      let chemTreat = (d.treatment.chemical || []).map(t => `<li>${escapeHtml(t)}</li>`).join('');
      let prevTreat = (d.treatment.prevention || []).map(t => `<li>${escapeHtml(t)}</li>`).join('');

      diseaseHtml = `
        <div class="disease-card">
          <div class="disease-card-header">
            <span class="disease-title">${escapeHtml(d.crop)} - ${escapeHtml(d.disease_name)}</span>
            <span class="badge ${sevClass}">${escapeHtml(d.severity)} Severity</span>
          </div>
          <div class="text-muted" style="font-size: 0.8rem;">Pathogen: <i>${escapeHtml(d.pathogen)}</i></div>
          
          <div class="section-title">Organic & Cultural Treatment</div>
          <ul class="list-styled">${orgTreat}</ul>
          
          <div class="section-title">Chemical Fungicide / Remedy</div>
          <ul class="list-styled">${chemTreat}</ul>
          
          <div class="section-title">Prevention Tips</div>
          <ul class="list-styled">${prevTreat}</ul>
        </div>
      `;
    }

    msgDiv.innerHTML = `
      <div class="avatar">🌿</div>
      <div class="msg-bubble">
        <div>${data.response}</div>
        ${diseaseHtml}
        <div class="msg-meta">
          <span>Confidence: <b>${data.confidence}%</b></span>
          <span>API Latency: <b>${data.latency_ms}ms</b></span>
        </div>
      </div>
    `;

    chatBody.appendChild(msgDiv);
    chatBody.scrollTop = chatBody.scrollHeight;

    document.getElementById('lastConfidence').innerText = `${data.confidence}%`;
    document.getElementById('lastLatency').innerText = `${data.latency_ms}ms`;
  }

  function appendVisionBotResponse(data) {
    const msgDiv = document.createElement('div');
    msgDiv.className = 'message bot';
    const sevClass = data.severity === 'High' ? 'badge-high' : data.severity === 'Medium' ? 'badge-medium' : 'badge-low';
    
    let orgTreat = (data.treatment.organic || []).map(t => `<li>${escapeHtml(t)}</li>`).join('');
    let chemTreat = (data.treatment.chemical || []).map(t => `<li>${escapeHtml(t)}</li>`).join('');
    let prevTreat = (data.treatment.prevention || []).map(t => `<li>${escapeHtml(t)}</li>`).join('');

    const visionMeta = data.visual_analysis || {};

    const diseaseHtml = `
      <div class="disease-card">
        <div class="disease-card-header">
          <span class="disease-title">📷 ${escapeHtml(data.crop)} - ${escapeHtml(data.disease_name)}</span>
          <span class="badge ${sevClass}">${escapeHtml(data.severity)} Severity</span>
        </div>
        <div class="text-muted" style="font-size: 0.8rem;">Pathogen: <i>${escapeHtml(data.pathogen)}</i></div>
        <div class="text-muted" style="font-size: 0.8rem;">Primary Visual Symptom: <b>${escapeHtml(visionMeta.primary_symptom_detected || 'Discoloration')}</b> (Resolution: ${visionMeta.image_dimensions || '224x224'})</div>

        <div class="section-title">Organic & Cultural Treatment</div>
        <ul class="list-styled">${orgTreat}</ul>
        
        <div class="section-title">Chemical Fungicide / Remedy</div>
        <ul class="list-styled">${chemTreat}</ul>
        
        <div class="section-title">Prevention Tips</div>
        <ul class="list-styled">${prevTreat}</ul>
      </div>
    `;

    msgDiv.innerHTML = `
      <div class="avatar">📷</div>
      <div class="msg-bubble">
        <div>Computer Vision Scan Complete: Identified <b>${escapeHtml(data.disease_name)}</b> on ${escapeHtml(data.crop)}.</div>
        ${diseaseHtml}
        <div class="msg-meta">
          <span>Vision Confidence: <b>${data.confidence}%</b></span>
          <span>Inference Latency: <b>${data.latency_ms}ms</b></span>
        </div>
      </div>
    `;

    chatBody.appendChild(msgDiv);
    chatBody.scrollTop = chatBody.scrollHeight;

    document.getElementById('lastConfidence').innerText = `${data.confidence}%`;
    document.getElementById('lastLatency').innerText = `${data.latency_ms}ms`;
  }

  function escapeHtml(text) {
    if (!text) return '';
    return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  // Load Catalog Function
  async function loadCatalog() {
    const grid = document.getElementById('catalogGrid');
    if (!grid || grid.children.length > 0) return;

    try {
      const res = await fetch('/api/diseases');
      const data = await res.json();
      grid.innerHTML = '';

      data.diseases.forEach(d => {
        const sevClass = d.severity === 'High' ? 'badge-high' : d.severity === 'Medium' ? 'badge-medium' : 'badge-low';
        const card = document.createElement('div');
        card.className = 'catalog-card';
        card.innerHTML = `
          <div class="disease-card-header" style="margin-bottom: 8px;">
            <h4 style="color: var(--accent-mint);">${escapeHtml(d.crop)}</h4>
            <span class="badge ${sevClass}">${escapeHtml(d.severity)}</span>
          </div>
          <h5 style="color: #fff; margin-bottom: 4px;">${escapeHtml(d.disease_name)}</h5>
          <p style="font-size: 0.75rem; color: var(--text-muted); margin-bottom: 10px;">${escapeHtml(d.pathogen)}</p>
          
          <div class="section-title">Key Symptoms</div>
          <ul class="list-styled">${d.symptoms.slice(0, 2).map(s => `<li>${escapeHtml(s)}</li>`).join('')}</ul>
        `;
        grid.appendChild(card);
      });
    } catch (err) {
      grid.innerHTML = '<p class="text-muted">Failed to load disease catalog.</p>';
    }
  }

  // Load Tester UI logic
  const runTestBtn = document.getElementById('runTestBtn');
  if (runTestBtn) {
    runTestBtn.addEventListener('click', async () => {
      const concurrency = parseInt(document.getElementById('concurrencyInput').value) || 10;
      const totalReqs = parseInt(document.getElementById('requestsInput').value) || 50;
      const testResult = document.getElementById('testResult');

      testResult.style.display = 'block';
      testResult.innerHTML = '<p style="color: var(--accent-mint);">Running concurrent load benchmark... Please wait.</p>';

      try {
        const res = await fetch('/api/test-load', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ concurrency: concurrency, total_requests: totalReqs })
        });
        const data = await res.json();

        testResult.innerHTML = `
          <div class="metric-grid" style="margin-top: 12px;">
            <div class="metric-box">
              <div class="metric-value">${data.throughput_req_per_sec}</div>
              <div class="metric-label">Throughput (req/sec)</div>
            </div>
            <div class="metric-box">
              <div class="metric-value">${data.avg_latency_ms} ms</div>
              <div class="metric-label">Avg Latency</div>
            </div>
            <div class="metric-box">
              <div class="metric-value">${data.p95_latency_ms} ms</div>
              <div class="metric-label">P95 Latency</div>
            </div>
            <div class="metric-box">
              <div class="metric-value">${data.successes} / ${data.total_requests}</div>
              <div class="metric-label">Success Count</div>
            </div>
          </div>
        `;
      } catch (err) {
        testResult.innerHTML = '<p style="color: var(--severity-high);">Load test failed to execute.</p>';
      }
    });
  }
});
