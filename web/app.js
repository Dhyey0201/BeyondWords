/* BeyondWords: all walkthrough outputs are illustrative, never inference. */
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const state = { mode: 'walkthrough', example: 'calm', file: null, objectURL: null, samples: null, result: null, busy: false, recorder: null, stream: null, timer: null, recordingStarted: 0, recording: false, request: null };
  const modelDetails = { text: { name: 'Transcript only', symbol: 'T', detail: 'What was said' }, audio: { name: 'Audio only', symbol: '∿', detail: 'WavLM speech representations' }, combined: { name: 'Audio + transcript', symbol: '+', detail: 'Combined evidence' } };
  const walkthroughs = {
    calm: { text: .46, audio: .14, combined: .18, delivery: 'Calm delivery' },
    tense: { text: .46, audio: .79, combined: .76, delivery: 'Tense delivery' }
  };
  const escapeHTML = (text) => String(text ?? '').replace(/[&<>"']/g, (character) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[character]));

  function message(text, kind = '') {
    $('message').textContent = text;
    $('message').className = `message ${kind}`;
    $('message').hidden = !text;
  }

  function renderPredictions(predictions, illustrative = false, intensity = false) {
    $('results-intro').textContent = intensity ? 'Estimated listener-rated frustration intensity (1–10)' : 'Probability of listener-perceived frustration';
    $('prediction-cards').innerHTML = ['text', 'audio', 'combined'].map((id) => {
      const item = predictions.find((value) => value.id === id) || { id, available: false, reason: 'No result returned for this model.' };
      const details = modelDetails[id];
      if (intensity) {
        const available = item.available && Number.isFinite(item.intensity);
        const value = available ? item.intensity.toFixed(1) : '—';
        const width = available ? (item.intensity - 1) / 9 * 100 : 0;
        return `<article class="prediction-card ${id === 'combined' ? 'featured' : ''} ${available ? '' : 'unavailable'}" data-model="${id}" aria-label="${details.name}: ${available ? value + ' out of 10' : 'unavailable'}"><div class="prediction-top"><span class="prediction-name"><span class="model-symbol" aria-hidden="true">${details.symbol}</span>${details.name}</span><span class="prediction-score">${value}${available ? '<small>/10</small>' : ''}</span></div><div class="prediction-detail"><span>${details.detail}</span><span class="mode-label">${available ? 'HAESSIGDB PILOT' : 'NOT RUN'}</span></div><div class="probability-track" aria-hidden="true"><div class="probability-fill" style="width:${width}%"></div></div>${!available && item.reason ? `<p class="prediction-reason">${escapeHTML(item.reason)}</p>` : ''}</article>`;
      }
      const available = item.available !== false && typeof item.probability === 'number' && Number.isFinite(item.probability);
      const probability = available ? Math.max(0, Math.min(1, item.probability)) : null;
      const percent = probability === null ? '—' : Math.round(probability * 100);
      const label = probability === null ? 'Model unavailable' : illustrative ? probability >= .65 ? 'Elevated perceived frustration' : probability <= .35 ? 'Low perceived frustration' : 'Uncertain example' : probability >= .5 ? 'Frustration more likely' : 'Frustration less likely';
      return `<article class="prediction-card ${id === 'combined' ? 'featured' : ''} ${!available ? 'unavailable' : ''}" data-model="${id}" aria-label="${details.name}: ${available ? `${percent} percent probability${illustrative ? ', illustrative' : ''}` : 'unavailable'}"><div class="prediction-top"><span class="prediction-name"><span class="model-symbol" aria-hidden="true">${details.symbol}</span>${details.name}</span><span class="prediction-score">${percent}${available ? '<small>%</small>' : ''}</span></div><div class="prediction-detail"><span>${available ? label : details.detail}</span><span class="mode-label">${illustrative ? 'ILLUSTRATIVE' : available ? item.calibrated ? 'CALIBRATED ON VALIDATION' : 'UNCALIBRATED' : 'NOT RUN'}</span></div><div class="probability-track" aria-hidden="true"><div class="probability-fill" style="width:${probability === null ? 0 : probability * 100}%"></div></div>${!available && item.reason ? `<p class="prediction-reason">${escapeHTML(item.reason)}</p>` : ''}</article>`;
    }).join('');
  }

  function drawWaveform(samples = null, variant = 'calm') {
    const canvas = $('waveform');
    const ratio = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = Math.max(1, Math.round(rect.width * ratio));
    canvas.height = Math.max(1, Math.round(rect.height * ratio));
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(ratio, ratio);
    const width = rect.width, height = rect.height, center = height / 2;
    ctx.strokeStyle = '#e1e8d6';
    ctx.lineWidth = 1;
    ctx.beginPath();ctx.moveTo(0, center);ctx.lineTo(width, center);ctx.stroke();
    const bars = Math.floor(width / 4);
    for (let i = 0; i < bars; i++) {
      let value;
      if (samples && samples.length) {
        const start = Math.floor(i * samples.length / bars), end = Math.max(start + 1, Math.floor((i + 1) * samples.length / bars));
        let peak = 0;
        for (let j = start; j < end; j += Math.max(1, Math.floor((end - start) / 80))) peak = Math.max(peak, Math.abs(samples[j] || 0));
        value = Math.min(.98, peak);
      } else {
        const x = i / bars;
        const phraseEnvelope = Math.pow(Math.sin(x * Math.PI), 1.3) * (.45 + .45 * Math.pow(Math.sin(x * Math.PI * 3.4), 2));
        const rhythm = Math.abs(Math.sin(i * 1.91) * Math.cos(i * .39));
        value = .035 + phraseEnvelope * (.2 + rhythm * .7) * (variant === 'tense' ? 1.08 : .77);
      }
      const barHeight = Math.max(2, value * (height - 8));
      ctx.fillStyle = samples ? '#78964e' : i > bars * .65 ? '#b5c59d' : '#849d62';
      ctx.fillRect(i * 4, center - barHeight / 2, 2, barHeight);
    }
  }

  function clearAudio() {
    if (state.objectURL) URL.revokeObjectURL(state.objectURL);
    state.objectURL = null;
    state.file = null;
    state.samples = null;
    $('audio-player').pause();
    $('audio-player').removeAttribute('src');
    $('audio-player').hidden = true;
    $('audio-file').value = '';
  }

  function showWalkthrough(example = 'calm') {
    if (state.busy || state.recording) return;
    clearAudio();
    state.mode = 'walkthrough';state.example = example;
    const sample = walkthroughs[example];
    state.result = { mode: 'walkthrough', illustrative: true, disclaimer: 'These scores are illustrative interface examples, not predictions or measured performance.', example: sample.delivery, transcript: { text: 'Okay, that’s fine.', source: 'illustrative_script' }, predictions: ['text', 'audio', 'combined'].map((id) => ({ id, probability: sample[id], available: true, calibrated: false })) };
    $('walkthrough-banner').hidden = false;
    $('transcript').value = 'Okay, that’s fine.';
    $('transcript-source').textContent = 'SAME TRANSCRIPT';
    $('audio-name').textContent = 'SAME WORDS / DIFFERENT DELIVERY';
    $('audio-duration').textContent = 'WALKTHROUGH';
    $('waveform-caption').textContent = 'Illustrative waveform · no recording attached';
    $('waveform').setAttribute('aria-label', 'Illustrative waveform. No recording is attached to the walkthrough.');
    $('analyze-button').disabled = true;
    $('analysis-hint').textContent = 'Choose a recording to run a real analysis.';
    $('result-mode').textContent = 'ILLUSTRATIVE / NO INFERENCE';
    document.querySelectorAll('.example-button').forEach((button) => { const active = button.dataset.example === example;button.classList.toggle('active', active);button.setAttribute('aria-pressed', String(active)); });
    renderPredictions(state.result.predictions, true);
    $('decision-summary').innerHTML = `<span class="summary-mark" aria-hidden="true">${example === 'calm' ? '↗' : '∿'}</span><div><strong>${example === 'calm' ? 'A different delivery changes the example.' : 'The words stay exactly the same.'}</strong><p>${example === 'calm' ? 'Switch to tense to explore an illustrative audio-sensitive prediction.' : 'These example scores illustrate the hypothesis. Real improvement must be measured.'}</p></div>`;
    resetMetrics();message('');drawWaveform(null, example);
  }

  function resetMetrics() {
    ['transcription', 'inference', 'total'].forEach((key) => { $(`metric-${key}`).innerHTML = '— <small>not run</small>'; });
  }

  function prepareOwnAudio() {
    if (state.mode === 'walkthrough') {
      state.mode = 'live';state.result = null;
      $('walkthrough-banner').hidden = true;
      $('transcript').value = '';
      $('transcript-source').textContent = 'OPTIONAL INPUT';
      $('result-mode').textContent = 'YOUR RECORDING / READY TO RUN';
      document.querySelectorAll('.example-button').forEach((button) => { button.classList.remove('active');button.setAttribute('aria-pressed', 'false'); });
      renderPredictions(['text', 'audio', 'combined'].map((id) => ({ id, available: false, reason: 'Analyze your recording to see available model predictions.' })));
      $('decision-summary').innerHTML = '<span class="summary-mark" aria-hidden="true">↗</span><div><strong>Ready for your own evidence.</strong><p>Choose a recording, then analyze it with the configured models.</p></div>';
      resetMetrics();
    }
  }

  async function selectFile(file) {
    if (!file || state.busy || state.recording) return;
    if (file.size > 20 * 1024 * 1024) { message('Choose an audio file smaller than 20 MB.', 'error');return; }
    prepareOwnAudio();clearAudio();state.file = file;state.result = null;
    $('transcript').value = '';
    $('transcript-source').textContent = 'OPTIONAL INPUT';
    $('result-mode').textContent = 'YOUR RECORDING / READY TO RUN';
    renderPredictions(['text', 'audio', 'combined'].map((id) => ({ id, available: false, reason: 'Analyze this recording to see available model predictions.' })));
    $('decision-summary').innerHTML = '<span class="summary-mark" aria-hidden="true">↗</span><div><strong>A new recording. A new comparison.</strong><p>Results will appear after you analyze this clip.</p></div>';
    resetMetrics();
    state.objectURL = URL.createObjectURL(file);
    $('audio-player').src = state.objectURL;
    $('audio-player').hidden = false;
    $('audio-name').textContent = file.name;
    $('audio-duration').textContent = `${(file.size / 1024).toFixed(0)} KB`;
    $('waveform-caption').textContent = 'Decoding your recording…';
    $('analyze-button').disabled = true;
    $('analysis-hint').textContent = 'Preparing your recording…';
    message('');
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) { $('waveform-caption').textContent = 'Browser waveform preview unavailable';$('analyze-button').disabled = false;$('analysis-hint').textContent = 'Your clip is ready. Up to 60 seconds.';drawWaveform(new Float32Array(1));return; }
    let context;
    try {
      context = new AudioContextClass();
      const decoded = await context.decodeAudioData(await file.arrayBuffer());
      if (state.file !== file) return;
      if (decoded.duration > 60.05) { $('analyze-button').disabled = true;message('This clip is longer than 60 seconds. Trim it and choose it again.', 'error'); }
      const mono = new Float32Array(decoded.length);
      for (let channel = 0; channel < decoded.numberOfChannels; channel++) { const data = decoded.getChannelData(channel);for (let i = 0; i < mono.length; i++) mono[i] += data[i] / decoded.numberOfChannels; }
      state.samples = mono;
      // Convert decodable formats to PCM WAV so server-side codec support is optional.
      if (decoded.duration <= 60.05) state.file = new File([wavBlob(decoded)], file.name.replace(/\.[^.]+$/, '') + '.wav', { type: 'audio/wav' });
      $('analyze-button').disabled = decoded.duration > 60.05;
      $('analysis-hint').textContent = decoded.duration > 60.05 ? 'Trim this clip to 60 seconds or less.' : 'Your clip is ready. Up to 60 seconds.';
      $('audio-duration').textContent = `${decoded.duration.toFixed(1)} SEC`;
      $('waveform-caption').textContent = 'Waveform from your recording';
      $('waveform').setAttribute('aria-label', 'Waveform calculated from your selected recording.');
      drawWaveform(mono);
    } catch (_) {
      if (state.file !== file) return;
      $('waveform-caption').textContent = 'Waveform unavailable · server will validate audio';
      $('analyze-button').disabled = false;
      $('analysis-hint').textContent = 'Your clip is ready. Server will validate it.';
      drawWaveform(new Float32Array(1));
    } finally { if (context) await context.close().catch(() => {}); }
  }

  function wavBlob(buffer) {
    const count = buffer.length, channels = buffer.numberOfChannels, output = new ArrayBuffer(44 + count * 2), view = new DataView(output);
    const write = (offset, value) => { for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i)); };
    write(0, 'RIFF');view.setUint32(4, 36 + count * 2, true);write(8, 'WAVE');write(12, 'fmt ');view.setUint32(16, 16, true);view.setUint16(20, 1, true);view.setUint16(22, 1, true);view.setUint32(24, buffer.sampleRate, true);view.setUint32(28, buffer.sampleRate * 2, true);view.setUint16(32, 2, true);view.setUint16(34, 16, true);write(36, 'data');view.setUint32(40, count * 2, true);
    const data = Array.from({ length: channels }, (_, i) => buffer.getChannelData(i));
    for (let i = 0; i < count; i++) { let value = 0;for (let c = 0; c < channels; c++) value += data[c][i] / channels;value = Math.max(-1, Math.min(1, value));view.setInt16(44 + i * 2, value < 0 ? value * 32768 : value * 32767, true); }
    return new Blob([output], { type: 'audio/wav' });
  }

  function stopStream() {
    if (state.stream) state.stream.getTracks().forEach((track) => track.stop());
    state.stream = null;
    if (state.timer) clearInterval(state.timer);
    state.timer = null;
    state.recording = false;
    $('recording-status').hidden = true;
    $('record-button').classList.remove('recording');
    $('record-button').querySelector('span').textContent = 'Record a clip';
    $('upload-button').disabled = false;
  }

  async function toggleRecording() {
    if (state.busy) return;
    if (state.recording) { if (state.recorder && state.recorder.state !== 'inactive') state.recorder.stop();return; }
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) { message('Microphone recording needs a browser with recording support and a secure origin, such as localhost. You can upload a file instead.', 'error');return; }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      prepareOwnAudio();message('');
      state.stream = stream;
      const mimeType = ['audio/webm;codecs=opus', 'audio/mp4', 'audio/webm', 'audio/ogg;codecs=opus'].find((type) => MediaRecorder.isTypeSupported(type));
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : {});
      state.recorder = recorder;
      const chunks = [];
      recorder.addEventListener('dataavailable', (event) => { if (event.data.size) chunks.push(event.data); });
      recorder.addEventListener('stop', async () => {
        stopStream();
        let context;
        try {
          const blob = new Blob(chunks, { type: recorder.mimeType });
          const AudioContextClass = window.AudioContext || window.webkitAudioContext;
          if (!AudioContextClass) throw new Error('Your browser cannot convert this recording to WAV. Upload a WAV file instead.');
          context = new AudioContextClass();
          const decoded = await context.decodeAudioData(await blob.arrayBuffer());
          await selectFile(new File([wavBlob(decoded)], `beyondwords-recording-${Date.now()}.wav`, { type: 'audio/wav' }));
        } catch (error) { message(error.message || 'Recording could not be decoded. Try uploading a WAV file.', 'error'); }
        finally { if (context) await context.close().catch(() => {});state.recorder = null; }
      }, { once: true });
      recorder.addEventListener('error', () => { stopStream();message('The browser stopped recording unexpectedly. Try again or upload a file.', 'error'); });
      recorder.start();state.recording = true;state.recordingStarted = Date.now();
      $('recording-status').hidden = false;
      $('recording-time').textContent = '00:00';
      $('record-button').classList.add('recording');
      $('record-button').querySelector('span').textContent = 'Stop recording';
      $('upload-button').disabled = true;
      $('analyze-button').disabled = true;
      state.timer = setInterval(() => { const elapsed = Math.floor((Date.now() - state.recordingStarted) / 1000);$('recording-time').textContent = `00:${String(elapsed).padStart(2, '0')}`;if (elapsed >= 60 && recorder.state !== 'inactive') recorder.stop(); }, 200);
    } catch (error) { stopStream();message(error.name === 'NotAllowedError' ? 'Microphone access was declined. Allow access in your browser or upload an audio file.' : 'Could not start the microphone. Check browser permissions or upload a file.', 'error'); }
  }

  async function analyze() {
    if (!state.file || state.busy || state.recording) return;
    if (window.BEYONDWORDS_PREVIEW || !['http:', 'https:'].includes(window.location.protocol)) {
      message('Run the local BeyondWords app to analyze this recording. This preview keeps selected audio in your browser and does not upload it.', '');
      return;
    }
    state.busy = true;document.body.classList.add('busy');
    $('analyze-button').disabled = true;$('record-button').disabled = true;$('upload-button').disabled = true;
    $('analyze-button').querySelector('span').textContent = 'Analyzing';message('Processing your recording. The first audio-model request may take longer while local weights load.');
    const body = new FormData();body.append('file', state.file);const transcript = $('transcript').value.trim();if (transcript) body.append('transcript', transcript);
    state.request = new AbortController();
    const timeout = setTimeout(() => state.request?.abort(), 240000);
    try {
      const response = await fetch('/api/analyze', { method: 'POST', body, signal: state.request.signal });
      let result;
      try { result = await response.json(); } catch (_) { throw new Error('The server returned an unreadable response. Check that the BeyondWords backend is running.'); }
      if (!response.ok) {
        const detail = result.detail || result.error || result.message;
        throw new Error(typeof detail === 'string' ? detail : detail?.message || detail?.detail || `The request failed (${response.status}). Check your server configuration.`);
      }
      state.result = result;state.mode = 'live';
      $('walkthrough-banner').hidden = true;
      const transcriptResult = typeof result.transcript === 'string' ? { text: result.transcript, source: 'server' } : result.transcript || {};
      if (transcriptResult.text) $('transcript').value = transcriptResult.text;
      $('transcript-source').textContent = transcriptResult.source === 'manual' || transcriptResult.source === 'provided' ? 'SUPPLIED TRANSCRIPT' : 'ASSEMBLYAI TRANSCRIPT';
      const intensity = result.score_type === "intensity";
      renderPredictions(result.predictions || [], false, intensity);
      const available = (result.predictions || []).filter((prediction) => prediction.available !== false && Number.isFinite(intensity ? prediction.intensity : prediction.probability));
      const fused = available.find((prediction) => prediction.id === 'combined');
      $('result-mode').textContent = 'YOUR RECORDING / REAL REQUEST';
      const title = intensity ? 'Estimated frustration intensity' : !available.length ? 'Transcription complete. Models need setup.' : result.uncertain === true ? 'The model is uncertain. Review this clip.' : 'An analysis to inspect, not a final judgment.';
      const explanation = intensity ? 'Compare estimates on the 1–10 listener rating scale. The pilot was trained on acted English speech.' : !available.length ? 'No probabilities were invented. Add a trained model bundle to enable the three-way comparison.' : fused ? 'Compare the modalities and listen again. This estimate describes perceived expression.' : 'Some model outputs are unavailable. See the individual cards for details.';
      $('decision-summary').innerHTML = `<span class="summary-mark" aria-hidden="true">${result.uncertain ? '?' : '↗'}</span><div><strong>${escapeHTML(title)}</strong><p>${escapeHTML(explanation)}</p></div>`;
      const timings = result.timings || {};
      [['transcription', timings.transcription_ms], ['inference', timings.inference_ms], ['total', timings.total_ms]].forEach(([key, value]) => { $(`metric-${key}`).textContent = typeof value === 'number' ? value >= 1000 ? `${(value / 1000).toFixed(2)} s` : `${Math.round(value)} ms` : '—'; });
      const warnings = Array.isArray(result.warnings) ? result.warnings.filter(Boolean).join(' ') : '';
      message(warnings || (available.length ? 'Analysis complete. Export the JSON to inspect the full response.' : 'Your request completed. Model predictions will appear after you train and configure a bundle.'), available.length ? 'success' : '');
      checkHealth();
    } catch (error) {
      message(error.name === 'AbortError' ? 'The request timed out after four minutes. Check the backend and provider status, then try a shorter clip.' : error instanceof TypeError ? 'Cannot reach the backend. Start BeyondWords on localhost, then try again. The illustrative walkthrough is still available.' : error.message, 'error');
    } finally {
      clearTimeout(timeout);state.request = null;state.busy = false;document.body.classList.remove('busy');
      $('analyze-button').disabled = !state.file;$('record-button').disabled = false;$('upload-button').disabled = false;
      $('analyze-button').querySelector('span').textContent = 'Analyze my audio';
    }
  }

  async function checkHealth() {
    if (window.BEYONDWORDS_PREVIEW || !['http:', 'https:'].includes(window.location.protocol)) {
      $('connection-status').className = 'connection-status setup-trigger offline';
      $('connection-status').querySelector('span:last-child').textContent = 'Walkthrough available';
      $('setup-backend').textContent = 'Start the local server';$('setup-assemblyai').textContent = 'Not checked';$('setup-models').textContent = 'Not checked';
      return;
    }
    const controller = new AbortController();const timeout = setTimeout(() => controller.abort(), 5000);
    try {
      const response = await fetch('/api/health', { signal: controller.signal, cache: 'no-store' });
      if (!response.ok) throw new Error('Backend unavailable');
      const health = await response.json();
      const assembly = health.assemblyai_configured ?? health.assemblyai_api_key ?? health.assemblyai?.configured ?? health.transcription?.configured ?? false;
      const models = health.models_ready ?? health.artifacts_ready ?? health.ready ?? health.models?.ready ?? health.predictor?.ready ?? health.models?.available ?? false;
      $('connection-status').className = `connection-status setup-trigger ${models ? '' : 'partial'}`;
      $('connection-status').querySelector('span:last-child').textContent = models ? 'Models connected' : 'Backend connected · setup needed';
      $('setup-backend').textContent = 'Connected';
      $('setup-assemblyai').textContent = assembly ? 'Key configured' : 'Key needed, or supply transcript';
      $('setup-models').textContent = models ? 'Available' : 'Train and configure a bundle';
    } catch (_) {
      $('connection-status').className = 'connection-status setup-trigger offline';
      $('connection-status').querySelector('span:last-child').textContent = 'Walkthrough available';
      $('setup-backend').textContent = 'Start the local server';$('setup-assemblyai').textContent = 'Not checked';$('setup-models').textContent = 'Not checked';
    } finally { clearTimeout(timeout); }
  }

  function exportResult() {
    if (!state.result) { message('Run an analysis or select a walkthrough before exporting.');return; }
    const blob = new Blob([JSON.stringify(state.result, null, 2)], { type: 'application/json' }), url = URL.createObjectURL(blob), link = document.createElement('a');
    link.href = url;link.download = state.mode === 'walkthrough' ? `beyondwords-illustrative-${state.example}.json` : 'beyondwords-analysis.json';document.body.append(link);link.click();link.remove();setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  $('upload-button').addEventListener('click', () => $('audio-file').click());
  $('use-own-audio').addEventListener('click', () => $('audio-file').click());
  $('audio-file').addEventListener('change', (event) => selectFile(event.target.files[0]));
  $('record-button').addEventListener('click', toggleRecording);
  $('analyze-button').addEventListener('click', analyze);
  $('export-button').addEventListener('click', exportResult);
  $('reset-button').addEventListener('click', () => { if (state.recording) { message('Stop the recording before resetting.');return; }showWalkthrough('calm'); });
  $('hero-walkthrough').addEventListener('click', () => { showWalkthrough('calm');$('experiment').scrollIntoView({ behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' }); });
  document.querySelectorAll('.example-button').forEach((button) => button.addEventListener('click', () => showWalkthrough(button.dataset.example)));
  document.querySelectorAll('.setup-trigger').forEach((button) => button.addEventListener('click', () => { $('setup-dialog').showModal();checkHealth(); }));
  $('close-setup').addEventListener('click', () => $('setup-dialog').close());
  $('setup-dialog').addEventListener('click', (event) => { if (event.target === $('setup-dialog')) { const bounds = $('setup-dialog').getBoundingClientRect();if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) $('setup-dialog').close(); } });
  $('refresh-status').addEventListener('click', checkHealth);
  const zone = $('drop-zone');let dragDepth = 0;
  zone.addEventListener('click', () => { if (!state.busy && !state.recording) $('audio-file').click(); });
  zone.addEventListener('keydown', (event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault();if (!state.busy && !state.recording) $('audio-file').click(); } });
  zone.addEventListener('dragenter', (event) => { event.preventDefault();dragDepth++;if (!state.busy && !state.recording) $('drop-overlay').hidden = false; });
  zone.addEventListener('dragover', (event) => event.preventDefault());
  zone.addEventListener('dragleave', (event) => { event.preventDefault();if (--dragDepth <= 0) { dragDepth = 0;$('drop-overlay').hidden = true; } });
  zone.addEventListener('drop', (event) => { event.preventDefault();dragDepth = 0;$('drop-overlay').hidden = true;selectFile(event.dataTransfer.files[0]); });
  window.addEventListener('resize', () => drawWaveform(state.samples, state.example));
  window.addEventListener('pagehide', () => { if (state.recorder && state.recorder.state !== 'inactive') state.recorder.stop();stopStream();if (state.objectURL) URL.revokeObjectURL(state.objectURL);state.request?.abort(); });
  showWalkthrough('calm');checkHealth();
})();
