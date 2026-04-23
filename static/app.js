(() => {
  const msgInput    = document.getElementById('msgInput');
  const classifyBtn = document.getElementById('classifyBtn');
  const resultCard  = document.getElementById('result');
  const verdictBadge = document.getElementById('verdictBadge');
  const confBar     = document.getElementById('confBar');
  const confPct     = document.getElementById('confPct');
  const wordChips   = document.getElementById('wordChips');

  // ── Example buttons ────────────────────────────────────
  document.querySelectorAll('.example-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      msgInput.value = btn.dataset.msg;
      msgInput.focus();
    });
  });

  // ── Classify ────────────────────────────────────────────
  classifyBtn.addEventListener('click', classify);
  msgInput.addEventListener('keydown', e => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) classify();
  });

  async function classify() {
    const text = msgInput.value.trim();
    if (!text) { msgInput.focus(); return; }

    classifyBtn.classList.add('loading');
    classifyBtn.querySelector('.btn-label').textContent = 'Classifying…';

    try {
      const res = await fetch('/api/classify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text }),
      });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      renderResult(data);
    } catch (err) {
      console.error(err);
    } finally {
      classifyBtn.classList.remove('loading');
      classifyBtn.querySelector('.btn-label').textContent = 'Classify';
    }
  }

  function renderResult({ label, confidence_pct, top_words }) {
    // Card visibility & colour class
    resultCard.classList.remove('hidden', 'is-spam', 'is-ham');
    void resultCard.offsetWidth; // force reflow for re-animation
    resultCard.classList.add(label === 'spam' ? 'is-spam' : 'is-ham');

    // Verdict badge
    verdictBadge.textContent = label.toUpperCase();
    verdictBadge.className = 'verdict-badge ' + label;

    // Confidence bar (reset then animate)
    confBar.style.width = '0%';
    confBar.className = 'conf-bar ' + label;
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        confBar.style.width = confidence_pct + '%';
      });
    });
    confPct.textContent = confidence_pct + '% confidence';

    // Word chips
    wordChips.innerHTML = '';
    top_words.forEach((w, i) => {
      const chip = document.createElement('span');
      const isSpamWord = w.delta > 0;
      chip.className = 'chip ' + (isSpamWord ? 'spam-word' : 'ham-word');
      chip.textContent = w.word;
      chip.style.animationDelay = (i * 50) + 'ms';
      wordChips.appendChild(chip);
    });

    // Scroll result into view
    resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  // ── Load stats on page load ────────────────────────────
  async function loadStats() {
    try {
      const res = await fetch('/api/stats');
      const s = await res.json();

      document.getElementById('statAccuracy').textContent  = s.accuracy  + '%';
      document.getElementById('statPrecision').textContent = s.precision + '%';
      document.getElementById('statRecall').textContent    = s.recall    + '%';
      document.getElementById('statF1').textContent        = s.f1        + '%';
      document.getElementById('statVocab').textContent     = s.vocab_size.toLocaleString();

      const c = s.confusion;
      document.getElementById('cTP').textContent = c.tp;
      document.getElementById('cFN').textContent = c.fn;
      document.getElementById('cFP').textContent = c.fp;
      document.getElementById('cTN').textContent = c.tn;
    } catch (_) {}
  }

  loadStats();
})();
