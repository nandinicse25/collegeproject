/**
 * Verinews-X: AI-Powered Fake News Detection and Verification System
 * Frontend Application Controller (app.js)
 *
 * Handles:
 * - Asynchronous communication with Flask REST API (/api/predict, /api/history)
 * - Input validation & character/word telemetry
 * - Interactive sample news injection for live demonstration
 * - Dynamic SVG Trust Score circular gauge rendering
 * - Real-time probability bar adjustments & linguistic chip rendering
 * - History table updates & audit clearing
 * - Mobile responsive navigation
 */

document.addEventListener('DOMContentLoaded', () => {
    // -------------------------------------------------------------------------
    // 1. Element Selectors
    // -------------------------------------------------------------------------
    const verifierForm = document.getElementById('verifierForm');
    const newsTitleInput = document.getElementById('newsTitle');
    const newsTextInput = document.getElementById('newsText');
    const charCounter = document.getElementById('charCounter');
    const clearBtn = document.getElementById('clearBtn');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const btnSpinner = document.getElementById('btnSpinner');
    const btnIcon = document.getElementById('btnIcon');
    const btnText = document.getElementById('btnText');
    const formAlert = document.getElementById('formAlert');
    const formAlertMessage = document.getElementById('formAlertMessage');

    // Quick Test Samples
    const loadRealSampleBtn = document.getElementById('loadRealSample');
    const loadFakeSampleBtn = document.getElementById('loadFakeSample');

    // Results Display
    const resultPlaceholder = document.getElementById('resultPlaceholder');
    const resultContent = document.getElementById('resultContent');
    const verdictBadge = document.getElementById('verdictBadge');
    const verdictIcon = document.getElementById('verdictIcon');
    const verdictText = document.getElementById('verdictText');
    const resultTimestamp = document.getElementById('resultTimestamp');
    const progressRing = document.getElementById('progressRing');
    const trustScoreValue = document.getElementById('trustScoreValue');
    const verdictHeadline = document.getElementById('verdictHeadline');
    const verdictExplanation = document.getElementById('verdictExplanation');
    const probReal = document.getElementById('probReal');
    const probFake = document.getElementById('probFake');
    const probRealBar = document.getElementById('probRealBar');
    const probFakeBar = document.getElementById('probFakeBar');
    const indicatorChips = document.getElementById('indicatorChips');

    // History Table
    const historyTableBody = document.getElementById('historyTableBody');
    const refreshHistoryBtn = document.getElementById('refreshHistoryBtn');
    const clearHistoryBtn = document.getElementById('clearHistoryBtn');

    // Contact Form
    const contactForm = document.getElementById('contactForm');
    const contactAlert = document.getElementById('contactAlert');

    // Navigation Toggle (Mobile)
    const navToggle = document.getElementById('navToggle');
    const navMenu = document.getElementById('navMenu');

    // Constants for SVG Circular Gauge (radius = 56)
    const RING_RADIUS = 56;
    const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS; // ~351.86px
    if (progressRing) {
        progressRing.style.strokeDasharray = `${RING_CIRCUMFERENCE} ${RING_CIRCUMFERENCE}`;
        progressRing.style.strokeDashoffset = RING_CIRCUMFERENCE;
    }

    // -------------------------------------------------------------------------
    // 2. Sample Datasets for Live Demonstration
    // -------------------------------------------------------------------------
    const SAMPLE_REAL = {
        title: "NASA's James Webb Space Telescope Detects Carbon Compounds in Distant Exoplanet Atmosphere",
        text: "Astronomers utilizing high-precision spectrometer data from the James Webb Space Telescope have identified unambiguous chemical signatures of carbon-bearing molecules in the upper atmosphere of exoplanet K2-18b. The observations, peer-reviewed and published in the Astrophysical Journal Letters, confirm earlier spectroscopic predictions. Independent analysis teams at the European Space Agency emphasized that while methane and carbon dioxide were conclusively mapped, ongoing spectroscopy will be required to confirm trace bio-signatures."
    };

    const SAMPLE_FAKE = {
        title: "SHOCKING SECRET: Secret Global Elite Caught Hiding Miracle Plant That Cures All Diseases Overnight!",
        text: "You will not believe what Big Pharma and corrupt government officials have been secretly hiding from the public! An anonymous whistleblower has finally leaked classified military documents exposing a miraculous exotic Himalayan root that eliminates cancer, reverse aging, and destroys every known virus in under 24 hours. Greedy pharmaceutical executives are terrified of this discovery and are frantically attempting to scrub this information off the internet. Share this breaking report immediately before it gets banned forever!"
    };

    // -------------------------------------------------------------------------
    // 3. Navigation & Mobile Menu
    // -------------------------------------------------------------------------
    if (navToggle && navMenu) {
        navToggle.addEventListener('click', () => {
            navMenu.classList.toggle('active');
            const icon = navToggle.querySelector('i');
            if (navMenu.classList.contains('active')) {
                icon.classList.remove('fa-bars');
                icon.classList.add('fa-xmark');
            } else {
                icon.classList.remove('fa-xmark');
                icon.classList.add('fa-bars');
            }
        });

        // Close menu on link click
        navMenu.querySelectorAll('.nav-link').forEach(link => {
            link.addEventListener('click', () => {
                navMenu.classList.remove('active');
                const icon = navToggle.querySelector('i');
                if (icon) {
                    icon.classList.remove('fa-xmark');
                    icon.classList.add('fa-bars');
                }
            });
        });
    }

    // -------------------------------------------------------------------------
    // 4. Character & Word Counter
    // -------------------------------------------------------------------------
    function updateCounter() {
        const text = newsTextInput.value;
        const charCount = text.length;
        const words = text.trim() ? text.trim().split(/\s+/).length : 0;
        charCounter.textContent = `${charCount} characters (${words} words)`;
    }

    if (newsTextInput) {
        newsTextInput.addEventListener('input', updateCounter);
    }

    // -------------------------------------------------------------------------
    // 5. Quick Sample Buttons
    // -------------------------------------------------------------------------
    if (loadRealSampleBtn) {
        loadRealSampleBtn.addEventListener('click', () => {
            newsTitleInput.value = SAMPLE_REAL.title;
            newsTextInput.value = SAMPLE_REAL.text;
            updateCounter();
            hideAlert();
            newsTextInput.focus();
        });
    }

    if (loadFakeSampleBtn) {
        loadFakeSampleBtn.addEventListener('click', () => {
            newsTitleInput.value = SAMPLE_FAKE.title;
            newsTextInput.value = SAMPLE_FAKE.text;
            updateCounter();
            hideAlert();
            newsTextInput.focus();
        });
    }

    if (clearBtn) {
        clearBtn.addEventListener('click', () => {
            newsTitleInput.value = '';
            newsTextInput.value = '';
            updateCounter();
            hideAlert();
        });
    }

    // -------------------------------------------------------------------------
    // 6. Alert Banner Helper
    // -------------------------------------------------------------------------
    function showAlert(message, type = 'danger') {
        formAlert.className = `alert-banner alert-${type}`;
        formAlertMessage.textContent = message;
        formAlert.classList.remove('hidden');
    }

    function hideAlert() {
        formAlert.classList.add('hidden');
        formAlertMessage.textContent = '';
    }

    // -------------------------------------------------------------------------
    // 7. Circular Gauge & Results Animation
    // -------------------------------------------------------------------------
    function setGaugeProgress(percent, isReal) {
        if (!progressRing) return;
        const offset = RING_CIRCUMFERENCE - (percent / 100) * RING_CIRCUMFERENCE;
        progressRing.style.strokeDashoffset = offset;

        // Color gauge based on verdict
        if (isReal) {
            progressRing.style.stroke = 'var(--color-real)';
        } else {
            progressRing.style.stroke = 'var(--color-fake)';
        }
    }

    function animateNumber(element, target, duration = 800) {
        const start = 0;
        const startTime = performance.now();

        function update(currentTime) {
            const elapsed = currentTime - startTime;
            const progress = Math.min(elapsed / duration, 1);
            // Ease out cubic
            const easeProgress = 1 - Math.pow(1 - progress, 3);
            const current = Math.floor(start + (target - start) * easeProgress);
            element.textContent = `${current}%`;

            if (progress < 1) {
                requestAnimationFrame(update);
            } else {
                element.textContent = `${target}%`;
            }
        }

        requestAnimationFrame(update);
    }

    // -------------------------------------------------------------------------
    // 8. Render Prediction Results
    // -------------------------------------------------------------------------
    function displayResults(data) {
        resultPlaceholder.classList.add('hidden');
        resultContent.classList.remove('hidden');

        const isReal = (data.prediction || '').toUpperCase() === 'REAL';
        const trustScore = Math.round(data.trust_score || (isReal ? data.probabilities.real : (100 - data.probabilities.fake)));
        const realProb = Math.round(data.probabilities ? data.probabilities.real : (isReal ? 85 : 15));
        const fakeProb = Math.round(data.probabilities ? data.probabilities.fake : (isReal ? 15 : 85));

        // Verdict Badge
        verdictBadge.className = `result-badge ${isReal ? 'badge-real' : 'badge-fake'}`;
        verdictIcon.className = isReal ? 'fa-solid fa-shield-check' : 'fa-solid fa-triangle-exclamation';
        verdictText.textContent = isReal ? 'LIKELY CREDIBLE / REAL' : 'SUSPICIOUS / POTENTIALLY FAKE';

        // Timestamp
        resultTimestamp.textContent = data.timestamp || new Date().toLocaleTimeString();

        // Animate circular gauge
        setGaugeProgress(trustScore, isReal);
        animateNumber(trustScoreValue, trustScore);

        // Headline & Explanation
        if (isReal) {
            verdictHeadline.textContent = 'High Credibility Patterns Detected';
            verdictHeadline.style.color = '#34d399';
            verdictExplanation.textContent = data.explanation || 
                'Text demonstrates journalistic balance, objective vocabulary, verifiable references, and absence of sensationalist clickbait markers.';
        } else {
            verdictHeadline.textContent = 'High Risk of Misinformation / Fabrication';
            verdictHeadline.style.color = '#f87171';
            verdictExplanation.textContent = data.explanation || 
                'Text contains exaggerated emotional adjectives, conspiratorial syntax, unsubstantiated hyperbolic assertions, or urgency-inducing calls to action.';
        }

        // Probability Split Bar
        probReal.textContent = `${realProb}%`;
        probFake.textContent = `${fakeProb}%`;
        probRealBar.style.width = `${realProb}%`;
        probFakeBar.style.width = `${fakeProb}%`;

        // Linguistic Indicators
        indicatorChips.innerHTML = '';
        const indicators = data.indicators || (isReal 
            ? ['Objective tone', 'Attributed sources', 'Empirical context', 'Standard syntax']
            : ['Sensational modifiers', 'Urgency trigger', 'Conspiracy keywords', 'Emotional hyperbole']
        );

        indicators.forEach(indicator => {
            const chip = document.createElement('span');
            chip.className = `chip ${isReal ? 'chip-real' : 'chip-fake'}`;
            chip.textContent = indicator;
            indicatorChips.appendChild(chip);
        });

        // Smooth scroll to result card on mobile screens
        if (window.innerWidth < 992) {
            resultContent.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
    }

    // -------------------------------------------------------------------------
    // 9. API Communication: Analyze News (POST /api/predict)
    // -------------------------------------------------------------------------
    if (verifierForm) {
        verifierForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            hideAlert();

            const title = newsTitleInput.value.trim();
            const text = newsTextInput.value.trim();

            // Client-side Validation
            if (!text) {
                showAlert('Please provide news article content or headline to analyze.');
                newsTextInput.focus();
                return;
            }

            if (text.length < 25) {
                showAlert('Input is too short. Please provide at least 25 characters of news text for reliable NLP feature extraction.');
                newsTextInput.focus();
                return;
            }

            // Set Loading UI State
            analyzeBtn.disabled = true;
            btnSpinner.classList.remove('hidden');
            btnIcon.classList.add('hidden');
            btnText.textContent = 'Analyzing Patterns...';

            try {
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                        'Accept': 'application/json'
                    },
                    body: JSON.stringify({
                        title: title,
                        text: text
                    })
                });

                if (!response.ok) {
                    const errData = await response.json().catch(() => ({}));
                    throw new Error(errData.error || `Server responded with status ${response.status}`);
                }

                const data = await response.json();
                displayResults(data);

                // Refresh history table with newly logged audit entry
                fetchHistory();

            } catch (error) {
                console.error('Prediction API Error:', error);
                showAlert(
                    `Inference Notice: ${error.message}. (If backend is not yet started, run 'python app.py' to launch the Flask REST server).`
                );
            } finally {
                // Restore Button State
                analyzeBtn.disabled = false;
                btnSpinner.classList.add('hidden');
                btnIcon.classList.remove('hidden');
                btnText.textContent = 'Analyze News';
            }
        });
    }

    // -------------------------------------------------------------------------
    // 10. Audit History Operations (GET /api/history & DELETE /api/history)
    // -------------------------------------------------------------------------
    async function fetchHistory() {
        if (!historyTableBody) return;

        try {
            const response = await fetch('/api/history');
            if (!response.ok) {
                throw new Error('Could not load history');
            }

            const data = await response.json();
            renderHistoryRows(data.history || []);
        } catch (error) {
            // Graceful fallback for history display before backend database is initialized
            historyTableBody.innerHTML = `
                <tr>
                    <td colspan="6" class="text-center" style="padding: 2rem; color: var(--color-slate-400);">
                        <i class="fa-solid fa-database"></i> Database history will automatically sync once the Flask backend is live.
                    </td>
                </tr>
            `;
        }
    }

    function renderHistoryRows(items) {
        if (!items || items.length === 0) {
            historyTableBody.innerHTML = `
                <tr>
                    <td colspan="6" class="text-center" style="padding: 2rem; color: var(--color-slate-400);">
                        No verifications logged yet. Analyze an article above to populate the audit trail.
                    </td>
                </tr>
            `;
            return;
        }

        historyTableBody.innerHTML = items.map((item, index) => {
            const isReal = (item.prediction || '').toUpperCase() === 'REAL';
            const snippet = item.snippet || item.title || 'Untitled Article';
            const score = item.trust_score ? `${Math.round(item.trust_score)}%` : 'N/A';
            const dateStr = item.created_at || 'Recent';

            return `
                <tr>
                    <td>${index + 1}</td>
                    <td class="snippet-cell" title="${escapeHtml(item.text || snippet)}">
                        <strong>${escapeHtml(item.title || 'Analysis')}</strong>: ${escapeHtml(snippet)}
                    </td>
                    <td>
                        <span class="badge-status ${isReal ? 'badge-real' : 'badge-fake'}">
                            <i class="${isReal ? 'fa-solid fa-circle-check' : 'fa-solid fa-triangle-exclamation'}"></i>
                            ${isReal ? 'REAL' : 'FAKE'}
                        </span>
                    </td>
                    <td class="score-cell">${score}</td>
                    <td>${escapeHtml(dateStr)}</td>
                    <td>
                        <button 
                            type="button" 
                            class="table-btn-load" 
                            onclick="loadTextIntoVerifier(${JSON.stringify(item.text || '').replace(/"/g, '&quot;')}, ${JSON.stringify(item.title || '').replace(/"/g, '&quot;')})"
                        >
                            Inspect
                        </button>
                    </td>
                </tr>
            `;
        }).join('');
    }

    // Global helper so table button can populate the console
    window.loadTextIntoVerifier = function(text, title) {
        if (text) {
            newsTextInput.value = text;
            newsTitleInput.value = title || '';
            updateCounter();
            document.getElementById('verifier').scrollIntoView({ behavior: 'smooth' });
        }
    };

    if (refreshHistoryBtn) {
        refreshHistoryBtn.addEventListener('click', fetchHistory);
    }

    if (clearHistoryBtn) {
        clearHistoryBtn.addEventListener('click', async () => {
            if (!confirm('Are you sure you want to clear all analysis history records?')) {
                return;
            }

            try {
                const res = await fetch('/api/history', { method: 'DELETE' });
                if (res.ok) {
                    fetchHistory();
                } else {
                    alert('Failed to clear history on server.');
                }
            } catch (err) {
                console.warn('History clear error:', err);
                fetchHistory();
            }
        });
    }

    // -------------------------------------------------------------------------
    // 11. Contact Form Handler
    // -------------------------------------------------------------------------
    if (contactForm) {
        contactForm.addEventListener('submit', (e) => {
            e.preventDefault();
            const name = document.getElementById('contactName').value.trim();
            const email = document.getElementById('contactEmail').value.trim();
            const message = document.getElementById('contactMessage').value.trim();

            if (!name || !email || !message) return;

            contactAlert.className = 'alert-banner alert-success';
            contactAlert.innerHTML = `<i class="fa-solid fa-circle-check"></i> Thank you, ${escapeHtml(name)}! Your message has been received.`;
            contactAlert.classList.remove('hidden');

            contactForm.reset();
            setTimeout(() => {
                contactAlert.classList.add('hidden');
            }, 6000);
        });
    }

    // -------------------------------------------------------------------------
    // 12. Utility Functions
    // -------------------------------------------------------------------------
    function escapeHtml(str) {
        if (!str) return '';
        return str
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }

    // Initial history fetch
    fetchHistory();
});

