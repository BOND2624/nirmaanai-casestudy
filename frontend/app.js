const API_BASE_URL = window.API_BASE_URL || "/api";

const transcriptEl = document.getElementById("transcript");
const durationEl = document.getElementById("duration");
const scoreBtn = document.getElementById("score-btn");
const statusEl = document.getElementById("status");
const resultsEl = document.getElementById("results");
const overallScoreEl = document.getElementById("overall-score");
const wordCountEl = document.getElementById("word-count");
const sentenceCountEl = document.getElementById("sentence-count");
const wpmEl = document.getElementById("wpm");
const criteriaListEl = document.getElementById("criteria-list");

async function scoreTranscript() {
  const transcript = transcriptEl.value.trim();
  const duration = durationEl.value ? Number(durationEl.value) : undefined;

  if (!transcript) {
    statusEl.textContent = "Please paste a transcript.";
    return;
  }

  try {
    scoreBtn.disabled = true;
    statusEl.textContent = "Scoring...";

    const res = await fetch(`${API_BASE_URL}/score`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        transcript,
        duration_seconds: duration,
      }),
    });

    if (!res.ok) {
      throw new Error("Unable to score transcript. Check backend logs.");
    }

    const payload = await res.json();
    renderResults(payload);
    statusEl.textContent = "Done.";
  } catch (err) {
    console.error(err);
    statusEl.textContent = err.message ?? "Unexpected error.";
    resultsEl.classList.add("hidden");
  } finally {
    scoreBtn.disabled = false;
  }
}

function renderResults(payload) {
  resultsEl.classList.remove("hidden");
  overallScoreEl.textContent = `${payload.overall_score.toFixed(1)} / 100`;
  wordCountEl.textContent = payload.words;
  sentenceCountEl.textContent = payload.sentences;
  wpmEl.textContent = payload.estimated_wpm;

  criteriaListEl.innerHTML = "";
  payload.criteria.forEach((criterion) => {
    const card = document.createElement("article");
    card.className = "criterion-card";
    card.innerHTML = `
      <h3>${criterion.metric}</h3>
      <p><strong>Group:</strong> ${criterion.group}</p>
      <p><strong>Final:</strong> ${criterion.final_score.toFixed(2)} / ${criterion.weight}</p>
      <p><strong>Rule:</strong> ${criterion.rule_score.toFixed(2)}</p>
      <p><strong>Semantic:</strong> ${criterion.semantic_score.toFixed(2)}</p>
      <p>${criterion.feedback}</p>
    `;
    criteriaListEl.appendChild(card);
  });
}

scoreBtn.addEventListener("click", scoreTranscript);

