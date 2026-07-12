const resumeInput = document.getElementById("resumeFile");
const resultsDiv = document.getElementById("results");

async function showRoadmap(track) {
    const res = await fetch("/roadmap", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ track })
    });
    const data = await res.json();
    const container = document.getElementById("roadmap-container");
    const content = document.getElementById("roadmap-content");
    if (container && content) {
        container.classList.remove("hidden");
        content.innerHTML = `
            <div class="bg-white dark:bg-slate-800 border border-sage/20 rounded-2xl p-4 space-y-4">
              <div>
                <h4 class="font-bold text-slate-900 dark:text-white">${data.title || "Roadmap"}</h4>
                <p class="text-xs text-slate-500 mt-1">Duration: ${data.duration || "N/A"}</p>
              </div>
              <div>
                <p class="font-semibold text-sm mb-2">Steps</p>
                <ol class="list-decimal ml-5 text-sm space-y-1">
                  ${data.steps ? data.steps.map(s => `<li>${s}</li>`).join("") : ""}
                </ol>
              </div>
              ${data.resources && data.resources.length ? `
              <div>
                <p class="font-semibold text-sm mb-2">📚 Recommended Resources</p>
                <ul class="ml-4 text-sm space-y-2">
                  ${data.resources.map(r => `
                    <li class="flex items-center gap-2">
                      <span class="inline-block px-2 py-0.5 text-xs font-semibold rounded-full bg-sage/10 text-sage">${r.type || 'Resource'}</span>
                      <a href="${r.url}" target="_blank" rel="noopener noreferrer" class="text-primary hover:underline">${r.name}</a>
                    </li>
                  `).join("")}
                </ul>
              </div>
              ` : ''}
            </div>
        `;
    }
}

// ==================== RADAR CHART (SVG) ====================

function renderRadarChart(dimensions) {
    const labels = ["Technical", "Projects", "Experience", "Portfolio", "Interview", "ATS"];
    const keys = ["technical", "projects", "experience", "portfolio", "interview", "ats"];
    const values = keys.map(k => (dimensions[k] || 0) / 100);

    const cx = 120, cy = 120, r = 90;
    const n = labels.length;
    const angleStep = (2 * Math.PI) / n;
    const offset = -Math.PI / 2; // start from top

    // Grid rings
    let gridLines = "";
    for (let ring = 0.25; ring <= 1; ring += 0.25) {
        let pts = [];
        for (let i = 0; i < n; i++) {
            const angle = offset + i * angleStep;
            pts.push(`${cx + r * ring * Math.cos(angle)},${cy + r * ring * Math.sin(angle)}`);
        }
        gridLines += `<polygon points="${pts.join(" ")}" fill="none" stroke="currentColor" stroke-opacity="0.1" />`;
    }

    // Axis lines
    let axisLines = "";
    for (let i = 0; i < n; i++) {
        const angle = offset + i * angleStep;
        const x2 = cx + r * Math.cos(angle);
        const y2 = cy + r * Math.sin(angle);
        axisLines += `<line x1="${cx}" y1="${cy}" x2="${x2}" y2="${y2}" stroke="currentColor" stroke-opacity="0.15" />`;
    }

    // Data polygon
    let dataPts = [];
    for (let i = 0; i < n; i++) {
        const angle = offset + i * angleStep;
        const val = Math.max(0.05, values[i]); // min 5% so empty doesn't collapse
        dataPts.push(`${cx + r * val * Math.cos(angle)},${cy + r * val * Math.sin(angle)}`);
    }

    // Labels
    let labelEls = "";
    for (let i = 0; i < n; i++) {
        const angle = offset + i * angleStep;
        const lx = cx + (r + 22) * Math.cos(angle);
        const ly = cy + (r + 22) * Math.sin(angle);
        const anchor = Math.abs(Math.cos(angle)) < 0.3 ? "middle" : Math.cos(angle) > 0 ? "start" : "end";
        const score = Math.round(values[i] * 100);
        labelEls += `<text x="${lx}" y="${ly}" text-anchor="${anchor}" dominant-baseline="middle" class="fill-current text-slate-600 dark:text-slate-400" style="font-size:10px;font-weight:600">${labels[i]} ${score}%</text>`;
    }

    return `
    <svg viewBox="0 0 240 240" class="w-full max-w-[280px] mx-auto text-slate-800 dark:text-slate-200">
        ${gridLines}
        ${axisLines}
        <polygon points="${dataPts.join(" ")}" fill="rgba(79, 70, 229, 0.2)" stroke="#4f46e5" stroke-width="2" />
        ${dataPts.map((pt) => `<circle cx="${pt.split(",")[0]}" cy="${pt.split(",")[1]}" r="3" fill="#4f46e5" />`).join("")}
        ${labelEls}
    </svg>`;
}

// ==================== DIMENSION BARS ====================

function renderDimensionBars(dimensions) {
    const items = [
        { key: "technical", label: "Technical Skills", icon: "code" },
        { key: "projects", label: "Projects", icon: "terminal" },
        { key: "experience", label: "Experience", icon: "work" },
        { key: "portfolio", label: "Portfolio", icon: "public" },
        { key: "interview", label: "Interview Ready", icon: "record_voice_over" },
        { key: "ats", label: "ATS Score", icon: "description" },
    ];

    return items.map(({ key, label, icon }) => {
        const score = dimensions[key] || 0;
        const color = score >= 70 ? "#22c55e" : score >= 40 ? "#f59e0b" : "#ef4444";
        return `
        <div class="flex items-center gap-3">
            <span class="material-symbols-outlined text-lg" style="color:${color}">${icon}</span>
            <div class="flex-1">
                <div class="flex justify-between items-center mb-1">
                    <span class="text-xs font-semibold text-slate-700 dark:text-slate-300">${label}</span>
                    <span class="text-xs font-bold" style="color:${color}">${score}%</span>
                </div>
                <div class="w-full bg-slate-200 dark:bg-slate-700 rounded-full h-2">
                    <div class="h-2 rounded-full transition-all duration-700" style="width:${score}%;background:${color}"></div>
                </div>
            </div>
        </div>`;
    }).join("");
}

// ==================== CAREER LEVEL BADGE ====================

function renderCareerLevel(careerLevel) {
    if (!careerLevel) return "";
    const levelColors = {
        "student": { bg: "#ede9fe", text: "#7c3aed", label: "Student" },
        "intern-ready": { bg: "#dbeafe", text: "#2563eb", label: "Intern Ready" },
        "junior": { bg: "#d1fae5", text: "#059669", label: "Junior" },
        "mid-senior": { bg: "#fef3c7", text: "#d97706", label: "Mid-Senior" },
    };
    const c = levelColors[careerLevel.current] || levelColors["student"];
    return `
    <div class="bg-white dark:bg-slate-800 border border-sage/20 rounded-2xl p-5">
        <div class="flex items-center justify-between mb-3">
            <h4 class="font-bold text-sm text-slate-900 dark:text-white">Career Level</h4>
            <span class="px-3 py-1 rounded-full text-xs font-bold" style="background:${c.bg};color:${c.text}">${c.label}</span>
        </div>
        <div class="space-y-2 text-xs">
            <div>
                <span class="font-semibold text-slate-600 dark:text-slate-400">Suitable for:</span>
                <span class="text-slate-800 dark:text-slate-200 ml-1">${(careerLevel.suitable_roles || []).join(", ")}</span>
            </div>
            <div>
                <span class="font-semibold text-slate-600 dark:text-slate-400">Not ready for:</span>
                <span class="text-slate-400 ml-1">${(careerLevel.not_ready_for || []).join(", ")}</span>
            </div>
            <div class="flex items-center gap-2 mt-2">
                <span class="font-semibold text-slate-600 dark:text-slate-400">Hiring probability:</span>
                <span class="font-bold text-primary">${careerLevel.hiring_probability || 0}%</span>
            </div>
        </div>
    </div>`;
}

// ==================== STAGED ROADMAP ====================

function renderStagedRoadmap(roadmapData) {
    if (!roadmapData || !roadmapData.stages || !roadmapData.stages.length) return "";

    const stagesHtml = roadmapData.stages.map(stage => {
        const itemsHtml = stage.items.map(item => {
            const typeIcons = { skill: "school", project: "rocket_launch", experience: "work", portfolio: "public", interview: "quiz" };
            const icon = typeIcons[item.type] || "check_circle";
            const stepsHtml = item.progressive_steps && item.progressive_steps.length
                ? `<div class="mt-2 ml-6 space-y-1">${item.progressive_steps.map((s, i) =>
                    `<div class="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
                        <span class="w-4 h-4 rounded-full bg-sage/10 flex items-center justify-center text-[10px] font-bold text-sage">${i + 1}</span>
                        ${s}
                    </div>`).join("")}</div>`
                : "";
            return `
            <div class="flex gap-3 py-2">
                <span class="material-symbols-outlined text-lg text-primary mt-0.5">${icon}</span>
                <div class="flex-1">
                    <p class="text-sm font-semibold text-slate-800 dark:text-slate-200">${item.action}</p>
                    <p class="text-xs text-slate-400 mt-0.5">${item.reason}</p>
                    ${stepsHtml}
                </div>
            </div>`;
        }).join("");

        return `
        <div class="bg-white dark:bg-slate-800 border border-sage/20 rounded-2xl p-5 mb-4">
            <div class="flex items-center justify-between mb-3">
                <h4 class="font-bold text-sm text-slate-900 dark:text-white flex items-center gap-2">
                    <span class="w-6 h-6 rounded-full bg-primary/10 flex items-center justify-center text-xs font-bold text-primary">${stage.priority}</span>
                    ${stage.title}
                </h4>
                <span class="text-xs text-slate-400 font-semibold">${stage.estimated_weeks}w</span>
            </div>
            <div class="divide-y divide-sage/10">${itemsHtml}</div>
        </div>`;
    }).join("");

    // Skipped skills
    const skippedHtml = roadmapData.skipped && roadmapData.skipped.length
        ? `<div class="bg-green-50 dark:bg-green-900/10 border border-green-200 dark:border-green-900/30 rounded-xl p-4 mb-4">
            <p class="text-xs font-bold text-green-700 dark:text-green-400 mb-2 flex items-center gap-1">
                <span class="material-symbols-outlined text-sm">check_circle</span>
                Skipped (Already Mastered)
            </p>
            <div class="flex flex-wrap gap-2">
                ${roadmapData.skipped.map(s =>
                    `<span class="px-2 py-1 text-xs rounded-full bg-green-100 dark:bg-green-900/20 text-green-700 dark:text-green-400 font-semibold">${s.skill}</span>`
                ).join("")}
            </div>
          </div>`
        : "";

    return `
        ${skippedHtml}
        ${stagesHtml}
        <div class="text-center text-xs text-slate-400 mt-2">
            Total estimated: ~${roadmapData.total_estimated_weeks || 0} weeks
            ${roadmapData.resources && roadmapData.resources.length
                ? ` · ${roadmapData.resources.length} curated resources`
                : ""}
        </div>`;
}

// ==================== FULL READINESS DASHBOARD ====================

function renderReadinessDashboard(readiness, personalizedRoadmap) {
    const dashboard = document.getElementById("readiness-dashboard");
    const content = document.getElementById("readiness-content");
    if (!dashboard || !content || !readiness) return;

    const dims = {};
    for (const [k, v] of Object.entries(readiness.dimensions || {})) {
        dims[k] = typeof v === "object" ? (v.score || 0) : v;
    }

    const overall = readiness.overall_score || 0;
    const overallColor = overall >= 70 ? "#22c55e" : overall >= 40 ? "#f59e0b" : "#ef4444";

    content.innerHTML = `
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
        <!-- Radar Chart + Overall Score -->
        <div class="bg-white dark:bg-slate-800 border border-sage/20 rounded-2xl p-6 flex flex-col items-center">
            <div class="relative mb-4">
                <div class="w-24 h-24 rounded-full border-4 flex items-center justify-center" style="border-color:${overallColor}">
                    <div class="text-center">
                        <span class="text-2xl font-black" style="color:${overallColor}">${overall}</span>
                        <span class="block text-[10px] text-slate-400 font-semibold">Overall</span>
                    </div>
                </div>
            </div>
            ${renderRadarChart(dims)}
        </div>

        <!-- Dimension Bars + Career Level -->
        <div class="space-y-4">
            <div class="bg-white dark:bg-slate-800 border border-sage/20 rounded-2xl p-5 space-y-3">
                <h4 class="font-bold text-sm text-slate-900 dark:text-white mb-2">Dimension Breakdown</h4>
                ${renderDimensionBars(dims)}
            </div>
            ${renderCareerLevel(readiness.career_level)}
        </div>
    </div>

    <!-- Personalized Staged Roadmap -->
    ${personalizedRoadmap ? `
    <h3 class="text-lg font-black text-slate-900 dark:text-white mb-4 flex items-center gap-2">
        <span class="material-symbols-outlined text-primary">route</span>
        Your Personalized Roadmap
    </h3>
    ${renderStagedRoadmap(personalizedRoadmap)}
    ` : ""}
    `;

    dashboard.classList.remove("hidden");
}

// ==================== RESUME UPLOAD FLOW ====================

resumeInput.addEventListener("change", async () => {
  if (!resumeInput.files.length) return;

  resultsDiv.innerHTML = "<p>Processing resume…</p>";

  const formData = new FormData();
  formData.append("resume", resumeInput.files[0]);

  try {
    // 1) Upload + parse resume
    const uploadRes = await fetch("/api/resume/upload", {
      method: "POST",
      body: formData
    });

    const uploadData = await uploadRes.json();

    if (!uploadRes.ok || !uploadData.success) {
      resultsDiv.innerHTML = `<p style="color:red">${uploadData.error || "Upload failed"}</p>`;
      return;
    }

    const resume = uploadData.parsed_resume;
    const ats = uploadData.ats_score;

    const skills = Array.isArray(resume.skills) && resume.skills.length
      ? resume.skills.join(", ")
      : "No skills detected";

    // ✅ show upload result immediately
    resultsDiv.innerHTML = `
      <h3>Resume Parsed Successfully</h3>
      <p><b>Skills:</b> ${skills}</p>
      <p><b>ATS Score:</b> ${ats.ats_score} (${ats.grade})</p>

      <h4>Top Improvements</h4>
      <ul>
        ${Array.isArray(ats.improvements) ? ats.improvements.map(i => `<li>${i}</li>`).join("") : ""}
      </ul>

      <hr/>
      <p>Finding recommended internships...</p>
    `;

    // 2) Get recommendations from DB/CSV
    const recRes = await fetch("/api/resume/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        resume_text: uploadData.full_text || uploadData.text_preview || "",
        top_n: 5,
        use_db: true
      })
    });

    const recData = await recRes.json();

    if (!recRes.ok || !recData.success) {
      resultsDiv.innerHTML += `<p style="color:red">Recommendation failed: ${recData.error || "Unknown error"}</p>`;
      return;
    }

    try {
      // 3) Call analyze to get smart roadmap + readiness based on resume
      const analyzeRes = await fetch("/api/resume/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          resume_text: uploadData.full_text || uploadData.text_preview || ""
        })
      });
      const analyzeData = await analyzeRes.json();

      // ── Render Career Readiness Dashboard ──
      if (analyzeRes.ok && analyzeData.readiness) {
        renderReadinessDashboard(analyzeData.readiness, analyzeData.personalized_roadmap);
      }

      // ── Fallback: render static roadmap if no readiness engine ──
      if (analyzeRes.ok && analyzeData.success && analyzeData.roadmap && !analyzeData.readiness) {
        const roadmap = analyzeData.roadmap;
        const container = document.getElementById("roadmap-container");
        const content = document.getElementById("roadmap-content");

        if (container && content) {
          container.classList.remove("hidden");
          content.innerHTML = `
            <div class="bg-white dark:bg-slate-800 border border-sage/20 rounded-2xl p-4 space-y-4">
              <div>
                <h4 class="font-bold text-slate-900 dark:text-white">${roadmap.title}</h4>
                <p class="text-xs text-slate-500 mt-1">Duration: ${roadmap.duration}</p>
              </div>

              <div>
                <p class="font-semibold text-sm mb-2">Steps</p>
                <ol class="list-decimal ml-5 text-sm space-y-1">
                  ${roadmap.steps && roadmap.steps.map(s => `<li>${s}</li>`).join("")}
                </ol>
              </div>
              ${roadmap.resources && roadmap.resources.length ? `
              <div>
                <p class="font-semibold text-sm mb-2">📚 Recommended Resources</p>
                <ul class="ml-4 text-sm space-y-2">
                  ${roadmap.resources.map(r => `
                    <li class="flex items-center gap-2">
                      <span class="inline-block px-2 py-0.5 text-xs font-semibold rounded-full bg-sage/10 text-sage">${r.type || 'Resource'}</span>
                      <a href="${r.url}" target="_blank" rel="noopener noreferrer" class="text-primary hover:underline">${r.name}</a>
                    </li>
                  `).join("")}
                </ul>
              </div>
              ` : ''}
            </div>
          `;
        }
      }
    } catch(e) {
      console.warn("Failed to suggest automatic roadmap", e);
    }

    // ✅ render recommended companies
    const companies = Array.isArray(recData.recommended_companies)
      ? recData.recommended_companies
      : [];

    const internships = Array.isArray(recData.recommendations)
      ? recData.recommendations
      : [];

    resultsDiv.innerHTML += `
      <h3>Recommended Companies</h3>
      ${
        companies.length
          ? `<ul>${companies.map(c => `<li><b>${c.name}</b> (${c.count})</li>`).join("")}</ul>`
          : "<p>No companies found.</p>"
      }

      <h3>Top Internship Matches</h3>
      ${
        internships.length
          ? internships.map(r => `
              <div style="border:1px solid #ddd;padding:10px;margin:10px 0;border-radius:8px;">
                <p><b>${r.internship.title}</b> - ${r.internship.company}</p>
                <p><b>Score:</b> ${Number(r.score).toFixed(3)}</p>
                <p><b>Skills Needed:</b> ${r.internship.required_skills || "N/A"}</p>
                <button onclick="showRoadmap('${String(r.internship.title).toLowerCase().includes('data') || String(r.internship.required_skills).toLowerCase().includes('python') ? 'data science' : String(r.internship.title).toLowerCase().includes('web') || String(r.internship.required_skills).toLowerCase().includes('react') ? 'web development' : 'general'}')" class="mt-2 text-xs text-primary hover:underline" style="color: #4f46e5;">
                  View Roadmap
                </button>
              </div>
            `).join("")
          : "<p>No internship recommendations.</p>"
      }

      <p style="font-size:12px;color:gray;">
        Data source: ${recData.data_source}
      </p>
    `;

  } catch (err) {
    console.error(err);
    resultsDiv.innerHTML = "<p style='color:red'>Server error</p>";
  }
});
