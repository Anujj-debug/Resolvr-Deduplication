/**
 * RESOLVR — Minimal Structured Controller
 */

let benchmarkChartInstance = null;

document.addEventListener("DOMContentLoaded", function () {
    loadDatasetSummary();
    loadBenchmarkData();
    loadWorkedExamples();
});

// Minimal Section Navigation
function switchSection(sectionId) {
    document.querySelectorAll(".nav-item").forEach(el => el.classList.remove("active"));
    document.querySelectorAll(".view-section").forEach(sec => sec.classList.remove("active"));

    // Activate nav link
    const links = document.querySelectorAll(".nav-item");
    links.forEach(l => {
        if (l.getAttribute("onclick") && l.getAttribute("onclick").includes(sectionId)) {
            l.classList.add("active");
        }
    });

    // Activate section
    const target = document.getElementById("section-" + sectionId);
    if (target) {
        target.classList.add("active");
    }
}

// 1. Fetch & Populate Dataset Overview
async function loadDatasetSummary() {
    try {
        const res = await fetch("/api/dataset/summary");
        const data = await res.json();
        if (data.status === "success") {
            document.getElementById("kpiTotalRecords").innerText = data.total_records.toLocaleString();
        }
    } catch (err) {
        console.error("Failed to load summary:", err);
    }
}

// 2. Fetch & Render Benchmarks with Chart.js
async function loadBenchmarkData() {
    try {
        const res = await fetch("/api/benchmark");
        const json = await res.json();
        if (json.status !== "success") return;

        const benchmark = json.benchmark;
        const bTable = benchmark.benchmark_table;

        // Render Table Rows
        const tbody = document.getElementById("benchmarkTableBody");
        tbody.innerHTML = "";

        const labels = [];
        const precisionData = [];
        const recallData = [];
        const f1Data = [];

        bTable.forEach(row => {
            labels.push(row["Technique"]);
            precisionData.push(row["Precision"]);
            recallData.push(row["Recall"]);
            f1Data.push(row["F1-score"]);

            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td class="fw-bold">${row["Technique"]}</td>
                <td class="text-center font-monospace">${row["Best threshold"]}</td>
                <td class="text-center font-monospace">${(row["Precision"] * 100).toFixed(0)}%</td>
                <td class="text-center font-monospace">${(row["Recall"] * 100).toFixed(0)}%</td>
                <td class="text-center"><span class="paper-tag ${row["F1-score"] >= 0.95 ? 'tag-green' : 'tag-peach'}">${row["F1-score"].toFixed(2)}</span></td>
            `;
            tbody.appendChild(tr);
        });

        // Render Clean Chart.js
        const ctx = document.getElementById("benchmarkChart").getContext("2d");
        if (benchmarkChartInstance) {
            benchmarkChartInstance.destroy();
        }
        benchmarkChartInstance = new Chart(ctx, {
            type: "bar",
            data: {
                labels: labels,
                datasets: [
                    { 
                        label: "Precision", 
                        data: precisionData, 
                        backgroundColor: "#335047",
                        borderColor: "#1a1a1a",
                        borderWidth: 1.5
                    },
                    { 
                        label: "Recall", 
                        data: recallData, 
                        backgroundColor: "#ff6b5b",
                        borderColor: "#1a1a1a",
                        borderWidth: 1.5
                    },
                    { 
                        label: "F1-Score", 
                        data: f1Data, 
                        backgroundColor: "#2e7d5a",
                        borderColor: "#1a1a1a",
                        borderWidth: 1.5
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: {
                        grid: { display: false },
                        ticks: { font: { family: "'Space Grotesk', sans-serif", weight: 'bold' }, color: '#1a1a1a' }
                    },
                    y: {
                        beginAtZero: true,
                        max: 1.05,
                        grid: { color: "#e8e4dc" },
                        ticks: { stepSize: 0.2, font: { family: "'JetBrains Mono', monospace" }, color: '#64748b' }
                    }
                },
                plugins: {
                    legend: {
                        position: "top",
                        labels: { font: { family: "'Space Grotesk', sans-serif", weight: 'bold' }, color: '#1a1a1a' }
                    }
                }
            }
        });
    } catch (err) {
        console.error("Failed to load benchmark:", err);
    }
}

// 3. Load Worked Examples / Real Pairs
async function loadWorkedExamples() {
    try {
        const res = await fetch("/api/worked_examples");
        const json = await res.json();
        if (json.status !== "success") return;

        const tbody = document.getElementById("workedExamplesBody");
        tbody.innerHTML = "";

        json.examples.forEach(ex => {
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td>
                    <div class="fw-bold">${ex.record_a.name}</div>
                    <div class="text-muted fs-8">${ex.record_a.address}, ${ex.record_a.city}</div>
                </td>
                <td>
                    <div class="fw-bold">${ex.record_b.name}</div>
                    <div class="text-muted fs-8">${ex.record_b.address}, ${ex.record_b.city}</div>
                </td>
                <td class="text-center font-monospace">${ex.levenshtein.toFixed(2)}</td>
                <td class="text-center font-monospace">${ex.jaro_winkler.toFixed(2)}</td>
                <td class="text-center font-monospace">${ex.jaccard.toFixed(2)}</td>
                <td class="text-center font-monospace fw-bold text-coral">${ex.weighted_score.toFixed(2)}</td>
            `;
            tbody.appendChild(tr);
        });
    } catch (err) {
        console.error("Failed to load cases:", err);
    }
}

// 4. Run Live Detection Pipeline
async function runDetectionPipeline() {
    const btn = document.getElementById("btnRunPipeline");
    const badge = document.getElementById("pipelineStatusBadge");
    btn.disabled = true;
    btn.innerHTML = `Processing...`;
    badge.innerHTML = `<span class="status-indicator text-coral">Running...</span>`;

    const technique = document.getElementById("pipelineTechnique").value;
    const t_high = parseFloat(document.getElementById("sliderTHigh").value);
    const t_low = parseFloat(document.getElementById("sliderTLow").value);

    const weights = {
        name: parseFloat(document.getElementById("wName").value) || 0.4,
        address: parseFloat(document.getElementById("wAddr").value) || 0.3,
        phone: parseFloat(document.getElementById("wPhone").value) || 0.2,
        city: parseFloat(document.getElementById("wCity").value) || 0.1
    };

    try {
        const res = await fetch("/api/run_pipeline", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ technique, t_high, t_low, weights })
        });
        const json = await res.json();
        if (json.status !== "success") throw new Error("Execution halted");

        document.getElementById("countMatches").innerText = json.matches_count;
        document.getElementById("countPossible").innerText = json.possible_count;
        document.getElementById("countClusters").innerText = json.clusters_count;

        badge.innerHTML = `<span class="status-indicator text-green">Completed in ${json.execution_time_seconds}s</span>`;

        // Render Matched & Possible Pairs (Clean & Spacious)
        const tbody = document.getElementById("pipelinePairsBody");
        tbody.innerHTML = "";

        const allPairs = [...json.matches, ...json.possibles];
        if (allPairs.length === 0) {
            tbody.innerHTML = `<tr><td colspan="4" class="empty-state">No candidate pairs matched current thresholds.</td></tr>`;
        } else {
            allPairs.forEach(p => {
                const tr = document.createElement("tr");
                const isMatch = p.label === "match";
                const classBadge = isMatch 
                    ? `<span class="paper-tag tag-green">MATCH</span>` 
                    : `<span class="paper-tag tag-peach">REVIEW</span>`;

                tr.innerHTML = `
                    <td>
                        <div class="fw-bold">${p.record_a.name}</div>
                        <div class="text-muted fs-8">${p.record_a.address}, ${p.record_a.city}</div>
                    </td>
                    <td>
                        <div class="fw-bold">${p.record_b.name}</div>
                        <div class="text-muted fs-8">${p.record_b.address}, ${p.record_b.city}</div>
                    </td>
                    <td class="text-center font-monospace fw-bold">${p.score.toFixed(3)}</td>
                    <td class="text-center">${classBadge}</td>
                `;
                tbody.appendChild(tr);
            });
        }

        // Render Clusters
        renderClusters(json.clusters);

    } catch (err) {
        console.error("Pipeline failure:", err);
        badge.innerHTML = `<span class="status-indicator text-coral">Error</span>`;
        alert("Pipeline error: " + err.message);
    } finally {
        btn.disabled = false;
        btn.innerHTML = `Run Deduplication`;
    }
}

// 5. Render Clusters & Golden Master Records
function renderClusters(clusters) {
    const container = document.getElementById("clustersContainer");
    if (!clusters || clusters.length === 0) {
        container.innerHTML = `<div class="empty-state">No duplicate clusters identified.</div>`;
        return;
    }

    let html = `<div class="row g-3">`;
    clusters.forEach(c => {
        const g = c.golden_record;
        html += `
            <div class="col-md-6">
                <div class="cluster-item-card">
                    <div class="d-flex justify-content-between align-items-center mb-2 pb-2 border-bottom-black">
                        <span class="paper-tag tag-purple">CLUSTER #${c.cluster_id}</span>
                        <span class="fs-8 fw-bold text-muted">${c.cluster_size} RECORDS</span>
                    </div>

                    <!-- Master Golden Record -->
                    <div class="golden-record-highlight">
                        <div class="d-flex justify-content-between mb-1">
                            <span class="paper-tag tag-peach">GOLDEN MASTER</span>
                            <small class="font-monospace text-muted">#${g.record_id}</small>
                        </div>
                        <div class="fw-bold fs-7">${g.name}</div>
                        <div class="text-muted fs-8">${g.address}, ${g.city} &bull; ${g.phone}</div>
                    </div>

                    <!-- Raw Records in Cluster -->
                    <div class="fs-8 text-muted mb-3">
                        ${c.members.map(m => `
                            <div>&bull; <span class="fw-bold">#${m.record_id}</span> ${m.name} (${m.address})</div>
                        `).join("")}
                    </div>

                    <div class="d-flex gap-2">
                        <button class="small-paper-btn w-100" onclick="handleClusterAction(${c.cluster_id}, 'approve')">
                            Link Records
                        </button>
                        <button class="small-paper-btn w-100 bg-white" onclick="handleClusterAction(${c.cluster_id}, 'reject')">
                            Separate
                        </button>
                    </div>
                </div>
            </div>
        `;
    });
    html += `</div>`;
    container.innerHTML = html;
}

// 6. Approve or Reject Cluster
async function handleClusterAction(clusterId, action) {
    try {
        await fetch("/api/cluster/action", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ cluster_id: clusterId, action })
        });
        alert(`Cluster #${clusterId} updated to: ${action.toUpperCase()}`);
    } catch (err) {
        console.error("Cluster action error:", err);
    }
}

// 7. Custom CSV Upload Handler
async function uploadCustomCsv() {
    const input = document.getElementById("customCsvInput");
    const feedback = document.getElementById("uploadFeedback");
    if (!input.files || input.files.length === 0) {
        alert("Please select a CSV file.");
        return;
    }

    const formData = new FormData();
    formData.append("file", input.files[0]);

    feedback.className = "paper-box-nested p-3 mt-3 text-center";
    feedback.innerHTML = `Uploading and processing...`;
    feedback.classList.remove("d-none");

    try {
        const res = await fetch("/api/upload", {
            method: "POST",
            body: formData
        });
        const data = await res.json();
        if (data.status === "success") {
            feedback.innerHTML = `<span class="text-green fw-bold">&check; ${data.message}</span>`;
            loadDatasetSummary();
            switchSection("pipeline");
        } else {
            feedback.innerHTML = `<span class="text-coral fw-bold">&times; ${data.message}</span>`;
        }
    } catch (err) {
        feedback.innerHTML = `<span class="text-coral fw-bold">Upload failed: ${err.message}</span>`;
    }
}
