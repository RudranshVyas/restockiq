/* RestockIQ dashboard: SKU picker + forecast band chart + reorder card + backtest table. */

const $ = (id) => document.getElementById(id);
let chart = null;

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} -> ${r.status}`);
  return r.json();
}

async function loadSkus() {
  const { stores, items } = await getJSON("/api/skus");
  $("store").innerHTML = stores.map((s) => `<option>${s}</option>`).join("");
  $("item").innerHTML = items.map((i) => `<option>${i}</option>`).join("");
  // default to a lively series so the first paint is interesting
  if (items.includes("FOODS_3_090")) $("item").value = "FOODS_3_090";
}

function renderChart(fc) {
  const histDates = fc.history_dates || [];
  const histActual = fc.history_actual || [];
  const labels = histDates.concat(fc.dates);
  const pad = new Array(histDates.length).fill(null);

  const data = {
    labels,
    datasets: [
      {
        label: "Actual sales",
        data: histActual.concat(fc.actual),
        borderColor: "#e2e8f0",
        backgroundColor: "#e2e8f0",
        borderWidth: 1.5,
        pointRadius: 0,
        tension: 0.2,
      },
      {
        label: "P50 forecast",
        data: pad.concat(fc.p50),
        borderColor: "#34d399",
        borderWidth: 2,
        borderDash: [6, 3],
        pointRadius: 0,
        tension: 0.2,
      },
      {
        label: "P10",
        data: pad.concat(fc.p10),
        borderColor: "rgba(96,165,250,0.35)",
        borderWidth: 1,
        pointRadius: 0,
        tension: 0.2,
      },
      {
        label: "P90 (band)",
        data: pad.concat(fc.p90),
        borderColor: "rgba(96,165,250,0.35)",
        backgroundColor: "rgba(96,165,250,0.18)",
        borderWidth: 1,
        pointRadius: 0,
        tension: 0.2,
        fill: "-1", // fill down to the P10 dataset -> shaded P10-P90 band
      },
    ],
  };

  if (chart) chart.destroy();
  chart = new Chart($("chart"), {
    type: "line",
    data,
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { ticks: { color: "#94a3b8", maxTicksLimit: 12 }, grid: { color: "#1e293b" } },
        y: {
          beginAtZero: true,
          ticks: { color: "#94a3b8" },
          grid: { color: "#334155" },
          title: { display: true, text: "units/day", color: "#94a3b8" },
        },
      },
      plugins: {
        legend: {
          labels: { color: "#e2e8f0", filter: (item) => item.text !== "P10" },
        },
      },
    },
  });
}

async function refreshSeries() {
  const store = $("store").value;
  const item = $("item").value;
  if (!store || !item) return;

  const params = new URLSearchParams({
    current_inventory: $("inventory").value || "0",
    service_level: $("service").value,
    lead_time_days: $("leadtime").value || "7",
  });

  const [fc, rec] = await Promise.all([
    getJSON(`/api/forecast/${store}/${item}`),
    getJSON(`/api/recommendation/${store}/${item}?${params}`),
  ]);

  renderChart(fc);
  $("rec-qty").textContent = rec.suggested_order_qty.toFixed(1);
  $("rec-rop").textContent = rec.reorder_point.toFixed(1);
  $("rec-ss").textContent = rec.safety_stock.toFixed(1);
  $("rec-add").textContent = rec.avg_daily_demand.toFixed(2);
  $("rec-std").textContent = rec.demand_std.toFixed(2);
}

async function loadBacktest() {
  let bt;
  try {
    bt = await getJSON("/api/backtest_summary");
  } catch {
    $("backtest-meta").textContent = "Backtest results not available.";
    return;
  }
  $("backtest-meta").textContent =
    `${bt.n_series.toLocaleString()} series, ${bt.horizon_days}-day holdout (${bt.holdout}), ` +
    `lead time ${bt.lead_time_days}d, target service level ${(bt.service_level * 100).toFixed(0)}%.`;

  const p = bt.policies;
  const rows = [
    ["Naive", p.naive],
    ["Recommended (quantile)", p.recommended],
  ];
  const winner =
    p.recommended.stockout_rate_pct <= p.naive.stockout_rate_pct ? 1 : 0;
  $("backtest-table").querySelector("tbody").innerHTML = rows
    .map(
      ([name, pol], i) => `
      <tr class="${i === winner ? "winner" : ""}">
        <td>${name}</td>
        <td>${pol.stockout_rate_pct.toFixed(2)}%</td>
        <td>${pol.avg_holding_units.toFixed(1)}</td>
        <td>${pol.definition}</td>
      </tr>`
    )
    .join("");

  if (bt.top_skus) {
    $("per-sku-table").querySelector("tbody").innerHTML = bt.top_skus
      .map(
        (r) => `
        <tr>
          <td>${r.store_id}</td><td>${r.item_id}</td><td>${r.total_demand}</td>
          <td>${r.stockout_days_naive}</td><td>${r.stockout_days_recommended}</td>
          <td>${r.avg_holding_naive.toFixed(1)}</td><td>${r.avg_holding_recommended.toFixed(1)}</td>
        </tr>`
      )
      .join("");
  }
}

async function init() {
  await loadSkus();
  await refreshSeries();
  await loadBacktest();
  for (const id of ["store", "item", "inventory", "service", "leadtime"]) {
    $(id).addEventListener("change", refreshSeries);
  }
}

init().catch((e) => {
  document.querySelector("main").insertAdjacentHTML(
    "afterbegin",
    `<div class="card" style="border-color:#f87171;color:#f87171">Failed to load: ${e.message}</div>`
  );
});
