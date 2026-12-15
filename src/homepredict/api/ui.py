# ruff: noqa: E501
"""Executive-style Residential Real Estate Price Prediction Dashboard for HomePredict Pro."""

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>HomePredict Pro — Residential Real Estate Price Prediction Dashboard</title>
  <style>
    :root {
      --sidebar: #18181b; --sidebar-hover: #27272a; --bg: #f4f4f5; --card: #ffffff;
      --text: #18181b; --muted: #71717a; --blue: #3f3f46; --blue-dark: #27272a; --green: #10b981;
    }
    @keyframes fadeUp { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: translateY(0); } }
    @keyframes popIn { from { opacity: 0; transform: scale(0.92); } to { opacity: 1; transform: scale(1); } }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, sans-serif; }
    body { background: var(--bg); color: var(--text); display: flex; min-height: 100vh; }
    .sidebar {
      width: 250px; background: var(--sidebar); color: #fff; padding: 1.5rem 1rem;
      display: flex; flex-direction: column; gap: 0.75rem; flex-shrink: 0;
    }
    .brand { font-size: 1.2rem; font-weight: 700; padding-bottom: 0.8rem; border-bottom: 1px solid #2b456b; }
    .side-title { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; margin-top: 0.6rem; }
    .nav-btn, .preset-btn {
      width: 100%; text-align: left; padding: 0.65rem 0.85rem; border-radius: 8px;
      border: 1px solid #2b456b; background: transparent; color: #e2e8f0; cursor: pointer; font-size: 0.86rem;
      transition: all 0.15s ease;
    }
    .nav-btn.active, .nav-btn:hover, .preset-btn:hover { background: var(--sidebar-hover); color: #fff; border-color: #38bdf8; }
    .main { flex: 1; padding: 1.4rem 1.8rem; overflow-y: auto; }
    .topbar { text-align: center; margin-bottom: 1.25rem; }
    .topbar h1 { color: var(--blue); font-size: 1.6rem; font-weight: 700; }
    .topbar p { color: var(--muted); font-size: 0.85rem; margin-top: 0.2rem; }
    .kpi-row { display: grid; grid-template-columns: repeat(5, 1fr); gap: 1rem; margin-bottom: 1.25rem; }
    @media (max-width: 1050px) { .kpi-row { grid-template-columns: repeat(2, 1fr); } }
    .kpi {
      background: var(--card); border-radius: 12px; padding: 1rem; text-align: center;
      box-shadow: 0 2px 10px rgba(24, 24, 27, 0.06); animation: fadeUp 0.4s ease both;
      transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .kpi:hover { transform: translateY(-3px); box-shadow: 0 8px 20px rgba(24, 24, 27, 0.1); }
    .kpi .label { font-size: 0.78rem; color: var(--muted); margin-bottom: 0.35rem; }
    .kpi .val { font-size: 1.45rem; font-weight: 700; color: var(--text); }
    .grid-2x2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 1.2rem; }
    @media (max-width: 900px) { .grid-2x2 { grid-template-columns: 1fr; } }
    .card {
      background: var(--card); border-radius: 12px; padding: 1.3rem;
      box-shadow: 0 2px 10px rgba(24, 24, 27, 0.06); animation: fadeUp 0.5s ease both;
      transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .card:hover { box-shadow: 0 8px 24px rgba(24, 24, 27, 0.09); }
    .card h3 { font-size: 1rem; color: var(--text); margin-bottom: 0.9rem; text-align: center; }
    .bar-row { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.55rem; font-size: 0.82rem; }
    .bar-label { width: 155px; text-align: right; color: var(--muted); }
    .bar-track { flex: 1; background: #f1f5f9; border-radius: 4px; height: 20px; overflow: hidden; }
    .bar-fill { background: var(--blue); height: 100%; border-radius: 4px; }
    .bar-val { width: 70px; font-weight: 600; }
    .form-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; }
    @media (max-width: 900px) { .form-grid { grid-template-columns: repeat(2, 1fr); } }
    label { display: block; font-size: 0.72rem; color: var(--muted); margin-bottom: 0.2rem; font-weight: 600; }
    input, select { width: 100%; padding: 0.45rem 0.55rem; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 0.84rem; background: #f8fafc; }
    .submit-btn {
      margin-top: 1.1rem; width: 100%; padding: 0.75rem; background: var(--blue); color: #fff;
      border: none; border-radius: 8px; font-weight: 700; font-size: 0.95rem; cursor: pointer;
    }
    .submit-btn:hover { background: var(--blue-dark); }
    .modal-backdrop {
      display: none; position: fixed; inset: 0; background: rgba(15, 23, 42, 0.6);
      backdrop-filter: blur(4px); align-items: center; justify-content: center; z-index: 1000;
    }
    .modal-backdrop.show { display: flex; }
    .modal-card {
      background: #fff; border-radius: 16px; padding: 2rem; max-width: 430px; width: 90%;
      text-align: center; box-shadow: 0 24px 48px rgba(24, 24, 27, 0.28); animation: popIn 0.25s ease;
    }
    .modal-price { font-size: 2.4rem; font-weight: 800; color: var(--green); margin: 0.75rem 0; }
    .modal-close {
      margin-top: 1.25rem; padding: 0.65rem 1.75rem; border: none; border-radius: 8px;
      background: var(--sidebar); color: #fff; font-weight: 600; cursor: pointer;
    }
  </style>
</head>
<body>
  <aside class="sidebar">
    <div class="brand">🏠 HomePredict Pro</div>
    <div class="side-title">Navigation</div>
    <button class="nav-btn active" onclick="window.scrollTo(0,0)">Overview</button>
    <button class="nav-btn" onclick="document.getElementById('predictor').scrollIntoView({behavior:'smooth'})">Live Predictor</button>
    <button class="nav-btn" onclick="window.open('/docs','_blank')">Swagger API Docs</button>
    <button class="nav-btn" onclick="window.open('/metrics','_blank')">API Metrics</button>

    <div class="side-title">Quick Fill Presets</div>
    <button class="preset-btn" onclick="applyPreset('starter')">🏡 Starter Home (1,100 sq ft)</button>
    <button class="preset-btn" onclick="applyPreset('family')">🏠 Family Home (1,710 sq ft)</button>
    <button class="preset-btn" onclick="applyPreset('luxury')">🏰 Luxury Home (2,850 sq ft)</button>

    <div class="side-title">Display Currency</div>
    <select id="currencySelect" onchange="updateModalCurrency()" style="background:#27272a;color:#fff;border:1px solid #3f3f46;">
      <option value="USD" selected>🇺🇸 USD ($)</option>
      <option value="INR">🇮🇳 INR (₹)</option>
    </select>
  </aside>
  <main class="main">
    <div class="topbar">
      <h1>Residential Real Estate Price Prediction Dashboard</h1>
      <p>HomePredict Pro • Real Ames Housing Model • Polynomial_Deg2_Ridge (v1.0.0)</p>
    </div>

    <div class="kpi-row">
      <div class="kpi"><div class="label">Dataset Properties</div><div class="val">1,460</div></div>
      <div class="kpi"><div class="label">Holdout Test R²</div><div class="val">0.8599</div></div>
      <div class="kpi"><div class="label">Holdout Test RMSE</div><div class="val" data-usd="32782">$32,782</div></div>
      <div class="kpi"><div class="label">Holdout Test MAE</div><div class="val" data-usd="19000">$19,000</div></div>
      <div class="kpi"><div class="label">5-Fold CV R²</div><div class="val">0.8393</div></div>
    </div>

    <div class="grid-2x2">
      <div class="card">
        <h3>Model Performance Comparison (Test R²)</h3>
        <div class="bar-row"><span class="bar-label">Polynomial_Deg2_Ridge</span><div class="bar-track"><div class="bar-fill" style="width:86%"></div></div><span class="bar-val">0.8599</span></div>
        <div class="bar-row"><span class="bar-label">MLR Baseline (16 feat)</span><div class="bar-track"><div class="bar-fill" style="width:85.9%"></div></div><span class="bar-val">0.8591</span></div>
        <div class="bar-row"><span class="bar-label">SLR (GrLivArea only)</span><div class="bar-track"><div class="bar-fill" style="width:55.4%"></div></div><span class="bar-val">0.5543</span></div>
      </div>

      <div class="card">
        <h3>5-Fold CV RMSE Comparison</h3>
        <div class="bar-row"><span class="bar-label">Polynomial_Deg2_Ridge</span><div class="bar-track"><div class="bar-fill" style="width:55%"></div></div><span class="bar-val" data-usd="30787">$30,787</span></div>
        <div class="bar-row"><span class="bar-label">ElasticNet Tuned</span><div class="bar-track"><div class="bar-fill" style="width:57%"></div></div><span class="bar-val" data-usd="31709">$31,709</span></div>
        <div class="bar-row"><span class="bar-label">Lasso Tuned</span><div class="bar-track"><div class="bar-fill" style="width:57%"></div></div><span class="bar-val" data-usd="31724">$31,724</span></div>
        <div class="bar-row"><span class="bar-label">MLR Baseline</span><div class="bar-track"><div class="bar-fill" style="width:61%"></div></div><span class="bar-val" data-usd="33972">$33,972</span></div>
        <div class="bar-row"><span class="bar-label">SLR Baseline</span><div class="bar-track"><div class="bar-fill" style="width:100%"></div></div><span class="bar-val" data-usd="55581">$55,581</span></div>
      </div>

      <div class="card" id="predictor" style="grid-column: span 2;">
        <h3>Live Property SalePrice Predictor (Use Sidebar Presets to Auto-Fill)</h3>
        <form id="predictForm">
          <div class="form-grid">
            <div><label>GrLivArea (sq ft)</label><input type="number" name="GrLivArea" value="1710" required /></div>
            <div><label>LotArea (sq ft)</label><input type="number" name="LotArea" value="8450" required /></div>
            <div><label>OverallQual (1-10)</label><input type="number" name="OverallQual" min="1" max="10" value="7" required /></div>
            <div><label>OverallCond (1-10)</label><input type="number" name="OverallCond" min="1" max="10" value="5" required /></div>
            <div><label>YearBuilt</label><input type="number" name="YearBuilt" value="2003" required /></div>
            <div><label>YearRemodAdd</label><input type="number" name="YearRemodAdd" value="2003" required /></div>
            <div><label>TotalBsmtSF</label><input type="number" name="TotalBsmtSF" value="856" required /></div>
            <div><label>GarageCars</label><input type="number" name="GarageCars" value="2" required /></div>
            <div><label>FullBath</label><input type="number" name="FullBath" value="2" required /></div>
            <div><label>TotRmsAbvGrd</label><input type="number" name="TotRmsAbvGrd" value="8" required /></div>
            <div><label>YrSold</label><input type="number" name="YrSold" value="2008" required /></div>
            <div><label>HalfBath</label><input type="number" name="HalfBath" value="1" required /></div>
            <div><label>BsmtFullBath</label><input type="number" name="BsmtFullBath" value="1" required /></div>
            <div><label>BsmtHalfBath</label><input type="number" name="BsmtHalfBath" value="0" required /></div>
            <div><label>Neighborhood</label><select name="Neighborhood"><option value="CollgCr" selected>CollgCr</option><option value="NAmes">NAmes</option><option value="OldTown">OldTown</option><option value="Edwards">Edwards</option><option value="Somerst">Somerst</option><option value="NridgHt">NridgHt</option><option value="NoRidge">NoRidge</option><option value="Gilbert">Gilbert</option><option value="Sawyer">Sawyer</option></select></div>
            <div><label>HouseStyle</label><select name="HouseStyle"><option value="1Story">1Story</option><option value="2Story" selected>2Story</option><option value="1.5Fin">1.5Fin</option><option value="SLvl">SLvl</option><option value="SFoyer">SFoyer</option></select></div>
            <div><label>KitchenQual</label><select name="KitchenQual"><option value="Ex">Ex</option><option value="Gd" selected>Gd</option><option value="TA">TA</option><option value="Fa">Fa</option></select></div>
            <div><label>ExterQual</label><select name="ExterQual"><option value="Ex">Ex</option><option value="Gd" selected>Gd</option><option value="TA">TA</option><option value="Fa">Fa</option></select></div>
            <div><label>Foundation</label><select name="Foundation"><option value="PConc" selected>PConc</option><option value="CBlock">CBlock</option><option value="BrkTil">BrkTil</option><option value="Slab">Slab</option></select></div>
            <div><label>MSZoning</label><select name="MSZoning"><option value="RL" selected>RL</option><option value="RM">RM</option><option value="FV">FV</option><option value="RH">RH</option></select></div>
          </div>
          <button type="submit" class="submit-btn">Predict Sale Price</button>
        </form>
      </div>
    </div>
  </main>

  <div id="resultModal" class="modal-backdrop" onclick="if(event.target===this)this.classList.remove('show')">
    <div class="modal-card">
      <div style="font-size:0.85rem;color:#64748b;font-weight:600;">ESTIMATED PROPERTY VALUE</div>
      <div id="modalPrice" class="modal-price">$—</div>
      <div id="modalMeta" style="font-size:0.8rem;color:#475569;line-height:1.5;"></div>
      <button class="modal-close" onclick="document.getElementById('resultModal').classList.remove('show')">Close</button>
    </div>
  </div>

  <script>
    const PRESETS = {
      starter: { GrLivArea: 1100, LotArea: 6000, OverallQual: 5, OverallCond: 6, YearBuilt: 1965, YearRemodAdd: 1995, TotalBsmtSF: 800, GarageCars: 1, FullBath: 1, TotRmsAbvGrd: 5, YrSold: 2009, HalfBath: 0, BsmtFullBath: 0, BsmtHalfBath: 0, Neighborhood: 'NAmes', HouseStyle: '1Story', KitchenQual: 'TA', ExterQual: 'TA', Foundation: 'CBlock', MSZoning: 'RL' },
      family: { GrLivArea: 1710, LotArea: 8450, OverallQual: 7, OverallCond: 5, YearBuilt: 2003, YearRemodAdd: 2003, TotalBsmtSF: 856, GarageCars: 2, FullBath: 2, TotRmsAbvGrd: 8, YrSold: 2008, HalfBath: 1, BsmtFullBath: 1, BsmtHalfBath: 0, Neighborhood: 'CollgCr', HouseStyle: '2Story', KitchenQual: 'Gd', ExterQual: 'Gd', Foundation: 'PConc', MSZoning: 'RL' },
      luxury: { GrLivArea: 2850, LotArea: 14500, OverallQual: 9, OverallCond: 5, YearBuilt: 2008, YearRemodAdd: 2009, TotalBsmtSF: 1650, GarageCars: 3, FullBath: 3, TotRmsAbvGrd: 10, YrSold: 2010, HalfBath: 1, BsmtFullBath: 1, BsmtHalfBath: 0, Neighborhood: 'NridgHt', HouseStyle: '2Story', KitchenQual: 'Ex', ExterQual: 'Ex', Foundation: 'PConc', MSZoning: 'RL' }
    };
    function applyPreset(key) {
      const form = document.getElementById('predictForm');
      Object.entries(PRESETS[key]).forEach(([k, v]) => { if (form.elements[k]) form.elements[k].value = v; });
      document.getElementById('predictor').scrollIntoView({ behavior: 'smooth' });
    }
    let lastUsdPrice = null;
    const USD_TO_INR = 84.0;
    function formatPrice(usd) {
      const cur = document.getElementById('currencySelect').value;
      if (cur === 'INR') {
        const inr = usd * USD_TO_INR;
        const lakhs = (inr / 100000).toFixed(2);
        return '₹' + Math.round(inr).toLocaleString('en-IN') + ` (${lakhs} L)`;
      }
      return '$' + Number(usd).toLocaleString('en-US', { minimumFractionDigits: 2 });
    }
    function updateModalCurrency() {
      const cur = document.getElementById('currencySelect').value;
      document.querySelectorAll('[data-usd]').forEach((el) => {
        const usd = Number(el.getAttribute('data-usd'));
        el.textContent = cur === 'INR' ? '₹' + (usd * USD_TO_INR / 100000).toFixed(1) + 'L' : '$' + usd.toLocaleString('en-US');
      });
      if (lastUsdPrice !== null) {
        document.getElementById('modalPrice').textContent = formatPrice(lastUsdPrice);
      }
    }
    document.getElementById('predictForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const fd = new FormData(e.target);
      const payload = {};
      for (const [k, v] of fd.entries()) { payload[k] = isNaN(v) || v === '' ? v : Number(v); }
      const res = await fetch('/api/v1/predict', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
      });
      const data = await res.json();
      if (!res.ok) { alert('Error: ' + JSON.stringify(data.detail || data)); return; }
      lastUsdPrice = Number(data.predicted_sale_price);
      document.getElementById('modalPrice').textContent = formatPrice(lastUsdPrice);
      document.getElementById('modalMeta').innerHTML = `<b>Model:</b> ${data.model_name} v${data.model_version}<br/><b>ID:</b> ${data.prediction_id}`;
      document.getElementById('resultModal').classList.add('show');
    });
  </script>
</body>
</html>
"""
