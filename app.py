import heapq
from flask import Flask, request, jsonify, render_template_string
import numpy as np
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# ==============================================================================
# 1. BASE DE CONOCIMIENTO CLÍNICO (TRIAGE MANCHESTER + RANGOS FISIOLÓGICOS)
# ==============================================================================
BASE_CONOCIMIENTO_CLINICO = {
    "Paro cardiorrespiratorio / Choque severo": (5, "Sala de Reanimación (Choque)", 30, 220, 50, 96),
    "Dolor torácico agudo / Sospecha de infarto": (15, "Unidad Coronaria / Urgencias", 45, 190, 75, 100),
    "Dificultad respiratoria grave / Crisis asmática": (22, "Terapia Respiratoria Urgente", 60, 180, 65, 94),
    "Traumatismo craneoencefálico / Fractura expuesta": (32, "Traumatología y Cirugía", 50, 170, 80, 100),
    "Fiebre alta persistente con deshidratación": (50, "Observación Medicina Interna", 65, 160, 88, 100),
    "Dolor abdominal moderado / Cólico renal": (65, "Consulta Urgencias Adultos", 55, 140, 90, 100),
    "Herida superficial / Contusión leve": (85, "Curaciones y Consulta Rápida", 55, 120, 93, 100),
}

# ==============================================================================
# 2. MÓDULO DE APRENDIZAJE AUTOMÁTICO (RANDOM FOREST CLASSIFIER)
# ==============================================================================
class ModuloAprendizajeAutomaticoClinico:
    def __init__(self):
        X_train = np.array([
            [74, 138, 86, 39.2],
            [68, 128, 88, 38.8],
            [81, 44,  85, 35.4],
            [59, 132, 89, 39.0],
            [45, 142, 87, 38.5],
            [72, 118, 90, 38.6],
            [34, 96,  95, 37.8],
            [28, 82,  98, 36.8],
            [41, 78,  97, 36.6],
            [22, 74,  99, 36.5],
            [50, 85,  96, 37.0],
            [31, 88,  97, 37.2],
        ])
        y_train = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0])

        self.modelo = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)
        self.modelo.fit(X_train, y_train)
        self.importancias = {
            "spo2": round(float(self.modelo.feature_importances_[2]) * 100, 1),
            "fc": round(float(self.modelo.feature_importances_[1]) * 100, 1),
            "edad": round(float(self.modelo.feature_importances_[0]) * 100, 1),
            "temp": round(float(self.modelo.feature_importances_[3]) * 100, 1),
        }

    def predecir_deterioro(self, edad, fc, spo2, temp):
        entrada = np.array([[edad, fc, spo2, temp]])
        prob = float(self.modelo.predict_proba(entrada)[0][1])
        porcentaje = round(prob * 100)
        penalizacion_h = round(prob * 18.0, 1)
        return porcentaje, penalizacion_h


ml_clinico = ModuloAprendizajeAutomaticoClinico()

# ==============================================================================
# 3. NODO Y MOTOR BEST-FIRST SEARCH (MIN-HEAP)
# ==============================================================================
class NodoPacienteUrgencias:
    def __init__(self, folio, nombre, edad, motivo, fc, spo2, temp, min_espera=0, usar_ml=True):
        self.folio = folio
        self.nombre = nombre
        self.edad = edad
        self.motivo = motivo
        self.fc = fc
        self.spo2 = spo2
        self.temp = temp
        self.min_espera = min_espera
        self.usar_ml = usar_ml
        self.base_score, self.area_destino, _, _, _, _ = BASE_CONOCIMIENTO_CLINICO[motivo]
        self.h_score = 0.0
        self.h_sin_ml = 0.0
        self.porc_ml = 0
        self.nivel_txt = ""
        self.color_tag = ""
        self.desglose = ""
        self.recalcular()

    def recalcular(self):
        pen_spo2 = max(0, (94 - self.spo2) * 1.5) if self.spo2 < 94 else 0.0
        pen_fc = 8.0 if (self.fc > 120 or self.fc < 50) else 0.0
        pen_edad = 6.0 if (self.edad >= 65 or self.edad <= 3) else 0.0
        pen_tiempo = round(self.min_espera * 0.25, 1)

        self.porc_ml, pen_ml = ml_clinico.predecir_deterioro(self.edad, self.fc, self.spo2, self.temp)
        self.h_sin_ml = max(1.0, round(self.base_score - pen_spo2 - pen_fc - pen_edad - pen_tiempo, 1))
        pen_aplicada = pen_ml if self.usar_ml else 0.0
        self.h_score = max(1.0, round(self.h_sin_ml - pen_aplicada, 1))

        if self.h_score <= 15:
            self.nivel_txt = "ROJO (Inmediato)"
            self.color_tag = "rojo"
        elif self.h_score <= 35:
            self.nivel_txt = "NARANJA (Muy Urgente)"
            self.color_tag = "naranja"
        elif self.h_score <= 60:
            self.nivel_txt = "AMARILLO (Urgente)"
            self.color_tag = "amarillo"
        else:
            self.nivel_txt = "VERDE (Estable)"
            self.color_tag = "verde"

        rf_txt = f"RandomForest({self.porc_ml}%):-{pen_aplicada}" if self.usar_ml else "RandomForest: APAGADO"
        self.desglose = f"Base:{self.base_score} | SpO2:-{round(pen_spo2,1)} | FC:-{pen_fc} | Edad:-{pen_edad} | {rf_txt} | Espera:-{pen_tiempo}"

    def __lt__(self, otro):
        if self.h_score == otro.h_score:
            return self.min_espera > otro.min_espera
        return self.h_score < otro.h_score

    def to_dict(self):
        return {
            "folio": self.folio,
            "nombre": self.nombre,
            "edad": self.edad,
            "motivo": self.motivo,
            "fc": self.fc,
            "spo2": self.spo2,
            "temp": self.temp,
            "h_score": self.h_score,
            "h_sin_ml": self.h_sin_ml,
            "porc_ml": self.porc_ml if self.usar_ml else "OFF",
            "porc_ml_num": self.porc_ml if self.usar_ml else 0,
            "nivel_txt": self.nivel_txt,
            "color_tag": self.color_tag,
            "area_destino": self.area_destino,
            "desglose": self.desglose,
        }


class MotorTriajeWeb:
    def __init__(self):
        self.reiniciar()

    def reiniciar(self):
        self.frontera = []
        self.atendidos = []
        self.contador = 1
        self.usar_ml = True
        self.logs = ["Guardia iniciada. Modelo Random Forest activo (100 árboles) y Best-First Search en ejecución."]
        casos = [
            ("Elena Morales", 72, "Dolor torácico agudo / Sospecha de infarto", 115, 92, 37.4, 5),
            ("Roberto Díaz", 35, "Traumatismo craneoencefálico / Fractura expuesta", 112, 95, 36.9, 10),
            ("Luis Ortega", 29, "Dolor abdominal moderado / Cólico renal", 88, 97, 37.1, 25),
            ("Ana Jiménez", 24, "Herida superficial / Contusión leve", 76, 99, 36.6, 40),
        ]
        for c in casos:
            self.ingresar(*c)

    def ingresar(self, nombre, edad, motivo, fc, spo2, temp, min_espera=0):
        nodo = NodoPacienteUrgencias(self.contador, nombre, edad, motivo, fc, spo2, temp, min_espera, self.usar_ml)
        self.contador += 1
        heapq.heappush(self.frontera, nodo)
        return nodo

    def estado(self):
        ordenados = [n.to_dict() for n in sorted(self.frontera)]
        return {
            "usar_ml": self.usar_ml,
            "cola": ordenados,
            "atendidos": [a.to_dict() for a in self.atendidos],
            "importancias": ml_clinico.importancias,
            "logs": self.logs[-5:],
        }


motor = MotorTriajeWeb()

# ==============================================================================
# 4. INTERFAZ WEB COMPLETA (HTML + CSS + JS)
# ==============================================================================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Triaje-AI Urgencias — Best-First Search + Random Forest</title>
<style>
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { margin: 0; background: #0b1120; color: #f8fafc; }
  .topbar { background: #0f172a; border-bottom: 1px solid #1e293b; padding: 14px 24px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
  .brand { font-size: 1.25rem; font-weight: 800; color: #38bdf8; }
  .subtitle { color: #94a3b8; font-size: 0.88rem; margin-left: 10px; }
  .badge { padding: 6px 14px; border-radius: 6px; font-size: 0.78rem; font-weight: 700; }
  .badge-on { background: #064e3b; color: #34d399; }
  .badge-off { background: #7f1d1d; color: #fecaca; }
  .container { max-width: 1320px; margin: 0 auto; padding: 18px; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 18px; }
  .kpi { background: #111827; border: 1px solid #1e293b; border-radius: 8px; padding: 12px 16px; border-top: 3px solid #38bdf8; }
  .kpi.red { border-top-color: #ef4444; }
  .kpi.amber { border-top-color: #f59e0b; }
  .kpi.purple { border-top-color: #a855f7; }
  .kpi.green { border-top-color: #34d399; }
  .kpi-title { font-size: 0.72rem; color: #94a3b8; font-weight: 700; text-transform: uppercase; }
  .kpi-val { font-size: 1.15rem; font-weight: 800; margin-top: 4px; }
  .main-grid { display: grid; grid-template-columns: 340px 1fr; gap: 18px; }
  @media (max-width: 920px) { .main-grid { grid-template-columns: 1fr; } }
  .card { background: #111827; border: 1px solid #1e293b; border-radius: 8px; padding: 16px; }
  .sec-title { color: #38bdf8; font-size: 0.82rem; font-weight: 800; text-transform: uppercase; margin-bottom: 10px; }
  label { display: block; font-size: 0.82rem; color: #cbd5e1; margin-top: 8px; }
  input, select { width: 100%; background: #1e293b; border: 1px solid #334155; color: #f8fafc; padding: 8px 10px; border-radius: 6px; margin-top: 4px; font-size: 0.88rem; }
  .vital-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .btn { width: 100%; border: none; padding: 10px; border-radius: 6px; font-weight: 700; cursor: pointer; margin-top: 10px; font-size: 0.86rem; transition: 0.15s; }
  .btn:hover { opacity: 0.9; }
  .btn-blue { background: #0284c7; color: white; }
  .btn-purple { background: #7c3aed; color: white; }
  .btn-amber { background: #b45309; color: white; }
  .btn-green { background: #10b981; color: #052e16; }
  .btn-dark { background: #1e293b; color: #e2e8f0; }
  .tabs { display: flex; gap: 6px; margin-bottom: 12px; flex-wrap: wrap; }
  .tab { background: #1e293b; color: #94a3b8; border: none; padding: 9px 16px; border-radius: 6px; font-weight: 700; cursor: pointer; font-size: 0.85rem; }
  .tab.active { background: #0284c7; color: white; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th { background: #1e293b; color: #38bdf8; text-align: left; padding: 10px; }
  td { padding: 10px; border-bottom: 1px solid #1e293b; }
  tr.rojo { background: #450a0a; color: #fecaca; }
  tr.naranja { background: #451a03; color: #fde68a; }
  .inspector { margin-top: 14px; border: 1px solid #0284c7; background: #0f172a; padding: 12px; border-radius: 8px; }
  .bar-bg { background: #1e293b; height: 12px; border-radius: 6px; overflow: hidden; margin: 8px 0; }
  .bar-fill { background: #ef4444; height: 100%; transition: width 0.3s; }
  .log-box { background: #020617; color: #38bdf8; font-family: monospace; font-size: 0.82rem; padding: 10px; border-radius: 6px; margin-top: 12px; }
  .lab-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 720px) { .lab-grid { grid-template-columns: 1fr; } }
  .imp-row { margin-bottom: 12px; }
  .imp-bar { height: 16px; border-radius: 4px; margin-top: 4px; }
</style>
</head>
<body>
<div class="topbar">
  <div>
    <span class="brand">🏥 TRIAJE-AI URGENCIAS</span>
    <span class="subtitle">Producto 3: Best-First Search + Aprendizaje Automático (Random Forest)</span>
  </div>
  <div id="badge-ml" class="badge badge-on">🌲 RANDOM FOREST: ENCENDIDO</div>
</div>

<div class="container">
  <div class="kpis">
    <div class="kpi"><div class="kpi-title">Pacientes en Espera</div><div id="kpi-espera" class="kpi-val">0</div></div>
    <div class="kpi red"><div class="kpi-title">Código Rojo / Naranja</div><div id="kpi-criticos" class="kpi-val">0</div></div>
    <div class="kpi amber"><div class="kpi-title">Riesgo IA (Random Forest)</div><div id="kpi-ml" class="kpi-val">0%</div></div>
    <div class="kpi purple"><div class="kpi-title">Turno #1 Inmediato</div><div id="kpi-turno1" class="kpi-val">--</div></div>
    <div class="kpi green"><div class="kpi-title">Pacientes Atendidos</div><div id="kpi-atendidos" class="kpi-val">0</div></div>
  </div>

  <div class="main-grid">
    <div class="card">
      <div class="sec-title">1. Admisión y Signos Vitales</div>
      <label>Nombre del Paciente:</label>
      <input id="nombre" value="Carlos Mendoza">
      <label>Motivo Clínico de Consulta:</label>
      <select id="motivo" onchange="actualizarRango()">
        {% for m in motivos %}
        <option value="{{ m }}">{{ m }}</option>
        {% endfor %}
      </select>
      <div id="rango-info" style="color:#fbbf24; font-size:0.76rem; margin-top:4px;"></div>

      <div class="vital-grid">
        <div><label>Edad (años):</label><input id="edad" type="number" value="69"></div>
        <div><label>Frec. Cardíaca (lpm):</label><input id="fc" type="number" value="134"></div>
        <div><label>Saturación SpO2 (%):</label><input id="spo2" type="number" value="88"></div>
        <div><label>Temperatura (°C):</label><input id="temp" type="number" step="0.1" value="38.9"></div>
      </div>

      <button class="btn btn-blue" onclick="ingresarPaciente()">＋ Predecir con Random Forest e Ingresar</button>

      <hr style="border-color:#1e293b; margin:14px 0;">
      <div class="sec-title" style="color:#f59e0b;">2. Demostración de IA (Para Clase)</div>
      <button class="btn btn-purple" onclick="accion('/demo_sepsis')">⚡ Probar Caso Engañoso (Sepsis Oculta)</button>
      <button class="btn btn-amber" onclick="accion('/toggle_ml')">🌲 Comparar: Apagar / Encender ML</button>

      <hr style="border-color:#1e293b; margin:14px 0;">
      <div class="sec-title">3. Gestión de Sala de Choque</div>
      <button class="btn btn-green" onclick="accion('/atender')">▶ Pasar a Atención Turno #1</button>
      <div class="vital-grid">
        <button class="btn btn-dark" onclick="accion('/tiempo')">⏱ +15 min</button>
        <button class="btn btn-dark" onclick="accion('/reiniciar')">↺ Reiniciar</button>
      </div>
    </div>

    <div>
      <div class="tabs">
        <button class="tab active" onclick="verTab('tab-cola', this)">🩺 Sala de Espera (Best-First)</button>
        <button class="tab" onclick="verTab('tab-hist', this)">✅ Pacientes Atendidos</button>
        <button class="tab" onclick="verTab('tab-lab', this)">🌲 Laboratorio Visual: Random Forest</button>
      </div>

      <div id="tab-cola" class="card">
        <table>
          <thead>
            <tr>
              <th>Turno</th><th>h(n)</th><th>Paciente</th><th>Edad</th><th>Motivo Clínico</th><th>Vitales</th><th>Riesgo RF</th><th>Clasificación</th>
            </tr>
          </thead>
          <tbody id="tbody-cola"></tbody>
        </table>
      </div>

      <div id="tab-hist" class="card" style="display:none;">
        <table>
          <thead>
            <tr><th>Orden</th><th>h(n) Final</th><th>Paciente</th><th>Edad</th><th>Diagnóstico</th><th>Área Asignada</th></tr>
          </thead>
          <tbody id="tbody-hist"></tbody>
        </table>
      </div>

      <div id="tab-lab" class="card" style="display:none;">
        <div class="lab-grid">
          <div>
            <div class="sec-title">1. Peso Aprendido por Random Forest (100 Árboles)</div>
            <div id="imp-container"></div>
          </div>
          <div style="background:#0f172a; padding:14px; border-radius:8px; border:1px solid #0284c7;">
            <div class="sec-title" style="color:#34d399;">2. Simulador Interactivo en Vivo</div>
            <label>Edad: <span id="val-edad">68</span> años</label>
            <input type="range" id="sim-edad" min="18" max="90" value="68" oninput="simularML()">
            <label>Frecuencia Cardíaca: <span id="val-fc">130</span> lpm</label>
            <input type="range" id="sim-fc" min="45" max="170" value="130" oninput="simularML()">
            <label>Saturación SpO2: <span id="val-spo2">88</span>%</label>
            <input type="range" id="sim-spo2" min="75" max="100" value="88" oninput="simularML()">
            <div id="sim-res" style="background:#1e293b; color:#fbbf24; padding:10px; border-radius:6px; margin-top:12px; font-weight:700; font-size:0.86rem;"></div>
          </div>
        </div>
      </div>

      <div class="inspector">
        <div style="display:flex; justify-content:space-between; font-size:0.8rem; font-weight:700;">
          <span style="color:#38bdf8;">🌲 EVALUACIÓN EN VIVO DEL MODELO RANDOM FOREST Y HEURÍSTICA h(n)</span>
          <span id="lbl-riesgo" style="color:#ef4444;">Probabilidad Deterioro Agudo: 0%</span>
        </div>
        <div class="bar-bg"><div id="bar-fill" class="bar-fill" style="width:0%;"></div></div>
        <div id="lbl-desglose" style="font-size:0.85rem; font-weight:700;"></div>
      </div>

      <div id="log-box" class="log-box"></div>
    </div>
  </div>
</div>

<script>
const RANGOS = {{ rangos | tojson }};

function actualizarRango() {
  const m = document.getElementById('motivo').value;
  const r = RANGOS[m];
  document.getElementById('rango-info').innerText = `Rango fisiológico: FC ${r[2]}-${r[3]} lpm | SpO2 ${r[4]}-${r[5]}%`;
}

function verTab(id, btn) {
  ['tab-cola', 'tab-hist', 'tab-lab'].forEach(t => document.getElementById(t).style.display = 'none');
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  document.getElementById(id).style.display = 'block';
  btn.classList.add('active');
}

async function accion(url, body = null) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : '{}'
  });
  const data = await res.json();
  if (data.error) { alert(data.error); return; }
  if (data.mensaje) { alert(data.mensaje); }
  renderizar(data.estado);
}

function ingresarPaciente() {
  accion('/ingresar', {
    nombre: document.getElementById('nombre').value,
    motivo: document.getElementById('motivo').value,
    edad: parseInt(document.getElementById('edad').value),
    fc: parseInt(document.getElementById('fc').value),
    spo2: parseInt(document.getElementById('spo2').value),
    temp: parseFloat(document.getElementById('temp').value)
  });
}

async function simularML() {
  const edad = parseInt(document.getElementById('sim-edad').value);
  const fc = parseInt(document.getElementById('sim-fc').value);
  const spo2 = parseInt(document.getElementById('sim-spo2').value);
  document.getElementById('val-edad').innerText = edad;
  document.getElementById('val-fc').innerText = fc;
  document.getElementById('val-spo2').innerText = spo2;

  const res = await fetch('/simular_ml', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ edad, fc, spo2 })
  });
  const d = await res.json();
  document.getElementById('sim-res').innerText = `Predicción Random Forest: ${d.porc}% Riesgo | Ajuste h(n): -${d.pen} pts`;
}

function renderizar(st) {
  const badge = document.getElementById('badge-ml');
  if (st.usar_ml) {
    badge.className = 'badge badge-on';
    badge.innerText = '🌲 RANDOM FOREST: ENCENDIDO';
  } else {
    badge.className = 'badge badge-off';
    badge.innerText = '⚪ RANDOM FOREST: APAGADO (SOLO REGLAS)';
  }

  document.getElementById('kpi-espera').innerText = st.cola.length + ' pacientes';
  document.getElementById('kpi-criticos').innerText = st.cola.filter(p => p.h_score <= 35).length + ' urgentes';
  document.getElementById('kpi-atendidos').innerText = st.atendidos.length + ' ingresados';

  const tbody = document.getElementById('tbody-cola');
  tbody.innerHTML = '';
  st.cola.forEach((p, i) => {
    tbody.innerHTML += `<tr class="${p.color_tag}">
      <td><b>#${i+1}</b></td>
      <td><b>${p.h_score}</b></td>
      <td>${p.nombre}</td>
      <td>${p.edad}a</td>
      <td>${p.motivo}</td>
      <td>${p.fc} lpm | ${p.spo2}% | ${p.temp}°</td>
      <td><b>${p.porc_ml}${typeof p.porc_ml === 'number' ? '%' : ''}</b></td>
      <td><b>${p.nivel_txt}</b></td>
    </tr>`;
  });

  const thist = document.getElementById('tbody-hist');
  thist.innerHTML = '';
  st.atendidos.forEach((a, i) => {
    thist.innerHTML += `<tr><td>#${i+1}</td><td>${a.h_score} pts</td><td>${a.nombre}</td><td>${a.edad}a</td><td>${a.motivo}</td><td>${a.area_destino}</td></tr>`;
  });

  if (st.cola.length > 0) {
    const p1 = st.cola[0];
    document.getElementById('kpi-turno1').innerText = p1.nombre;
    document.getElementById('kpi-ml').innerText = st.usar_ml ? `${p1.porc_ml}% (Turno #1)` : 'Desactivado';
    document.getElementById('lbl-riesgo').innerText = st.usar_ml ? `Probabilidad Deterioro Agudo (RF): ${p1.porc_ml}%` : 'Random Forest Desactivado';
    document.getElementById('bar-fill').style.width = `${p1.porc_ml_num}%`;
    document.getElementById('lbl-desglose').innerText = `Turno #1: ${p1.nombre} → h(n) = ${p1.h_score} pts (${p1.desglose})`;
  } else {
    document.getElementById('kpi-turno1').innerText = 'Sala libre';
    document.getElementById('kpi-ml').innerText = '0%';
    document.getElementById('bar-fill').style.width = '0%';
    document.getElementById('lbl-desglose').innerText = 'Todos los pacientes han sido atendidos.';
  }

  const imp = st.importancias;
  document.getElementById('imp-container').innerHTML = `
    <div class="imp-row">Saturación SpO2 (%): <b>${imp.spo2}%</b><div class="imp-bar" style="width:${imp.spo2*2}%; background:#ef4444;"></div></div>
    <div class="imp-row">Edad (años): <b>${imp.edad}%</b><div class="imp-bar" style="width:${imp.edad*2}%; background:#a855f7;"></div></div>
    <div class="imp-row">Frec. Cardíaca (lpm): <b>${imp.fc}%</b><div class="imp-bar" style="width:${imp.fc*2}%; background:#f59e0b;"></div></div>
    <div class="imp-row">Temperatura (°C): <b>${imp.temp}%</b><div class="imp-bar" style="width:${imp.temp*2}%; background:#06b6d4;"></div></div>
  `;

  document.getElementById('log-box').innerHTML = st.logs.map(l => `[TRIAJE-ML] ${l}`).join('<br>');
}

actualizarRango();
simularML();
accion('/estado');
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(
        HTML_TEMPLATE,
        motivos=list(BASE_CONOCIMIENTO_CLINICO.keys()),
        rangos=BASE_CONOCIMIENTO_CLINICO,
    )

@app.route("/estado", methods=["POST"])
def estado():
    return jsonify({"estado": motor.estado()})

@app.route("/ingresar", methods=["POST"])
def ingresar():
    d = request.json
    nombre = str(d.get("nombre", "")).strip()
    motivo = d.get("motivo")
    if not nombre or motivo not in BASE_CONOCIMIENTO_CLINICO:
        return jsonify({"error": "Datos incompletos."})

    _, _, fc_min, fc_max, sp_min, sp_max = BASE_CONOCIMIENTO_CLINICO[motivo]
    edad, fc, spo2, temp = d.get("edad", 0), d.get("fc", 0), d.get("spo2", 0), d.get("temp", 37.0)

    if not (0 <= edad <= 115):
        return jsonify({"error": "Edad fuera de rango (0-115 años)."})
    if not (fc_min <= fc <= fc_max):
        return jsonify({"error": f"Inconsistencia clínica: FC válida de {fc_min} a {fc_max} lpm."})
    if not (sp_min <= spo2 <= sp_max):
        return jsonify({"error": f"Inconsistencia clínica: SpO2 válido de {sp_min}% a {sp_max}%."})

    nodo = motor.ingresar(nombre, edad, motivo, fc, spo2, temp, 0)
    motor.logs.append(f"Ingresado: {nodo.nombre} | h(n)={nodo.h_score} | Riesgo RandomForest={nodo.porc_ml}%")
    return jsonify({"estado": motor.estado()})

@app.route("/demo_sepsis", methods=["POST"])
def demo_sepsis():
    if not motor.usar_ml:
        motor.usar_ml = True
        for n in motor.frontera:
            n.usar_ml = True
            n.recalcular()
        heapq.heapify(motor.frontera)

    nodo = motor.ingresar("Don Héctor Ruiz (Sepsis)", 76, "Fiebre alta persistente con deshidratación", 124, 89, 39.1, 0)
    ordenados = sorted(motor.frontera)
    turno = ordenados.index(nodo) + 1
    msg = (
        f"⚡ Detección de Riesgo Oculto por Random Forest:\n\n"
        f"• Sin ML (solo reglas): h(n) = {nodo.h_sin_ml} pts\n"
        f"• Con Random Forest ({nodo.porc_ml}% riesgo): h(n) = {nodo.h_score} pts\n\n"
        f"Adelantado automáticamente al Turno #{turno}."
    )
    motor.logs.append(f"DEMO ML: {nodo.nombre} | Sin ML: {nodo.h_sin_ml} -> Con RF ({nodo.porc_ml}%): {nodo.h_score} (Turno #{turno})")
    return jsonify({"estado": motor.estado(), "mensaje": msg})

@app.route("/toggle_ml", methods=["POST"])
def toggle_ml():
    motor.usar_ml = not motor.usar_ml
    for n in motor.frontera:
        n.usar_ml = motor.usar_ml
        n.recalcular()
    heapq.heapify(motor.frontera)
    motor.logs.append("Random Forest ENCENDIDO." if motor.usar_ml else "Random Forest APAGADO (comparativa solo reglas).")
    return jsonify({"estado": motor.estado()})

@app.route("/atender", methods=["POST"])
def atender():
    if not motor.frontera:
        return jsonify({"error": "No hay pacientes en espera."})
    nodo = heapq.heappop(motor.frontera)
    motor.atendidos.append(nodo)
    motor.logs.append(f"ATENDIDO: {nodo.nombre} -> {nodo.area_destino}")
    return jsonify({"estado": motor.estado(), "mensaje": f"Paciente {nodo.nombre} ingresado a {nodo.area_destino}."})

@app.route("/tiempo", methods=["POST"])
def tiempo():
    for n in motor.frontera:
        n.min_espera += 15
        n.recalcular()
    heapq.heapify(motor.frontera)
    motor.logs.append("Simulación +15 min: puntajes h(n) recalculados.")
    return jsonify({"estado": motor.estado()})

@app.route("/reiniciar", methods=["POST"])
def reiniciar():
    motor.reiniciar()
    return jsonify({"estado": motor.estado()})

@app.route("/simular_ml", methods=["POST"])
def simular_ml():
    d = request.json
    porc, pen = ml_clinico.predecir_deterioro(d["edad"], d["fc"], d["spo2"], 38.5)
    return jsonify({"porc": porc, "pen": pen})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)