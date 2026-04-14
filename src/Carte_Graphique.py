"""
generer_carte_thermosensibilite.py
===================================
Génération de la carte interactive de thermosensibilité électrique régionale.

Usage :
    1. Renseignez les chemins vers vos fichiers CSV ci-dessous.
    2. Exécutez : python generer_carte_thermosensibilite.py
    3. Ouvrez le fichier HTML généré dans votre navigateur.

Fichiers CSV attendus :
    - beta_region.csv  : region, beta_HDD, beta_se, ci_low, ci_high, r2 ...
    - beta_periode.csv : periode, beta_HDD, beta_se, ci_low, ci_high ...
    - beta_croise.csv  : region, 2016-2019, 2020-2021, 2022-2024, Δ% 2016→2024
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import folium
import pandas as pd

# =============================================================================
# CONFIGURATION — MODIFIEZ CES CHEMINS
# =============================================================================

CHEMIN_BETA_REGION: str = "data/beta_region.csv"
CHEMIN_BETA_PERIODE: str = "data/beta_periode.csv"
CHEMIN_BETA_CROISE: str = "data/beta_croise.csv"

FICHIER_SORTIE: str = "public/figures/carte_thermosensibilite.html"

# =============================================================================
# COORDONNÉES DES 13 RÉGIONS MÉTROPOLITAINES
# =============================================================================

COORDS_REGIONS: dict[str, tuple[float, float]] = {
    "AUVERGNE-RHONE-ALPES": (45.75, 4.85),
    "BOURGOGNE-FRANCHE-COMTE": (47.28, 5.00),
    "BRETAGNE": (48.20, -2.93),
    "CENTRE-VAL DE LOIRE": (47.75, 1.67),
    "CORSE": (42.04, 9.01),
    "GRAND EST": (48.70, 6.18),
    "HAUTS-DE-FRANCE": (50.48, 2.79),
    "ILE-DE-FRANCE": (48.85, 2.35),
    "NORMANDIE": (49.18, 0.37),
    "NOUVELLE-AQUITAINE": (44.84, -0.58),
    "OCCITANIE": (43.61, 3.88),
    "PAYS DE LA LOIRE": (47.48, -0.55),
    "PROVENCE-ALPES-COTE D'AZUR": (43.93, 6.07),
}

NOMS_AFFICHAGE: dict[str, str] = {
    "AUVERGNE-RHONE-ALPES": "Auvergne-Rhône-Alpes",
    "BOURGOGNE-FRANCHE-COMTE": "Bourgogne-Franche-Comté",
    "BRETAGNE": "Bretagne",
    "CENTRE-VAL DE LOIRE": "Centre-Val de Loire",
    "CORSE": "Corse",
    "GRAND EST": "Grand Est",
    "HAUTS-DE-FRANCE": "Hauts-de-France",
    "ILE-DE-FRANCE": "Île-de-France",
    "NORMANDIE": "Normandie",
    "NOUVELLE-AQUITAINE": "Nouvelle-Aquitaine",
    "OCCITANIE": "Occitanie",
    "PAYS DE LA LOIRE": "Pays de la Loire",
    "PROVENCE-ALPES-COTE D'AZUR": "Provence-Alpes-Côte d'Azur",
}

# Rayon des cercles sur la carte (pixels)
RADIUS_MIN: int = 10
RADIUS_MAX: int = 32

# Périodes d'analyse
PERIODES_LABELS: list[str] = ["2016-2019", "2020-2021", "2022-2024"]

# =============================================================================
# PALETTE PLASMA (violet → cyan → jaune → rouge)
# =============================================================================

# Stops de la palette : (position_normalisée, (R, G, B))
_PALETTE_STOPS: list[tuple[float, tuple[int, int, int]]] = [
    (0.00, (68, 1, 84)),
    (0.25, (59, 82, 139)),
    (0.50, (33, 145, 140)),
    (0.75, (253, 231, 37)),
    (1.00, (220, 50, 32)),
]


def beta_to_color(beta: float, vmin: float, vmax: float) -> str:
    """
    Convertit une valeur de β HDD en couleur hexadécimale selon plasma.

    Parameters
    ----------
    beta : Valeur du coefficient β HDD à convertir.
    vmin : Valeur minimale de l'échelle.
    vmax : Valeur maximale de l'échelle.

    Returns
    -------
    Couleur au format hexadécimal (ex. '#3b528b').
    """
    t = (beta - vmin) / (vmax - vmin) if vmax != vmin else 0.5
    t = max(0.0, min(1.0, t))

    for i in range(len(_PALETTE_STOPS) - 1):
        t0, c0 = _PALETTE_STOPS[i]
        t1, c1 = _PALETTE_STOPS[i + 1]
        if t <= t1:
            f = (t - t0) / (t1 - t0)
            r = int(c0[0] + f * (c1[0] - c0[0]))
            g = int(c0[1] + f * (c1[1] - c0[1]))
            b = int(c0[2] + f * (c1[2] - c0[2]))
            return f"#{r:02x}{g:02x}{b:02x}"

    return "#dc3220"


# =============================================================================
# CHARGEMENT
# =============================================================================


def charger_donnees() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Charge les trois fichiers CSV nécessaires à la construction de la carte.

    Returns
    -------
    Tuple (df_region, df_periode, df_croise).

    Raises
    ------
    FileNotFoundError : Si l'un des fichiers CSV est introuvable.
    """
    fichiers = (
        CHEMIN_BETA_REGION,
        CHEMIN_BETA_PERIODE,
        CHEMIN_BETA_CROISE
    )
    for chemin in fichiers:
        if not Path(chemin).exists():
            raise FileNotFoundError(f"Fichier introuvable : {chemin}")

    df_region = pd.read_csv(CHEMIN_BETA_REGION, sep=";")
    df_periode = pd.read_csv(CHEMIN_BETA_PERIODE, sep=";")
    df_croise = pd.read_csv(CHEMIN_BETA_CROISE, sep=";")

    print(f"[OK] beta_region  : {len(df_region)} lignes")
    print(f"[OK] beta_periode : {len(df_periode)} lignes")
    print(f"[OK] beta_croise  : {len(df_croise)} lignes")

    return df_region, df_periode, df_croise


# =============================================================================
# CONSTRUCTION DE LA CARTE
# =============================================================================


def construire_carte(
    df_region: pd.DataFrame,
    df_periode: pd.DataFrame,
    df_croise: pd.DataFrame,
) -> folium.Map:
    """
    Construit la carte Folium interactive avec le panel latéral.

    Parameters
    ----------
    df_region  : DataFrame issu de beta_region.csv.
    df_periode : DataFrame issu de beta_periode.csv.
    df_croise  : DataFrame issu de beta_croise.csv.

    Returns
    -------
    Objet folium.Map prêt à être sauvegardé.
    """
    vmin = df_region["beta_HDD"].min()
    vmax = df_region["beta_HDD"].max()

    df_region = df_region.copy()
    df_region["radius"] = (
        RADIUS_MIN
        + (df_region["beta_HDD"] - vmin) / (vmax - vmin + 1e-9)
        * (RADIUS_MAX - RADIUS_MIN)
    )
    df_region["color"] = df_region["beta_HDD"].apply(
        lambda b: beta_to_color(b, vmin, vmax)
    )

    # ── Sérialisation des données pour le JS ────────────────────────────────

    data_region: dict = {}
    for _, row in df_region.iterrows():
        region = row["region"]
        coords = COORDS_REGIONS.get(region)
        if coords is None:
            warnings.warn(f"Région inconnue : '{region}' — ignorée.")
            continue
        data_region[region] = {
            "lat": coords[0],
            "lon": coords[1],
            "nom": NOMS_AFFICHAGE.get(region, region),
            "beta": round(float(row["beta_HDD"]), 2),
            "se": round(float(row.get("beta_se", 0)), 2),
            "ci_low": round(float(row.get("ci_low", 0)), 2),
            "ci_high": round(float(row.get("ci_high", 0)), 2),
            "r2": round(float(row.get("r2", 0)), 4),
            "p_value": round(float(row.get("p_value", 0)), 4),
            "n": int(row.get("n", 0)),
            "radius": round(float(row["radius"]), 1),
            "color": row["color"],
        }

    data_croise: dict = {}
    for _, row in df_croise.iterrows():
        region = row["region"]
        betas = {p: round(float(row.get(p, 0)), 2) for p in PERIODES_LABELS}
        delta = round(
            float(row.get("Delta% 2016->2024", row.get("Δ% 2016→2024", 0))), 1
        )
        data_croise[region] = {"betas": betas, "delta": delta}

    data_periode: list[dict] = []
    for _, row in df_periode.iterrows():
        data_periode.append({
            "periode": str(row["periode"]),
            "beta": round(float(row["beta_HDD"]), 2),
            "se": round(float(row.get("beta_se", 0)), 2),
            "ci_low": round(float(row.get("ci_low", 0)), 2),
            "ci_high": round(float(row.get("ci_high", 0)), 2),
            "p_value": round(float(row.get("p_value", 0)), 4),
        })

    # ── Initialisation de la carte ──────────────────────────────────────────

    carte = folium.Map(
        location=[46.8, 2.5],
        zoom_start=6,
        tiles="CartoDB positron",
    )

    # ── HTML / CSS / JS injecté ─────────────────────────────────────────────

    html_inject = f"""
    <style>
      @import url('{"https://fonts.googleapis.com/css2?"
                    "family=IBM+Plex+Mono:wght@400;500;600&"
                    "family=Outfit:wght@600;700;800&display=swap"}');
      /* ══ PALETTE CLAIRE — harmonisée OpenStreetMap ══ */
      :root {{
        --bg:         #eef2f7;
        --panel:      #ffffff;
        --panel2:     #f4f7fb;
        --border:     #dde3ee;
        --accent:     #2563eb;
        --accent2:    #0891b2;
        --accent3:    #7c3aed;
        --text:       #374151;
        --text-dim:   #9ca3af;
        --text-head:  #111827;
        --green:      #16a34a;
        --red:        #dc2626;
        --warn:       #d97706;
        --header-bg:  #1e3a5f;
        --header-top: #3b82f6;
      }}

      /* ── Panel ── */
      #ts-panel {{
        position: fixed;
        top: 0px; right: 5px;
        width: 390px;
        background: var(--panel);
        border-left: 1px solid var(--border);
        border-bottom: 1px solid var(--border);
        border-bottom-left-radius: 12px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 12px;
        color: var(--text);
        z-index: 9999;
        box-shadow: -4px 4px 24px rgba(0,0,0,.12);
        overflow: hidden;
      }}

      /* ── Header bleu marine ── */
      #ts-panel-header {{
        background: var(--header-bg);
        padding: 14px 18px 12px;
        border-bottom: 1px solid rgba(255,255,255,.1);
        position: relative;
      }}
      #ts-panel-header::before {{
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; height: 3px;
        background: linear-gradient(90deg, #3b82f6, #06b6d4, #8b5cf6);
      }}
      #ts-panel-header h2 {{
        font-family: 'Outfit', sans-serif;
        font-size: 14px; font-weight: 800;
        color: #ffffff;
        margin: 0 0 3px;
        letter-spacing: .02em;
        text-transform: uppercase;
      }}
      .subtitle {{
        margin: 0 0 8px; font-size: 11px;
        color: rgba(255,255,255,.65);
      }}
      .hdd-def {{
        margin: 0; font-size: 10px;
        color: #93c5fd;
        background: rgba(255,255,255,.08);
        border-left: 2px solid #60a5fa;
        padding: 5px 8px;
        border-radius: 0 4px 4px 0;
        line-height: 1.6;
      }}

      /* ── Sélecteur de vue ── */
      #vue-selector {{
        display: flex; gap: 6px;
        padding: 10px 14px;
        background: var(--bg);
        border-bottom: 1px solid var(--border);
      }}
      .vue-btn {{
        flex: 1; padding: 6px 4px;
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 6px;
        color: var(--text-dim);
        font-family: 'IBM Plex Mono', monospace;
        font-size: 10px; cursor: pointer;
        transition: all .2s; text-align: center;
        letter-spacing: .02em;
      }}
      .vue-btn:hover {{
        border-color: var(--accent);
        color: var(--accent);
        background: #eff6ff;
      }}
      .vue-btn.active {{
        background: var(--accent);
        border-color: var(--accent);
        color: #ffffff;
        font-weight: 600;
      }}

      /* ── Corps ── */
      #ts-body {{
        padding: 14px 16px;
        max-height: 520px;
        overflow-y: auto;
        scrollbar-width: thin;
        scrollbar-color: var(--border) transparent;
        background: var(--panel);
      }}

      /* ── Vue région ── */
      #region-hint {{
        color: var(--text-dim); font-size: 11px;
        padding: 16px 12px; text-align: center;
        border: 1px dashed var(--border);
        border-radius: 8px; line-height: 1.7;
        background: var(--panel2);
      }}
      #region-detail h3 {{
        font-family: 'Outfit', sans-serif;
        font-size: 13px; font-weight: 700;
        color: var(--text-head);
        margin: 0 0 10px;
        padding-bottom: 8px;
        border-bottom: 2px solid var(--border);
        line-height: 1.4;
      }}
      .beta-badge {{
        display: inline-flex; align-items: center; gap: 6px;
        margin: 0 0 6px; padding: 6px 14px;
        background: #f5f3ff;
        border: 1.5px solid var(--accent3);
        border-radius: 24px; color: var(--accent3);
        font-size: 15px; font-weight: 600;
      }}
      .ic-label {{
        font-size: 10px; color: var(--text-dim);
        margin-bottom: 10px;
      }}
      .stat-row {{
        display: flex; justify-content: space-between; align-items: center;
        padding: 6px 0;
        border-bottom: 1px solid var(--border);
      }}
      .stat-label {{ color: var(--text-dim); font-size: 11px; }}
      .stat-value {{
        color: var(--text-head);
        font-weight: 600;
        font-size: 12px;
      }}
      .stat-value.good {{ color: var(--green); }}
      .stat-value.warn {{ color: var(--warn); }}
      .stat-value.bad  {{ color: var(--red); }}
      .evo-section {{
        margin-top: 12px;
        background: var(--panel2);
        border: 1px solid var(--border);
        border-radius: 8px; padding: 10px 12px;
      }}
      .evo-title {{
        font-size: 10px; color: var(--text-dim);
        text-transform: uppercase; letter-spacing: .08em;
        margin-bottom: 8px; font-weight: 600;
      }}

      /* ── Titre de vue ── */
      .vue-title {{
        font-family: 'Outfit', sans-serif;
        font-size: 12px; font-weight: 700;
        color: var(--text-head); text-transform: uppercase;
        letter-spacing: .04em;
        margin-bottom: 12px; padding-bottom: 6px;
        border-bottom: 2px solid var(--border);
      }}

      /* ── Barres période ── */
      .periode-bar-wrap {{ margin: 10px 0; }}
      .periode-label {{
        display: flex; justify-content: space-between;
        font-size: 11px; margin-bottom: 4px;
      }}
      .periode-bar-bg {{
        background: var(--panel2);
        border: 1px solid var(--border);
        border-radius: 4px; height: 12px; overflow: hidden;
      }}
      .periode-bar-fill {{
        height: 100%; border-radius: 4px;
        background: linear-gradient(90deg, #0891b2, #2563eb);
        transition: width .6s ease;
      }}
      .ic-note {{ font-size: 10px; color: var(--text-dim); margin-top: 3px; }}

      /* ── Table croisée ── */
      .croise-wrapper {{
        overflow-x: auto; border-radius: 8px;
        border: 1px solid var(--border);
      }}
      table.croise-table {{
        width: 100%; border-collapse: collapse;
        font-size: 11px; min-width: 340px;
      }}
      table.croise-table th {{
        background: var(--panel2); color: var(--text-dim);
        font-weight: 600; padding: 9px 10px;
        border-bottom: 1px solid var(--border);
        text-align: right; white-space: nowrap;
        font-size: 10px; text-transform: uppercase;
        letter-spacing: .04em;
      }}
      table.croise-table th:first-child {{ text-align: left; }}
      table.croise-table td {{
        padding: 8px 10px;
        border-bottom: 1px solid var(--border);
        color: var(--text); text-align: right;
      }}
      table.croise-table td:first-child {{
        text-align: left; color: var(--text-head);
        font-weight: 500; max-width: 130px;
        white-space: nowrap; overflow: hidden;
        text-overflow: ellipsis;
      }}
      table.croise-table tr:hover td {{ background: #eff6ff; }}
      .delta-pos {{ color: var(--red); font-weight: 600; }}
      .delta-neg {{ color: var(--green); font-weight: 600; }}

      /* ── Légende ── */
      #legende {{
        position: fixed;
        bottom: 10px; left: 5px;
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 10px; padding: 12px 16px;
        z-index: 9999;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px; color: var(--text);
        min-width: 220px;
        box-shadow: 0 4px 16px rgba(0,0,0,.1);
      }}
      .leg-title {{
        font-family: 'Outfit', sans-serif;
        font-weight: 700; font-size: 11px;
        color: var(--text-head); margin-bottom: 2px;
        text-transform: uppercase; letter-spacing: .04em;
      }}
      .leg-subtitle {{
        font-size: 10px; color: var(--text-dim);
        margin-bottom: 8px; line-height: 1.5;
      }}
      #leg-gradient {{
        width: 192px; height: 12px;
        border-radius: 6px;
        background: linear-gradient(
          90deg,
          #440154,
          #3b528b,
          #21918c,
          #fde725,
          #dc3220
        );
        margin: 6px 0 4px;
        border: 1px solid var(--border);
      }}
      .leg-labels {{
        display: flex; justify-content: space-between;
        font-size: 10px; color: var(--text-dim);
      }}
      .leg-size-row {{
        display: flex; align-items: center; gap: 8px;
        margin-top: 8px; padding-top: 8px;
        border-top: 1px dashed var(--border);
        font-size: 10px; color: var(--text-dim);
      }}
      .leg-circles {{
        display: flex; align-items: flex-end; gap: 4px;
      }}
      .leg-circle {{
        border-radius: 50%;
        background: rgba(37,99,235,.2);
        border: 1.5px solid var(--accent);
        display: inline-block;
      }}

      /* ── Hint clic ── */
      #click-hint {{
        position: fixed; bottom: 28px; left: 50%;
        transform: translateX(-50%);
        background: rgba(30,58,95,.92);
        border: 1px solid rgba(255,255,255,.15);
        border-radius: 20px; padding: 7px 18px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px; color: rgba(255,255,255,.8);
        z-index: 9998; pointer-events: none;
        white-space: nowrap;
        box-shadow: 0 2px 12px rgba(0,0,0,.2);
      }}
    </style>

    <div id="ts-panel">
      <div id="ts-panel-header">
        <h2>Thermosensibilité Électrique</h2>
        <p class="subtitle">
          Impact des degrés-jours de chauffage sur la consommation régionale
        </p>
        <p class="hdd-def">
          <b>HDD (Heating Degree Days)</b> = degrés-jours de chauffage.<br>
          1 HDD = 1°C en dessous du seuil de confort (18°C).<br>
          Le <b>β HDD</b> = MW supplémentaires consommés par degré-jour.
        </p>
      </div>

      <<div id="vue-selector">
        <button class="vue-btn active"
                onclick="setVue('region', this)">Par région</button>
        <button class="vue-btn"
                onclick="setVue('periode', this)">Par période</button>
        <button class="vue-btn"
                onclick="setVue('croise', this)">Matrice</button>
      </div>

      <div id="ts-body">
        <div id="region-view">
          <div id="region-hint">
            ← Cliquez sur un cercle pour afficher le détail de la région
          </div>
          <div id="region-detail" style="display:none;"></div>
        </div>
        <div id="periode-view" style="display:none;">
          <div class="vue-title">β HDD national par période</div>
          <div id="periode-bars"></div>
        </div>
        <div id="croise-view" style="display:none;">
          <div class="vue-title">β HDD — Région × Période (MW/°C·j)</div>
          <div class="croise-wrapper">
            <div id="croise-table-wrap"></div>
          </div>
          <div style="margin-top:10px; font-size:10px;
                      color:var(--text-dim); line-height:1.7;">
            Δ% = évolution du β entre 2016-2019 et 2022-2024.<br>
            <span style="color:var(--green); font-weight:600;">
              ▼ vert
            </span> = en baisse &nbsp;|&nbsp;
            <span style="color:var(--red); font-weight:600;">
              ▲ rouge
            </span> = en hausse
          </div>
        </div>
      </div>
    </div>

    <div id="legende">
      <div class="leg-title">β HDD — Thermosensibilité</div>
      <div class="leg-subtitle">
        MW consommés par degré-jour de chauffage<br>
        <span style="color:var(--accent2);">
          ↑ haute valeur = région très sensible au froid
        </span>
      </div>
      <div id="leg-gradient"></div>
      <div class="leg-labels">
        <span>Faible<br>
          <b id="leg-min" style="color:var(--text-head);"></b> MW
        </span>
        <span style="text-align:right;">Élevée<br>
          <b id="leg-max" style="color:var(--text-head);"></b> MW
        </span>
      </div>
      <div class="leg-size-row">
        <div class="leg-circles">
          <div class="leg-circle" style="width:10px;height:10px;"></div>
          <div class="leg-circle" style="width:16px;height:16px;"></div>
          <div class="leg-circle" style="width:22px;height:22px;"></div>
        </div>
        <span>Taille du cercle ∝ valeur absolue du β</span>
      </div>
    </div>

 <div id="click-hint">Cliquez sur un cercle pour explorer une région</div>

    <script>
    const DATA_REGION  = {json.dumps(data_region, ensure_ascii=False)};
    const DATA_CROISE  = {json.dumps(data_croise, ensure_ascii=False)};
    const DATA_PERIODE = {json.dumps(data_periode, ensure_ascii=False)};
    const PERIODES     = {json.dumps(PERIODES_LABELS)};
    const VMIN         = {round(float(vmin), 2)};
    const VMAX         = {round(float(vmax), 2)};

    document.getElementById('leg-min').textContent = VMIN.toFixed(2);
    document.getElementById('leg-max').textContent = VMAX.toFixed(2);

    function setVue(vue, btn) {{
      document.querySelectorAll('.vue-btn').forEach(
        b => b.classList.remove('active')
      );
      btn.classList.add('active');
      document.getElementById('region-view').style.display =
        vue === 'region' ? 'block' : 'none';
      document.getElementById('periode-view').style.display =
        vue === 'periode' ? 'block' : 'none';
      document.getElementById('croise-view').style.display =
        vue === 'croise' ? 'block' : 'none';
      if (vue === 'periode') renderPeriode();
      if (vue === 'croise')  renderCroise();
    }}

    window.showRegion = function(region) {{
      const d = DATA_REGION[region];
      const c = DATA_CROISE[region];
      if (!d) return;

      document.querySelectorAll('.vue-btn').forEach(
        b => b.classList.remove('active')
      );
      document.querySelector(
        '#vue-selector .vue-btn:first-child'
      ).classList.add('active');

      document.getElementById('region-view').style.display  = 'block';
      document.getElementById('periode-view').style.display = 'none';
      document.getElementById('croise-view').style.display  = 'none';
      document.getElementById('region-hint').style.display  = 'none';

      const sigClass = d.p_value < 0.01 ? 'good'
                     : d.p_value < 0.05 ? 'warn' : 'bad';

      const sigLabel = d.p_value < 0.01 ? 'Très significatif (p < 0.01)'
                     : d.p_value < 0.05 ? 'Significatif (p < 0.05)'
                     : d.p_value < 0.10 ? 'Marginal (p < 0.10)'
                     : 'Non significatif';

      let evoHtml = '';
      if (c) {{
        evoHtml = `
          <div class="evo-section">
            <div class="evo-title">Évolution par période</div>`;
        PERIODES.forEach(p => {{
          const b = c.betas[p];
          evoHtml += `
            <div class="stat-row">
              <span class="stat-label">${{p}}</span>
              <span class="stat-value">
                ${{b !== undefined ? b.toFixed(2) : '—'}}
                <span style="color:var(--text-dim);
                             font-size:10px;font-weight:400;"> MW/°C·j</span>
              </span>
            </div>`;
        }});
        const dClass = c.delta > 0 ? 'bad' : 'good';
        const dSign  = c.delta > 0 ? '+' : '';
        const dLabel = c.delta > 0
          ? 'Thermosensibilité en hausse'
          : 'Thermosensibilité en baisse';

        evoHtml += `
          <div style="margin-top: 8px;
                    padding: 7px 10px;
                    border-radius: 6px;
                    background: var(--panel);
                    border: 1px solid var(--border);">
            <span class="${{dClass}}"
                  style="font-size:14px; font-weight:700;">
              ${{dSign}}${{c.delta}}%
            </span>
            <span style="color:var(--text-dim); font-size:10px;
                        margin-left:8px;">
              ${{dLabel}}
            </span>
          </div></div>`;
      }}

      document.getElementById('region-detail').innerHTML = `
        <h3>${{d.nom}}</h3>
        <div class="beta-badge">β = ${{d.beta.toFixed(2)}}
          <span style="font-size:11px; font-weight:400; opacity:.7;">
            MW/°C·j
          </span>
        </div>
        <div class="ic-label">
            IC 95 % : [${{d.ci_low.toFixed(2)}} ; ${{d.ci_high.toFixed(2)}}]
        </div>
        <div class="stat-row">
          <span class="stat-label">Écart-type</span>
          <span class="stat-value">± ${{d.se.toFixed(3)}}</span>
        </div>
        <div class="stat-row">
          <span class="stat-label">R² (part expliquée)</span>
          <span class="stat-value">${{(d.r2 * 100).toFixed(1)}} %</span>
        </div>
        <div class="stat-row">
          <span class="stat-label">Significativité</span>
          <span class="stat-value ${{sigClass}}">${{sigLabel}}</span>
        </div>
        <div class="stat-row">
          <span class="stat-label">Observations</span>
          <span class="stat-value">${{d.n.toLocaleString()}} jours</span>
        </div>
        ${{evoHtml}}
      `;
      document.getElementById('region-detail').style.display = 'block';
    }};

    function renderPeriode() {{
      const maxBeta = Math.max(...DATA_PERIODE.map(d => d.beta));
      let html = '';
      DATA_PERIODE.forEach(d => {{
        const pct = (d.beta / maxBeta * 100).toFixed(1);
        html += `
          <div class="periode-bar-wrap">
            <div class="periode-label">
              <span style="color:var(--text-head);
                           font-weight:600;">${{d.periode}}</span>
              <span style="color:var(--accent2); font-weight:600;">
                ${{d.beta.toFixed(2)}}
                <span style="color:var(--text-dim);
                             font-size:10px; font-weight:400;">MW/°C·j</span>
              </span>
            </div>
            <div class="periode-bar-bg">
              <div class="periode-bar-fill" style="width:${{pct}}%"></div>
            </div>
            <div class="ic-note">
                IC 95 % [${{d.ci_low.toFixed(2)}} ; ${{d.ci_high.toFixed(2)}}]
                &nbsp;|&nbsp; p = ${{d.p_value.toFixed(4)}}
            </div>
          </div>`;
      }});
      document.getElementById('periode-bars').innerHTML = html;
    }}

    function renderCroise() {{
      let html = '<table class="croise-table"><thead><tr><th>Région</th>';
      PERIODES.forEach(p => {{ html += `<th>${{p}}</th>`; }});
      html += '<th>Δ% →2024</th></tr></thead><tbody>';
      Object.entries(DATA_CROISE)
        .sort((a, b) => (b[1].betas[PERIODES[0]] || 0) -
                        (a[1].betas[PERIODES[0]] || 0))
        .forEach(([region, c]) => {{
          const nom = DATA_REGION[region] ? DATA_REGION[region].nom : region;
          const nC = nom.length > 20 ? nom.slice(0, 18) + '…' : nom;
          html += `<tr><td title="${{nom}}">${{nC}}</td>`;
          PERIODES.forEach(p => {{
            const b = c.betas[p];
            html += `<td>${{b !== undefined ? b.toFixed(1) : '—'}}</td>`;
          }});
          const dClass = c.delta > 0 ? 'delta-pos' : 'delta-neg';
          const dSign  = c.delta > 0 ? '+' : '';
          html += `<td class="${{dClass}}">${{dSign}}${{c.delta}} %</td></tr>`;
        }});
      html += '</tbody></table>';
      document.getElementById('croise-table-wrap').innerHTML = html;
    }}
    </script>
    """

    carte.get_root().html.add_child(folium.Element(html_inject))

    # ── Cercles sur la carte ────────────────────────────────────────────────

    for region, d in data_region.items():
        # Construction du tooltip
        ttip_html = (
            f"<div style='font-family:monospace; font-size:12px; "
            f"padding:3px 5px; background:#fff; border-radius:4px;'>"
            f"<b style='color:#1e3a5f;'>{d['nom']}</b><br>"
            f"<span style='color:#0891b2; font-weight:600;'>"
            f"β = {d['beta']:.2f} MW/°C·j</span><br>"
            f"<span style='color:#9ca3af; font-size:10px;'>"
            f"Cliquez pour le détail →</span></div>"
        )

        # Construction du popup
        popup_html = (
            f'<div onclick="window.showRegion(\'{region}\')" '
            f'style="cursor:pointer; padding:7px 12px; background:#1e3a5f; '
            f'color:#93c5fd; font-family:monospace; font-size:11px; '
            f'border-radius:6px; white-space:nowrap; font-weight:600;">'
            f'Voir {d["nom"]}</div>'
        )

        folium.CircleMarker(
            location=[d["lat"], d["lon"]],
            radius=d["radius"],
            color=d["color"],
            fill=True,
            fill_color=d["color"],
            fill_opacity=0.72,
            weight=2,
            tooltip=folium.Tooltip(ttip_html, sticky=False),
            popup=folium.Popup(popup_html, max_width=220),
        ).add_to(carte)

        folium.map.Marker(
            [d["lat"] + 0.22, d["lon"]],
            icon=folium.DivIcon(
                html=f"""<div style="
                    font-family:'IBM Plex Mono',monospace;
                    font-size:15px; font-weight:600;
                    color:#1e293b; text-align:center;
                    white-space:nowrap;
                    text-shadow: 0 0 4px #fff, 0 1px 3px #fff, 0 -1px 3px #fff;
                    pointer-events:none;
                ">{d['nom']}</div>"""
            ),
        ).add_to(carte)

    return carte


# =============================================================================
# POINT D'ENTRÉE
# =============================================================================


if __name__ == "__main__":
    print("=" * 60)
    print("GENERATION CARTE THERMOSENSIBILITE")
    print("=" * 60)

    df_region, df_periode, df_croise = charger_donnees()
    carte = construire_carte(df_region, df_periode, df_croise)
    carte.save(FICHIER_SORTIE)

    print(f"\n[OK] Carte générée → {FICHIER_SORTIE}")
    print("     Ouvrez ce fichier dans votre navigateur.")
