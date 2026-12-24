import html
import math
import os
import joblib
import numpy as np
import streamlit as st
import torch
import torch.nn as nn

st.set_page_config(
    page_title="SolarBrain · PV Power Forecaster",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PLANT_CAPACITY_KW = 29000.0

PRESETS = {
    "Clear Noon": (13, 0.92, 31.0, True, 54.0),
    "Morning Sun": (9, 0.48, 26.5, True, 38.5),
    "High Heat": (14, 0.95, 37.5, False, 66.0),
    "Night Standby": (22, 0.00, 24.0, True, 24.0),
}

PALETTES = {
    "day": {
        "mode_label": "Daylight Generation",
        "bg": "#F8FAFC", "surface": "#FFFFFF", "surface_alt": "#F1F5F9",
        "border": "#E2E8F0", "border_strong": "#CBD5E1", "ink": "#0F172A", "muted": "#64748B",
        "accent": "#D97706", "accent_soft": "rgba(217, 119, 6, 0.10)", "accent_glow": "rgba(245, 158, 11, 0.22)",
        "secondary": "#0284C7", "secondary_soft": "rgba(2, 132, 199, 0.10)",
        "badge_bg": "#ECFDF5", "badge_text": "#047857", "badge_border": "#A7F3D0", "grid": "#E2E8F0",
        "shadow": "0 1px 3px rgba(15, 23, 42, 0.04), 0 8px 24px rgba(15, 23, 42, 0.04)",
    },
    "heat": {
        "mode_label": "High Thermal Load", "bg": "#FFFBEB", "surface": "#FFFFFF", "surface_alt": "#FEF3C7",
        "border": "#FDE68A", "border_strong": "#FCD34D", "ink": "#1C1917", "muted": "#78716C",
        "accent": "#EA580C", "accent_soft": "rgba(234, 88, 12, 0.11)", "accent_glow": "rgba(234, 88, 12, 0.22)",
        "secondary": "#0284C7", "secondary_soft": "rgba(2, 132, 199, 0.10)",
        "badge_bg": "#FFF7ED", "badge_text": "#C2410C", "badge_border": "#FDBA74", "grid": "#FDE68A",
        "shadow": "0 1px 3px rgba(120, 53, 15, 0.05), 0 8px 24px rgba(120, 53, 15, 0.06)",
    },
    "night": {
        "mode_label": "Night Standby", "bg": "#0B1120", "surface": "#111827", "surface_alt": "#1E293B",
        "border": "#1F2937", "border_strong": "#334155", "ink": "#F8FAFC", "muted": "#94A3B8",
        "accent": "#F59E0B", "accent_soft": "rgba(245, 158, 11, 0.14)", "accent_glow": "rgba(245, 158, 11, 0.26)",
        "secondary": "#38BDF8", "secondary_soft": "rgba(56, 189, 248, 0.14)",
        "badge_bg": "#1E293B", "badge_text": "#CBD5E1", "badge_border": "#334155", "grid": "#1E293B",
        "shadow": "0 4px 20px rgba(0, 0, 0, 0.35)",
    },
}


class SolarBrain(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.network(x)


@st.cache_resource
def load_trained_artifacts():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "models", "solar_ann_model.pth")
    scaler_path = os.path.join(base_dir, "models", "solar_scalers.pkl")

    brain = SolarBrain()
    saved_weights = torch.load(model_path, map_location="cpu", weights_only=True)
    brain.load_state_dict(saved_weights)
    brain.eval()

    saved_scalers = joblib.load(scaler_path)
    return brain, saved_scalers["x_scaler"], saved_scalers["y_scaler"]


def estimate_noct_module_temp(amb_c, irrad_kw_m2):
    return float(amb_c) + ((45.0 - 20.0) / 0.8) * float(irrad_kw_m2)


def predict_one_hour(model, x_scaler, y_scaler, irrad, amb_t, mod_t, hour):
    if irrad <= 0.0:
        return 0.0

    raw_inputs = np.array([[float(irrad), float(amb_t), float(mod_t), float(hour)]], dtype=np.float32)
    scaled_inputs = x_scaler.transform(raw_inputs)
    input_tensor = torch.tensor(scaled_inputs, dtype=torch.float32)

    with torch.no_grad():
        scaled_output = model(input_tensor).numpy()

    raw_kw = float(y_scaler.inverse_transform(scaled_output).item())
    return max(0.0, raw_kw)


def render_html(markup):
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def init_state():
    defaults = {
        "ui_hour": 13, "ui_irrad": 0.92, "ui_amb": 31.0,
        "ui_noct": True, "ui_mod": 54.0, "ui_preset": "Clear Noon",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(preset_name):
    hr, irr, amb, use_noct, mod = PRESETS[preset_name]
    st.session_state["ui_hour"] = hr
    st.session_state["ui_irrad"] = irr
    st.session_state["ui_amb"] = amb
    st.session_state["ui_noct"] = use_noct
    st.session_state["ui_mod"] = mod
    st.session_state["ui_preset"] = preset_name


def mark_custom():
    st.session_state["ui_preset"] = "Custom"


def inject_minimalist_css(p):
    render_html(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');
    header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer {{ display:none !important; }}
    html, body, .stApp, [data-testid="stAppViewContainer"] {{ background-color:{p['bg']} !important; color:{p['ink']} !important; font-family:'Inter',sans-serif !important; }}
    .block-container {{ max-width:1260px !important; padding-top:1.35rem !important; padding-bottom:2rem !important; padding-left:2rem !important; padding-right:2rem !important; }}
    .top-shell {{ display:flex; align-items:center; justify-content:space-between; gap:1rem; background:{p['surface']}; border:1px solid {p['border']}; border-radius:14px; padding:.85rem 1.25rem; margin-bottom:1.15rem; box-shadow:{p['shadow']}; }}
    .brand-wrap {{ display:flex; align-items:center; gap:.8rem; }}
    .brand-badge {{ width:38px; height:38px; border-radius:10px; background:{p['accent_soft']}; border:1px solid {p['accent_glow']}; display:flex; align-items:center; justify-content:center; color:{p['accent']}; }}
    .brand-title {{ font-family:'Plus Jakarta Sans',sans-serif; font-size:1.08rem; font-weight:800; letter-spacing:-.02em; color:{p['ink']}; }}
    .brand-sub {{ font-size:.76rem; color:{p['muted']}; }}
    .mode-pill {{ display:inline-flex; align-items:center; gap:.45rem; font-size:.76rem; font-weight:700; padding:.36rem .8rem; border-radius:999px; background:{p['badge_bg']}; color:{p['badge_text']}; border:1px solid {p['badge_border']}; }}
    .mode-dot {{ width:7px; height:7px; border-radius:50%; background:{p['badge_text']}; }}
    .arch-card {{ background:{p['surface']}; border:1px solid {p['border']}; border-radius:14px; padding:1.1rem 1.25rem; box-shadow:{p['shadow']}; }}
    .arch-card-accent {{ border-color:{p['accent']}; box-shadow:{p['shadow']},0 0 0 3px {p['accent_soft']}; }}
    .kpi-equal {{ min-height:124px; display:flex; flex-direction:column; justify-content:space-between; }}
    .eyebrow {{ font-family:'Plus Jakarta Sans',sans-serif; font-size:.71rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:{p['muted']}; }}
    .kpi-num-row {{ display:flex; align-items:baseline; gap:.38rem; margin:.25rem 0; }}
    .kpi-hero {{ font-family:'Plus Jakarta Sans',sans-serif; font-size:2.05rem; font-weight:800; letter-spacing:-.03em; font-variant-numeric:tabular-nums; color:{p['ink']}; }}
    .kpi-hero-accent {{ color:{p['accent']}; }}
    .kpi-unit {{ font-family:'JetBrains Mono',monospace; font-size:.88rem; color:{p['muted']}; }}
    .kpi-foot {{ font-size:.79rem; color:{p['muted']}; display:flex; align-items:center; justify-content:space-between; }}
    .cap-track {{ width:100%; height:6px; border-radius:999px; background:{p['surface_alt']}; overflow:hidden; }}
    .cap-fill {{ height:100%; border-radius:999px; background:linear-gradient(90deg,{p['secondary']},{p['accent']}); }}
    .scene-frame {{ border-radius:14px; overflow:hidden; border:1px solid {p['border']}; background:{p['surface']}; box-shadow:{p['shadow']}; margin-bottom:.75rem; }}
    .st-key-card_time, .st-key-card_sun, .st-key-card_amb, .st-key-card_mod, .st-key-card_curve {{ background:{p['surface']} !important; border:1px solid {p['border']} !important; border-radius:14px !important; padding:.85rem 1.1rem !important; box-shadow:{p['shadow']} !important; margin-bottom:.65rem !important; }}
    .ctrl-row {{ display:flex; justify-content:space-between; align-items:center; }}
    .ctrl-label {{ font-family:'Plus Jakarta Sans',sans-serif; font-size:.82rem; font-weight:700; color:{p['ink']}; }}
    .ctrl-val {{ font-family:'JetBrains Mono',monospace; font-size:.84rem; color:{p['accent']}; background:{p['accent_soft']}; padding:.14rem .5rem; border-radius:6px; }}
    [data-testid="stSliderThumbValue"] {{ display:none !important; }}
    [data-testid="stSlider"] [role="slider"] {{ background-color:{p['accent']} !important; border:2px solid #fff !important; width:18px !important; height:18px !important; }}
    .stButton>button {{ border-radius:10px !important; font-family:'Plus Jakarta Sans',sans-serif !important; font-size:.78rem !important; font-weight:700 !important; padding:.44rem .5rem !important; }}
    @keyframes pulseRing {{ 0%{{r:6;opacity:.75}} 100%{{r:15;opacity:0}} }}
    .pulse-beacon {{ animation:pulseRing 1.8s cubic-bezier(.22,1,.36,1) infinite; }}
    </style>
    """)


def build_architectural_solar_svg(predicted_kw, irrad, amb_t, mod_t, hour, mode_key, p):
    if mode_key == "night":
        sky_top,sky_mid,sky_bot="#070D19","#0F1D35","#1B3154"; hill_back,hill_front="#111E30","#0C1624"; panel_fill,panel_edge,glint="#172A45","#475569","#38BDF8"; overlay_title,overlay_sub="#F8FAFC","#94A3B8"; pill_bg="rgba(17,24,39,.84)"
    elif mode_key == "heat":
        sky_top,sky_mid,sky_bot="#EA580C","#F59E0B","#FEF3C7"; hill_back,hill_front="#9A6B28","#654D27"; panel_fill,panel_edge,glint="#1E3A5F","#E2E8F0","#FDE68A"; overlay_title,overlay_sub="#FFFFFF","rgba(255,255,255,.86)"; pill_bg="rgba(255,255,255,.90)"
    elif irrad < .40:
        sky_top,sky_mid,sky_bot="#476A8A","#7FA2C2","#DAE6F2"; hill_back,hill_front="#557A66","#3B5949"; panel_fill,panel_edge,glint="#1E3A5F","#CBD5E1","#93C5FD"; overlay_title,overlay_sub="#FFFFFF","rgba(255,255,255,.88)"; pill_bg="rgba(255,255,255,.90)"
    else:
        sky_top,sky_mid,sky_bot="#0284C7","#38BDF8","#E0F2FE"; hill_back,hill_front="#4D7C5D","#335C45"; panel_fill,panel_edge,glint="#17375E","#E2E8F0","#7DD3FC"; overlay_title,overlay_sub="#FFFFFF","rgba(255,255,255,.88)"; pill_bg="rgba(255,255,255,.92)"
    if mode_key == "night":
        celestial='<circle cx="388" cy="64" r="24" fill="#FDE68A"/><circle cx="398" cy="56" r="21" fill="#0F1D35"/>'
    else:
        sun_progress=min(1.0,max(0.0,(hour-6)/12)); sun_x=95+sun_progress*290; sun_y=128-math.sin(math.pi*sun_progress)*70
        celestial=f'<circle cx="{sun_x:.1f}" cy="{sun_y:.1f}" r="52" fill="#FEF3C7"/><circle cx="{sun_x:.1f}" cy="{sun_y:.1f}" r="18" fill="#FFFBEB"/>'
    def panel(x,y,w,h,tilt):
        return f'<polygon points="{x},{y} {x+w},{y-tilt} {x+w+18},{y+h-tilt} {x+18},{y+h}" fill="{panel_fill}" stroke="{panel_edge}" stroke-width="1.6"/>'
    panels="".join([panel(46,232,74,26,7),panel(142,222,74,26,7),panel(238,212,74,26,7),panel(68,274,88,32,9),panel(180,262,88,32,9),panel(292,250,88,32,9),panel(112,322,104,36,10),panel(242,308,104,36,10)])
    return f'<div class="scene-frame"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 392" width="100%" style="display:block"><defs><linearGradient id="skyGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{sky_top}"/><stop offset="58%" stop-color="{sky_mid}"/><stop offset="100%" stop-color="{sky_bot}"/></linearGradient></defs><rect width="480" height="392" fill="url(#skyGrad)"/>{celestial}<path d="M0,214 Q110,180 235,202 T480,188 L480,392 L0,392 Z" fill="{hill_back}"/><path d="M0,244 Q155,212 310,236 T480,232 L480,392 L0,392 Z" fill="{hill_front}"/>{panels}<text x="24" y="42" fill="{overlay_title}" font-family="sans-serif" font-size="20" font-weight="800">Plant 1 Solar Array</text><text x="24" y="62" fill="{overlay_sub}" font-family="monospace" font-size="11.5">{hour:02d}:00 HRS · {amb_t:.1f}°C AIR · {mod_t:.1f}°C MODULE</text><rect x="24" y="344" width="192" height="34" rx="9" fill="{pill_bg}"/><circle cx="40" cy="361" r="4.5" fill="{p['accent']}"/><text x="52" y="365" fill="{p['ink']}" font-family="monospace" font-size="12">Output: {predicted_kw:,.1f} kW</text></svg></div>'


def build_diurnal_curve_svg(hours, kw_values, active_hour, active_kw, p):
    w,h=560,215; pad_l,pad_r,pad_t,pad_b=52,20,18,32; plot_w=w-pad_l-pad_r; plot_h=h-pad_t-pad_b
    y_max=max(PLANT_CAPACITY_KW,max(kw_values)*1.12,5000)
    sx=lambda hr:pad_l+(hr/23)*plot_w
    sy=lambda val:pad_t+plot_h-(min(val,y_max)/y_max)*plot_h
    pts=" ".join(f"{sx(hr):.1f},{sy(val):.1f}" for hr,val in zip(hours,kw_values)); area=f"{sx(0):.1f},{sy(0):.1f} {pts} {sx(23):.1f},{sy(0):.1f}"
    grid="".join(f'<line x1="{pad_l}" y1="{sy(v):.1f}" x2="{w-pad_r}" y2="{sy(v):.1f}" stroke="{p["grid"]}" stroke-dasharray="3 3"/><text x="44" y="{sy(v)+3:.1f}" text-anchor="end" fill="{p["muted"]}" font-size="10">{v//1000 if v else 0}k</text>' for v in (0,10000,20000,29000))
    xt="".join(f'<text x="{sx(hr):.1f}" y="207" text-anchor="middle" fill="{p["muted"]}" font-size="10">{hr:02d}:00</text>' for hr in (0,6,12,18,23))
    ax=sx(active_hour); ay=sy(active_kw)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%"><defs><linearGradient id="areaFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{p["accent"]}" stop-opacity=".28"/><stop offset="100%" stop-color="{p["accent"]}" stop-opacity=".01"/></linearGradient></defs>{grid}{xt}<polygon points="{area}" fill="url(#areaFill)"/><polyline points="{pts}" fill="none" stroke="{p["accent"]}" stroke-width="2.6"/><line x1="{ax:.1f}" y1="{sy(0):.1f}" x2="{ax:.1f}" y2="{ay:.1f}" stroke="{p["secondary"]}" stroke-dasharray="3 3"/><circle cx="{ax:.1f}" cy="{ay:.1f}" r="5.5" fill="{p["accent"]}"/></svg>'


init_state()
model,x_scaler,y_scaler=load_trained_artifacts()
hour_of_day=int(st.session_state["ui_hour"]); irradiation=float(st.session_state["ui_irrad"]); ambient_temp=float(st.session_state["ui_amb"]); use_noct=bool(st.session_state["ui_noct"])
module_temp=estimate_noct_module_temp(ambient_temp,irradiation) if use_noct else float(st.session_state["ui_mod"])
mode_key="night" if irradiation<=0 else ("heat" if module_temp>=58 or ambient_temp>=35 else "day")
palette=PALETTES[mode_key]; inject_minimalist_css(palette)
predicted_kw=predict_one_hour(model,x_scaler,y_scaler,irradiation,ambient_temp,module_temp,hour_of_day); capacity_pct=min(100,predicted_kw/PLANT_CAPACITY_KW*100)
sun_icon='<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2"/></svg>'
render_html(f'<div class="top-shell"><div class="brand-wrap"><div class="brand-badge">{sun_icon}</div><div><div class="brand-title">SolarBrain Telemetry</div><div class="brand-sub">Plant 1 Photovoltaic AC Power Forecaster · PyTorch ANN (4 &rarr; 16 &rarr; 1)</div></div></div><div class="mode-pill"><span class="mode-dot"></span>{html.escape(palette["mode_label"])}</div></div>')
left_col,right_col=st.columns((.96,1.04),gap="large")
with left_col:
    render_html(build_architectural_solar_svg(predicted_kw,irradiation,ambient_temp,module_temp,hour_of_day,mode_key,palette))
    active_preset=st.session_state.get("ui_preset")
    for col,p_name in zip(st.columns(4,gap="small"),PRESETS):
        with col: st.button(p_name,key=f"btn_{p_name}",type="primary" if active_preset==p_name else "secondary",use_container_width=True,on_click=apply_preset,args=(p_name,))
    render_html(f'<div class="arch-card" style="margin-top:.75rem"><div class="eyebrow">Neural Engine Specification</div><div style="display:flex;justify-content:space-between;font-size:.82rem;color:{palette["muted"]}"><span>Architecture: <strong>4 &rarr; 16 &rarr; 1</strong></span><span>Weights: <strong>97 Params</strong></span></div></div>')
with right_col:
    kpi_left,kpi_right=st.columns(2,gap="small")
    with kpi_left:
        render_html(f'<div class="arch-card arch-card-accent kpi-equal"><div class="eyebrow">Predicted AC Power</div><div><div class="kpi-num-row"><span class="kpi-hero kpi-hero-accent">{predicted_kw:,.1f}</span><span class="kpi-unit">kW</span></div><div class="cap-track"><div class="cap-fill" style="width:{capacity_pct:.1f}%"></div></div></div><div class="kpi-foot"><span>Plant Utilization</span><span>{capacity_pct:.1f}% of 29 MW</span></div></div>')
    with kpi_right:
        thermal_note="Auto-estimated via NOCT physics" if use_noct else "Manual module sensor override"
        render_html(f'<div class="arch-card kpi-equal"><div class="eyebrow">Panel Module Temp</div><div class="kpi-num-row"><span class="kpi-hero">{module_temp:.1f}</span><span class="kpi-unit">°C</span></div><div class="kpi-foot"><span>{html.escape(thermal_note)}</span><span>Δ+{max(0,module_temp-ambient_temp):.1f}°C</span></div></div>')
    with st.container(key="card_time"):
        render_html(f'<div class="ctrl-row"><span class="ctrl-label">Hour of Day</span><span class="ctrl-val">{hour_of_day:02d}:00</span></div>')
        st.slider("Hour of Day",0,23,step=1,key="ui_hour",on_change=mark_custom,label_visibility="collapsed")
    c_sun,c_amb=st.columns(2,gap="small")
    with c_sun:
        with st.container(key="card_sun"):
            render_html(f'<div class="ctrl-row"><span class="ctrl-label">Solar Irradiance</span><span class="ctrl-val">{irradiation:.2f} kW/m²</span></div>')
            st.slider("Solar Irradiance",0.0,1.25,step=.01,key="ui_irrad",on_change=mark_custom,label_visibility="collapsed")
    with c_amb:
        with st.container(key="card_amb"):
            render_html(f'<div class="ctrl-row"><span class="ctrl-label">Ambient Air Temp</span><span class="ctrl-val">{ambient_temp:.1f} °C</span></div>')
            st.slider("Ambient Air Temp",18.0,42.0,step=.5,key="ui_amb",on_change=mark_custom,label_visibility="collapsed")
    st.toggle("Auto-estimate module temperature from sunlight & air temp (NOCT physics)",key="ui_noct",on_change=mark_custom)
    if not use_noct:
        with st.container(key="card_mod"):
            render_html(f'<div class="ctrl-row"><span class="ctrl-label">Manual Module Temp</span><span class="ctrl-val">{float(st.session_state["ui_mod"]):.1f} °C</span></div>')
            st.slider("Manual Module Temp",18.0,72.0,step=.5,key="ui_mod",on_change=mark_custom,label_visibility="collapsed")
    hours_seq=list(range(24)); curve_kw=[]; peak_sun=max(irradiation,.78) if irradiation>0 else 0
    for h in hours_seq:
        if 6<=h<=18 and peak_sun>0:
            sf=math.sin(math.pi*(h-6)/12); h_irr=peak_sun*sf; h_amb=ambient_temp-3.5+4.5*sf; h_mod=estimate_noct_module_temp(h_amb,h_irr)
        else: h_irr,h_amb,h_mod=0.0,ambient_temp-3.5,ambient_temp-3.5
        if h==hour_of_day: h_irr,h_amb,h_mod=irradiation,ambient_temp,module_temp
        curve_kw.append(predict_one_hour(model,x_scaler,y_scaler,h_irr,h_amb,h_mod,h))
    with st.container(key="card_curve"):
        render_html(f'<div class="ctrl-row"><span class="eyebrow">24-Hour Diurnal Forecast Profile</span><span>{hour_of_day:02d}:00 ({predicted_kw:,.1f} kW)</span></div>'+build_diurnal_curve_svg(hours_seq,curve_kw,hour_of_day,predicted_kw,palette))
