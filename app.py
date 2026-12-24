import html
import math
import os
import joblib
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn as nn

st.set_page_config(
    page_title="VoltCast · Solar PV Power Forecaster",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PEAK_PLANT_CAPACITY_KW = 29000.0
TIME_SLOTS = tuple(f"{m // 60:02d}:{m % 60:02d}" for m in range(0, 24 * 60, 15))

THEMES = {
    "day": {
        "is_light": True,
        "status_label": "Normal Daytime",
        "status_cls": "badge-normal",
        "canvas": "#FDF6E7",
        "card": "#FFFDF8",
        "card_alt": "#F5EAD4",
        "plot_bg": "#FAF2E1",
        "nav_bg": "#FFFDF8",
        "nav_btn_bg": "#F7EDD9",
        "border": "#E5D3B3",
        "grid": "#EAE0C8",
        "shadow": "#DCC7A1",
        "text": "#1E293B",
        "muted": "#5B6472",
        "accent": "#D97706",
        "accent_text": "#B45309",
        "accent_soft": "rgba(217, 119, 6, 0.12)",
        "accent_glow": "rgba(217, 119, 6, 0.24)",
        "primary_border": "#B45309",
        "secondary": "#0284C7",
        "secondary_soft": "rgba(2, 132, 199, 0.12)",
        "alert": "#EA580C",
        "alert_text": "#9A3412",
        "alert_soft": "rgba(234, 88, 12, 0.13)",
        "ripple_bg": "radial-gradient(circle at 28% 45%, rgba(253, 224, 71, 0.48) 0%, rgba(253, 246, 231, 0.88) 55%, rgba(253, 246, 231, 0.0) 100%)",
    },
    "heat": {
        "is_light": True,
        "status_label": "High Thermal Load",
        "status_cls": "badge-alert",
        "canvas": "#FFF1E6",
        "card": "#FFFBF7",
        "card_alt": "#FDE4D2",
        "plot_bg": "#FFF6EE",
        "nav_bg": "#FFFBF7",
        "nav_btn_bg": "#FDE6D5",
        "border": "#F1C6A8",
        "grid": "#F5D6BF",
        "shadow": "#E5B492",
        "text": "#271C19",
        "muted": "#6E564F",
        "accent": "#EA580C",
        "accent_text": "#C2410C",
        "accent_soft": "rgba(234, 88, 12, 0.12)",
        "accent_glow": "rgba(234, 88, 12, 0.24)",
        "primary_border": "#C2410C",
        "secondary": "#0284C7",
        "secondary_soft": "rgba(2, 132, 199, 0.12)",
        "alert": "#DC2626",
        "alert_text": "#991B1B",
        "alert_soft": "rgba(220, 38, 38, 0.12)",
        "ripple_bg": "radial-gradient(circle at 28% 45%, rgba(251, 146, 60, 0.48) 0%, rgba(255, 241, 230, 0.88) 55%, rgba(255, 241, 230, 0.0) 100%)",
    },
    "night": {
        "is_light": False,
        "status_label": "Night Standby",
        "status_cls": "badge-night",
        "canvas": "#111927",
        "card": "#1B2738",
        "card_alt": "#15202F",
        "plot_bg": "#111927",
        "nav_bg": "#172232",
        "nav_btn_bg": "#1B2738",
        "border": "#324660",
        "grid": "#223247",
        "shadow": "#090E17",
        "text": "#F4F6F8",
        "muted": "#9FB3C8",
        "accent": "#F5B041",
        "accent_text": "#F5B041",
        "accent_soft": "rgba(245, 176, 65, 0.14)",
        "accent_glow": "rgba(245, 176, 65, 0.34)",
        "primary_border": "#FDE68A",
        "secondary": "#60A5FA",
        "secondary_soft": "rgba(96, 165, 250, 0.15)",
        "alert": "#F97316",
        "alert_text": "#FDBA74",
        "alert_soft": "rgba(249, 115, 22, 0.16)",
        "ripple_bg": "radial-gradient(circle at 28% 45%, rgba(50, 70, 96, 0.65) 0%, rgba(17, 25, 39, 0.90) 55%, rgba(17, 25, 39, 0.0) 100%)",
    },
}


class VoltCastNet(nn.Module):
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
def load_engine():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "models", "solar_ann_model.pth")
    scaler_path = os.path.join(base_dir, "models", "solar_scalers.pkl")

    net = VoltCastNet()
    weights = torch.load(model_path, map_location="cpu", weights_only=True)
    net.load_state_dict(weights)
    net.eval()

    scalers = joblib.load(scaler_path)
    x_sc = scalers["x_scaler"]
    y_sc = scalers["y_scaler"]

    x_mean = np.asarray(x_sc.mean_, dtype=np.float32)
    x_scale = np.asarray(x_sc.scale_, dtype=np.float32)
    y_mean = float(np.asarray(y_sc.mean_).item())
    y_scale = float(np.asarray(y_sc.scale_).item())
    return net, x_mean, x_scale, y_mean, y_scale


def solar_clear_sky_limit(frac_hr):
    if frac_hr <= 6.0 or frac_hr >= 18.5:
        return 0.0
    elev = math.sin(math.pi * (frac_hr - 6.0) / 12.5)
    return round(max(0.04, 1.25 * (elev ** 1.15)), 2)


def estimate_noct_temp(amb_c, irrad_kw_m2):
    return float(amb_c) + 31.25 * float(irrad_kw_m2)


def run_fast_forecast_batch(net, x_mean, x_scale, y_mean, y_scale, active_row, sky_clarity, amb_t, mod_t, use_noct):
    rows = [active_row]
    for idx in range(96):
        frac_hr = idx * 0.25
        slot_cap = solar_clear_sky_limit(frac_hr)
        if slot_cap > 0.0 and sky_clarity > 0.0:
            s_irr = slot_cap * sky_clarity
            sun_shape = math.sin(math.pi * (frac_hr - 6.0) / 12.5)
            s_amb = amb_t - 3.0 + (4.0 * sun_shape)
            s_mod = estimate_noct_temp(s_amb, s_irr) if use_noct else mod_t
        else:
            s_irr = 0.0
            s_amb = amb_t - 3.0
            s_mod = s_amb
        rows.append((s_irr, s_amb, s_mod, frac_hr))

    raw_mat = np.asarray(rows, dtype=np.float32)
    scaled_mat = (raw_mat - x_mean) / x_scale

    with torch.no_grad():
        out_scaled = net(torch.from_numpy(scaled_mat)).numpy().ravel()

    out_kw = np.maximum(0.0, out_scaled * y_scale + y_mean)
    irrad_col = raw_mat[:, 0]
    out_kw = np.where(irrad_col <= 1e-4, 0.0, out_kw)

    vals = out_kw.tolist()
    live_kw = float(vals.pop(0))
    return live_kw, vals


def render_html(markup):
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def init_state():
    defaults = {
        "hg_time": "12:30",
        "hg_irrad": 0.92,
        "hg_sky_ratio": 0.74,
        "hg_amb": 31.0,
        "hg_noct": True,
        "hg_mod": 59.8,
        "prev_theme": None,
        "ripple_seq": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def on_time_change():
    hh, mm = str(st.session_state["hg_time"]).split(":")
    max_sun = solar_clear_sky_limit(int(hh) + int(mm) / 60.0)
    if max_sun <= 0.0:
        st.session_state["hg_irrad"] = 0.0
    else:
        ratio = float(st.session_state.get("hg_sky_ratio", 0.74))
        st.session_state["hg_irrad"] = round(min(max_sun, max(0.0, max_sun * ratio)), 2)


def on_irrad_change():
    hh, mm = str(st.session_state["hg_time"]).split(":")
    max_sun = solar_clear_sky_limit(int(hh) + int(mm) / 60.0)
    if max_sun > 0.0:
        clamped = round(min(max_sun, max(0.0, float(st.session_state["hg_irrad"]))), 2)
        st.session_state["hg_irrad"] = clamped
        st.session_state["hg_sky_ratio"] = min(1.0, max(0.0, clamped / max_sun))
    else:
        st.session_state["hg_irrad"] = 0.0


def logo_svg(theme):
    sun_col = theme["accent"]
    panel_col = theme["secondary"]
    frame_col = theme["text"]
    grid_col = theme["card"] if theme["is_light"] else theme["canvas"]
    glint_col = "#FEF3C7" if theme["is_light"] else "#BAE6FD"
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" width="24" height="24" shape-rendering="crispEdges">'
        f'<rect x="14" y="2" width="4" height="4" fill="{sun_col}"/>'
        f'<rect x="15" y="1" width="2" height="6" fill="{sun_col}"/>'
        f'<rect x="13" y="3" width="6" height="2" fill="{sun_col}"/>'
        f'<rect x="12" y="5" width="1" height="1" fill="{sun_col}"/>'
        f'<rect x="1" y="7" width="13" height="9" fill="{frame_col}"/>'
        f'<rect x="2" y="8" width="11" height="7" fill="{grid_col}"/>'
        f'<rect x="2" y="8" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="6" y="8" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="10" y="8" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="11" y="8" width="2" height="1" fill="{glint_col}"/>'
        f'<rect x="2" y="12" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="6" y="12" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="10" y="12" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="6" y="16" width="3" height="1" fill="{frame_col}"/>'
        f'<rect x="7" y="17" width="1" height="1" fill="{frame_col}"/>'
        f'<rect x="4" y="18" width="7" height="1" fill="{frame_col}"/>'
        "</svg>"
    )


def ai_icon_svg(theme):
    sun_col = theme["accent"]
    panel_col = theme["secondary"]
    frame_col = theme["text"]
    grid_col = theme["card"] if theme["is_light"] else theme["canvas"]
    glint_col = "#FEF3C7" if theme["is_light"] else "#BAE6FD"
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" width="24" height="24" shape-rendering="crispEdges">'
        f'<rect x="14" y="2" width="4" height="4" fill="{sun_col}"/>'
        f'<rect x="15" y="1" width="2" height="6" fill="{sun_col}"/>'
        f'<rect x="13" y="3" width="6" height="2" fill="{sun_col}"/>'
        f'<rect x="2" y="6" width="12" height="9" fill="{frame_col}"/>'
        f'<rect x="1" y="8" width="1" height="5" fill="{panel_col}"/>'
        f'<rect x="14" y="8" width="1" height="5" fill="{panel_col}"/>'
        f'<rect x="3" y="7" width="10" height="7" fill="{grid_col}"/>'
        f'<rect x="4" y="9" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="9" y="9" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="4" y="9" width="1" height="1" fill="{glint_col}"/>'
        f'<rect x="9" y="9" width="1" height="1" fill="{glint_col}"/>'
        f'<rect x="5" y="13" width="6" height="1" fill="{sun_col}"/>'
        f'<rect x="5" y="16" width="6" height="1" fill="{frame_col}"/>'
        f'<rect x="3" y="17" width="10" height="2" fill="{panel_col}"/>'
        "</svg>"
    )


def user_icon_svg(theme):
    c_main = theme["accent"]
    c_frame = theme["text"]
    c_bg = theme["card"] if theme["is_light"] else theme["canvas"]
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" width="20" height="20" shape-rendering="crispEdges">'
        f'<rect x="2" y="2" width="16" height="16" fill="{c_bg}"/>'
        f'<rect x="7" y="4" width="6" height="6" fill="{c_main}"/>'
        f'<rect x="6" y="5" width="8" height="4" fill="{c_main}"/>'
        f'<rect x="4" y="12" width="12" height="5" fill="{c_frame}"/>'
        f'<rect x="5" y="11" width="10" height="6" fill="{c_main}"/>'
        "</svg>"
    )


def build_ai_assistant_tab_html(theme):
    if not theme["is_light"]:
        wall_bands = ("#0B1422", "#101D30", "#15263E", "#1A2F4B", "#1F3756")
        win_sky, win_hill = "#09111E", "#152C2E"
        desk_top, desk_front, floor_col = "#24344D", "#162234", "#111A29"
        bot_shell, bot_shade, bot_frame = "#2A3F5F", "#1D2D44", "#9FB3C8"
        visor_bg, eye_col, core_col = "#09111E", "#60A5FA", "#F5B041"
    else:
        wall_bands = ("#F6E8CE", "#F9EED8", "#FBF3E2", "#FDF8EC", "#FFFDF8")
        win_sky, win_hill = "#BAE6FD", "#6FA342"
        desk_top, desk_front, floor_col = "#E6D5B8", "#CBB38C", "#EFE2C6"
        bot_shell, bot_shade, bot_frame = "#FFFFFF", "#E2E8F0", "#1E293B"
        visor_bg, eye_col, core_col = "#1E293B", "#38BDF8", theme["accent"]

    band_svg = "".join(
        f'<rect x="-200" y="{idx * 84}" width="880" height="86" fill="{col}"/>'
        for idx, col in enumerate(wall_bands)
    )
    win_decor = (
        f'<rect x="46" y="42" width="388" height="196" rx="6" fill="{win_sky}" stroke="{bot_frame}" stroke-width="2"/>'
        f'<polygon points="48,186 132,158 238,178 348,152 432,172 432,236 48,236" fill="{win_hill}" opacity="0.85"/>'
        f'<line x1="240" y1="42" x2="240" y2="238" stroke="{bot_frame}" stroke-width="2" opacity="0.35"/>'
        f'<line x1="46" y1="140" x2="434" y2="140" stroke="{bot_frame}" stroke-width="2" opacity="0.35"/>'
    )
    bubbles_svg = (
        f'<rect x="64" y="68" width="128" height="44" rx="6" fill="{theme["card"]}" stroke="{theme["accent"]}" stroke-width="2"/>'
        f'<polygon points="154,112 168,112 168,124" fill="{theme["card"]}" stroke="{theme["accent"]}" stroke-width="2"/>'
        f'<rect x="78" y="81" width="84" height="6" rx="2" fill="{theme["accent"]}" opacity="0.85"/>'
        f'<rect x="78" y="94" width="56" height="6" rx="2" fill="{theme["muted"]}" opacity="0.45"/>'
        f'<rect x="286" y="92" width="134" height="52" rx="6" fill="{theme["card"]}" stroke="{theme["secondary"]}" stroke-width="2"/>'
        f'<polygon points="304,144 318,144 304,156" fill="{theme["card"]}" stroke="{theme["secondary"]}" stroke-width="2"/>'
        f'<rect x="300" y="118" width="8" height="14" fill="{theme["secondary"]}"/>'
        f'<rect x="312" y="112" width="8" height="20" fill="{theme["secondary"]}"/>'
        f'<rect x="324" y="106" width="8" height="26" fill="{core_col}"/>'
        f'<rect x="342" y="108" width="62" height="6" rx="2" fill="{theme["secondary"]}" opacity="0.85"/>'
        f'<rect x="342" y="121" width="44" height="6" rx="2" fill="{theme["muted"]}" opacity="0.45"/>'
    )
    robot_svg = (
        f'<rect x="236" y="164" width="8" height="28" fill="{bot_frame}"/>'
        f'<rect x="230" y="152" width="20" height="14" rx="3" fill="{core_col}" opacity="0.35"/>'
        f'<rect x="234" y="156" width="12" height="10" rx="2" fill="{core_col}"/>'
        f'<rect x="160" y="226" width="14" height="34" rx="3" fill="{theme["secondary"]}" stroke="{bot_frame}" stroke-width="2"/>'
        f'<rect x="306" y="226" width="14" height="34" rx="3" fill="{theme["secondary"]}" stroke="{bot_frame}" stroke-width="2"/>'
        f'<rect x="174" y="192" width="132" height="102" rx="10" fill="{bot_shell}" stroke="{bot_frame}" stroke-width="2.5"/>'
        f'<rect x="174" y="274" width="132" height="20" rx="6" fill="{bot_shade}" opacity="0.65"/>'
        f'<rect x="190" y="208" width="100" height="64" rx="6" fill="{visor_bg}" stroke="{bot_frame}" stroke-width="2"/>'
        f'<rect x="206" y="224" width="22" height="22" rx="3" fill="{eye_col}"/>'
        f'<rect x="252" y="224" width="22" height="22" rx="3" fill="{eye_col}"/>'
        '<rect x="210" y="228" width="6" height="6" fill="#FEF3C7"/>'
        '<rect x="256" y="228" width="6" height="6" fill="#FEF3C7"/>'
        f'<rect x="222" y="256" width="10" height="5" fill="{core_col}"/>'
        f'<rect x="235" y="254" width="10" height="7" fill="{core_col}"/>'
        f'<rect x="248" y="256" width="10" height="5" fill="{core_col}"/>'
        f'<rect x="222" y="294" width="36" height="18" fill="{bot_shade}" stroke="{bot_frame}" stroke-width="2"/>'
        f'<rect x="132" y="326" width="28" height="88" rx="8" fill="{bot_shade}" stroke="{bot_frame}" stroke-width="2.2"/>'
        f'<rect x="320" y="302" width="28" height="92" rx="8" fill="{bot_shade}" stroke="{bot_frame}" stroke-width="2.2"/>'
        f'<rect x="324" y="286" width="20" height="18" rx="4" fill="{core_col}" stroke="{bot_frame}" stroke-width="2"/>'
        f'<rect x="160" y="312" width="160" height="156" rx="12" fill="{bot_shell}" stroke="{bot_frame}" stroke-width="2.5"/>'
        f'<rect x="188" y="336" width="104" height="76" rx="6" fill="{visor_bg}" stroke="{bot_frame}" stroke-width="2"/>'
        f'<rect x="204" y="352" width="20" height="20" fill="{theme["secondary"]}"/>'
        f'<rect x="230" y="352" width="20" height="20" fill="{theme["secondary"]}"/>'
        f'<rect x="256" y="352" width="20" height="20" fill="{core_col}"/>'
        f'<rect x="204" y="378" width="72" height="8" rx="2" fill="{core_col}" opacity="0.85"/>'
        f'<rect x="204" y="392" width="48" height="6" rx="2" fill="{eye_col}" opacity="0.75"/>'
    )
    desk_svg = (
        f'<rect x="-200" y="468" width="880" height="24" fill="{desk_top}" stroke="{bot_frame}" stroke-width="2"/>'
        f'<rect x="-200" y="492" width="880" height="220" fill="{desk_front}"/>'
        f'<polygon points="92,468 178,468 192,434 106,434" fill="{visor_bg}" stroke="{bot_frame}" stroke-width="2"/>'
        f'<polyline points="112,458 128,452 144,444 162,448 176,440" fill="none" stroke="{core_col}" stroke-width="2.2"/>'
        f'<circle cx="356" cy="480" r="4" fill="{core_col}"/>'
        f'<circle cx="374" cy="480" r="4" fill="{theme["secondary"]}"/>'
        f'<circle cx="392" cy="480" r="4" fill="{eye_col}"/>'
    )
    left_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 640" width="100%" height="100%" '
        f'preserveAspectRatio="xMidYMin meet" style="display:block;width:100%;height:100%;background:{floor_col};" shape-rendering="crispEdges">'
        + band_svg + win_decor + bubbles_svg + robot_svg + desk_svg + "</svg>"
    )
    send_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" width="18" height="18" fill="none" '
        'stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="4" y1="10" x2="16" y2="10"/><polyline points="11 5 16 10 11 15"/></svg>'
    )
    bot_av = f'<div class="ai-av">{ai_icon_svg(theme)}</div>'
    usr_av = f'<div class="ai-av ai-av-user">{user_icon_svg(theme)}</div>'
    right_chat = (
        '<div class="ai-chat-card">'
        '<div class="ai-chat-top"><div class="ai-top-dots"><span class="ai-dot-a"></span><span class="ai-dot-b"></span></div><div class="ai-top-bar"></div></div>'
        '<div class="ai-chat-stream">'
        f'<div class="ai-msg-row">{bot_av}<div class="ai-bubble ai-bubble-bot"><div class="ai-line w-lg"></div><div class="ai-line w-md"></div></div></div>'
        f'<div class="ai-msg-row ai-msg-user"><div class="ai-bubble ai-bubble-usr"><div class="ai-line w-md usr-line"></div><div class="ai-line w-sm usr-line"></div></div>{usr_av}</div>'
        f'<div class="ai-msg-row">{bot_av}<div class="ai-bubble ai-bubble-bot"><div class="ai-mini-bars"><span class="b1"></span><span class="b2"></span><span class="b3"></span><span class="b4"></span></div><div class="ai-line w-xl"></div><div class="ai-line w-md"></div></div></div>'
        f'<div class="ai-msg-row ai-msg-user"><div class="ai-bubble ai-bubble-usr"><div class="ai-line w-lg usr-line"></div></div>{usr_av}</div>'
        f'<div class="ai-msg-row">{bot_av}<div class="ai-bubble ai-bubble-bot ai-typing"><span class="t-dot d1"></span><span class="t-dot d2"></span><span class="t-dot d3"></span></div></div>'
        '</div>'
        '<div class="ai-chat-dock"><div class="ai-input-mock"><span class="ai-caret"></span></div>'
        f'<div class="ai-send-mock">{send_svg}</div></div>'
        '</div>'
    )
    return f'<div class="ai-tab-grid"><div class="ai-scene-card">{left_svg}</div>{right_chat}</div>'


def thermometer_svg(temp_c, theme):
    fill_color = theme["alert"] if temp_c >= 60.0 else (theme["accent"] if temp_c >= 42.0 else theme["secondary"])
    frame_color = theme["muted"]
    tube_bg = theme["canvas"]
    tick_color = theme["border"]
    ratio = min(1.0, max(0.12, (temp_c - 15.0) / 60.0))
    bar_h = max(2, int(round(ratio * 11)))
    bar_y = 14 - bar_h
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 24" width="28" height="42" shape-rendering="crispEdges" style="flex-shrink:0;">'
        f'<rect x="6" y="1" width="4" height="2" fill="{frame_color}"/>'
        f'<rect x="5" y="2" width="1" height="13" fill="{frame_color}"/>'
        f'<rect x="10" y="2" width="1" height="13" fill="{frame_color}"/>'
        f'<rect x="6" y="3" width="4" height="12" fill="{tube_bg}"/>'
        f'<rect x="7" y="{bar_y}" width="2" height="{bar_h + 2}" fill="{fill_color}"/>'
        f'<rect x="4" y="15" width="8" height="6" fill="{frame_color}"/>'
        f'<rect x="5" y="14" width="6" height="8" fill="{frame_color}"/>'
        f'<rect x="5" y="16" width="6" height="4" fill="{fill_color}"/>'
        f'<rect x="6" y="15" width="4" height="6" fill="{fill_color}"/>'
        '<rect x="6" y="16" width="1" height="2" fill="#FEF3C7"/>'
        f'<rect x="12" y="4" width="2" height="1" fill="{tick_color}"/>'
        f'<rect x="12" y="7" width="3" height="1" fill="{tick_color}"/>'
        f'<rect x="12" y="10" width="2" height="1" fill="{tick_color}"/>'
        "</svg>"
    )


def build_solar_scene_svg(predicted_kw, irrad, amb_temp, mod_temp, time_str, is_night, theme):
    hh_s, mm_s = time_str.split(":")
    frac_hr = int(hh_s) + int(mm_s) / 60.0
    max_cap = solar_clear_sky_limit(frac_hr)
    sky_ratio = (irrad / max_cap) if max_cap > 0.0 else 0.0
    is_twilight = (not is_night) and (frac_hr < 7.25 or frac_hr > 17.25)

    if is_night:
        mode = "night"
        sky_bands = ("#0B1422", "#111F33", "#162A44", "#1D3554", "#244062")
        hill_far, hill_mid, hill_near, hill_stripe = "#1C2E3F", "#1B3B3A", "#142E2C", "#1F443F"
        title_col, sub_col = "#F4F6F8", "#9FB3C8"
        panel_base, panel_glint, panel_frame, line_col = "#18283E", "#355C85", "#6E859E", "#9FB3C8"
    elif sky_ratio < 0.42:
        mode = "cloudy"
        sky_bands = ("#527EA3", "#6B98BD", "#8BB4D4", "#AFCDE3", "#CFE1EE")
        hill_far, hill_mid, hill_near, hill_stripe = "#5E8B63", "#4D8247", "#376634", "#649956"
        title_col, sub_col = "#1E293B", "#334155"
        panel_base, panel_glint, panel_frame, line_col = "#1C3554", "#5DADE2", "#CBD5E1", "#1E293B"
    elif amb_temp >= 35.0 or mod_temp >= 60.0:
        mode = "heat"
        sky_bands = ("#D97724", "#E68A2E", "#F5B041", "#F8C868", "#FDE09E")
        hill_far, hill_mid, hill_near, hill_stripe = "#B7953B", "#6F8F3D", "#4B6B2B", "#85A349"
        title_col, sub_col = "#1E1613", "#4A3229"
        panel_base, panel_glint, panel_frame, line_col = "#1E3A5F", "#5DADE2", "#E2E8F0", "#1E293B"
    elif is_twilight:
        mode = "twilight"
        sky_bands = ("#3B5B8C", "#7C6E98", "#D98A5F", "#F4B974", "#FDE4A6")
        hill_far, hill_mid, hill_near, hill_stripe = "#8D7B4A", "#587F3E", "#3D622E", "#6C9448"
        title_col, sub_col = "#FFFFFF", "#F1F5F9"
        panel_base, panel_glint, panel_frame, line_col = "#1B3658", "#FBBF24", "#E2E8F0", "#1E293B"
    else:
        mode = "sunny"
        sky_bands = ("#F5B041", "#F8C25C", "#FAD67E", "#FCE6A6", "#FEF3C7")
        hill_far, hill_mid, hill_near, hill_stripe = "#D4A847", "#6FA342", "#487B32", "#84B84E"
        title_col, sub_col = "#1E293B", "#475569"
        panel_base, panel_glint, panel_frame, line_col = "#1D3B60", "#5DADE2", "#E2E8F0", "#1E293B"

    band_h = 68
    band_rects = "".join(
        f'<rect x="-200" y="{idx * band_h}" width="880" height="{band_h + 2}" fill="{col}"/>'
        for idx, col in enumerate(sky_bands)
    )

    if mode == "night":
        n_prog = min(1.0, max(0.0, ((frac_hr - 18.5) % 24.0) / 11.5))
        mx = int(round(92 + n_prog * 296))
        my = int(round(142 - math.sin(math.pi * n_prog) * 60))
        stars = ((46,92,3),(104,112,3),(164,86,4),(226,108,3),(284,82,4),(342,118,3),(416,94,3),(398,168,3),(296,156,3),(194,152,3),(74,164,3),(434,138,3))
        celestial = "".join(
            f'<rect x="{sx}" y="{sy}" width="{sz}" height="{sz}" fill="#FDE68A" opacity="0.9"/>'
            for sx, sy, sz in stars
        ) + (
            f'<rect x="{mx}" y="{my}" width="34" height="34" fill="#FDE68A"/>'
            f'<rect x="{mx - 5}" y="{my + 5}" width="44" height="24" fill="#FDE68A"/>'
            f'<rect x="{mx + 5}" y="{my - 5}" width="24" height="44" fill="#FDE68A"/>'
            f'<rect x="{mx + 11}" y="{my - 2}" width="28" height="28" fill="#111F33"/>'
            f'<rect x="{mx + 15}" y="{my - 5}" width="24" height="26" fill="#111F33"/>'
        )
    else:
        d_prog = min(1.0, max(0.0, (frac_hr - 6.0) / 12.5))
        scx = int(round(84.0 + d_prog * 312.0))
        scy = int(round(212.0 - math.sin(math.pi * d_prog) * 124.0))
        sun_core = "#FFFBEB" if mode == "sunny" else ("#FEF3C7" if mode in ("heat", "twilight") else "#F8FAFC")
        sun_halo = "#FDE68A" if mode == "sunny" else ("#F59E0B" if mode in ("heat", "twilight") else "#E2E8F0")
        ray_op = "0.0" if irrad <= 1e-4 else ("0.22" if mode not in ("cloudy", "twilight") else "0.12")
        clouds = (
            f'<rect x="{scx - 58}" y="{scy + 12}" width="92" height="20" fill="#E2E8F0"/>'
            f'<rect x="{scx - 42}" y="{scy - 2}" width="54" height="16" fill="#F8FAFC"/>'
            '<rect x="188" y="142" width="74" height="15" fill="#E2E8F0" opacity="0.9"/>'
            if mode == "cloudy" else ""
        )
        celestial = (
            f'<polygon points="{scx},{scy} {scx - 180},0 {scx - 110},0" fill="{sun_core}" opacity="{ray_op}"/>'
            f'<polygon points="{scx},{scy} -120,{scy + 20} -120,{scy + 84}" fill="{sun_core}" opacity="{ray_op}"/>'
            f'<polygon points="{scx},{scy} 600,{scy + 40} 600,{scy + 104}" fill="{sun_core}" opacity="{ray_op}"/>'
            f'<rect x="{scx - 30}" y="{scy - 30}" width="60" height="60" fill="{sun_halo}" opacity="0.45"/>'
            f'<rect x="{scx - 22}" y="{scy - 22}" width="44" height="44" fill="{sun_halo}"/>'
            f'<rect x="{scx - 16}" y="{scy - 16}" width="32" height="32" fill="{sun_core}"/>'
            + clouds
        )

    landscape = (
        f'<polygon points="-200,312 64,284 144,290 224,312 312,286 402,272 680,296 680,900 -200,900" fill="{hill_far}"/>'
        f'<polygon points="270,318 350,290 435,288 680,310 680,336 395,314 310,332" fill="{hill_stripe}" opacity="0.5"/>'
        f'<polygon points="-200,334 92,304 186,310 286,340 382,332 680,362 680,900 -200,900" fill="{hill_mid}"/>'
        f'<polygon points="-200,356 100,328 212,344 316,372 680,390 680,414 300,394 180,366 70,360 -200,380" fill="{hill_stripe}" opacity="0.65"/>'
        f'<polygon points="-200,400 126,384 266,404 396,410 680,430 680,900 -200,900" fill="{hill_near}"/>'
        f'<rect x="28" y="546" width="14" height="9" fill="{hill_mid}"/>'
        f'<rect x="44" y="558" width="18" height="11" fill="{hill_stripe}"/>'
        f'<rect x="424" y="564" width="16" height="9" fill="{hill_mid}"/>'
    )

    def pv_panel(x, y, w, h, skew):
        p1, p2 = f"{x},{y}", f"{x + w},{y - skew}"
        p3, p4 = f"{x + w + 16},{y + h - skew}", f"{x + 16},{y + h}"
        ip1, ip2 = f"{x + 4},{y + 3}", f"{x + w - 2},{y - skew + 3}"
        ip3, ip4 = f"{x + w + 12},{y + h - skew - 3}", f"{x + 18},{y + h - 3}"
        shadow = f'<polygon points="{x + 10},{y + h + 10} {x + w + 12},{y + h - skew + 8} {x + w + 20},{y + h - skew + 14} {x + 16},{y + h + 16}" fill="#0D141D" opacity="0.30"/>'
        lx1, ly1 = x + 20, y + h - 1
        lx2, ly2 = x + w - 6, y + h - skew - 1
        legs = (
            f'<rect x="{lx1}" y="{ly1}" width="4" height="15" fill="#94A3B8"/>'
            f'<rect x="{lx2}" y="{ly2}" width="4" height="14" fill="#94A3B8"/>'
            f'<rect x="{lx1 - 3}" y="{ly1 + 13}" width="10" height="3" fill="#64748B"/>'
            f'<rect x="{lx2 - 3}" y="{ly2 + 12}" width="10" height="3" fill="#64748B"/>'
        )
        grids = "".join(
            f'<line x1="{int(x + 4 + (w - 6) * fr)}" y1="{int(y + 3 - skew * fr)}" '
            f'x2="{int(x + 4 + (w - 6) * fr) + 12}" y2="{int(y + 3 - skew * fr) + h - 6}" '
            'stroke="#9FB3C8" stroke-width="1.1" opacity="0.7"/>'
            for fr in (0.25, 0.5, 0.75)
        )
        mid_line = f'<line x1="{x + 10}" y1="{int(y + h * 0.5)}" x2="{x + w + 6}" y2="{int(y - skew + h * 0.5)}" stroke="#9FB3C8" stroke-width="1.1" opacity="0.7"/>'
        glint = f'<polygon points="{x + 8},{y + 5} {x + 26},{y + 3} {x + 38},{y + h - 5} {x + 20},{y + h - 5}" fill="{panel_glint}" opacity="0.38"/>'
        return shadow + legs + f'<polygon points="{p1} {p2} {p3} {p4}" fill="{panel_frame}" stroke="#1F2D3D" stroke-width="1.5"/>' + f'<polygon points="{ip1} {ip2} {ip3} {ip4}" fill="{panel_base}"/>' + grids + mid_line + glint

    panels = "".join((
        pv_panel(46,396,66,27,8), pv_panel(124,384,66,27,8), pv_panel(202,372,66,27,8),
        pv_panel(64,448,80,33,10), pv_panel(158,434,80,33,10), pv_panel(252,420,80,33,10),
        pv_panel(98,508,96,40,11), pv_panel(210,492,96,40,11), pv_panel(322,476,92,38,11),
    ))

    out_label = f"Output: {predicted_kw:,.1f} kW"
    sun_label = f"Sunlight: {irrad:.2f} kW/m²"
    pill_bg = theme["card"]
    callouts = (
        f'<polyline points="160,398 182,326 206,326" fill="none" stroke="{line_col}" stroke-width="1.8"/>'
        f'<rect x="156" y="394" width="7" height="7" fill="{theme["accent"]}" stroke="{theme["canvas"]}" stroke-width="1.5"/>'
        f'<rect x="206" y="309" width="186" height="32" rx="5" fill="{pill_bg}" fill-opacity="0.96" stroke="{theme["accent"]}" stroke-width="1.8"/>'
        f'<text x="218" y="329" fill="{theme["accent_text"]}" font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="700">{out_label}</text>'
        f'<polyline points="268,518 282,576 294,576" fill="none" stroke="{line_col}" stroke-width="1.8"/>'
        f'<rect x="264" y="514" width="7" height="7" fill="{theme["secondary"]}" stroke="{theme["canvas"]}" stroke-width="1.5"/>'
        f'<rect x="294" y="560" width="154" height="32" rx="5" fill="{pill_bg}" fill-opacity="0.96" stroke="{theme["secondary"]}" stroke-width="1.8"/>'
        f'<text x="305" y="580" fill="{theme["text"]}" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600">{sun_label}</text>'
    )
    header_svg = (
        f'<text x="28" y="42" fill="{title_col}" font-family="Plus Jakarta Sans, sans-serif" font-size="18.5" font-weight="800" letter-spacing="0.3">VOLTCAST TELEMETRY</text>'
        f'<text x="28" y="62" fill="{sub_col}" font-family="JetBrains Mono, monospace" font-size="10.8" font-weight="600" letter-spacing="0.9">PLANT 1 · {time_str} HRS · {amb_temp:.1f}°C AIR</text>'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 640" width="100%" height="100%" '
        f'preserveAspectRatio="xMidYMin meet" style="display:block; width:100%; height:100%; background:{hill_near};" shape-rendering="crispEdges">'
        + band_rects + celestial + landscape + panels + header_svg + callouts + "</svg>"
    )

def build_cycle_curve_svg(curve_kw, active_idx, time_str, active_kw, irrad, theme, is_night=False):
    w,h=560,212; pad_l,pad_r,pad_t,pad_b=50,18,14,30; plot_w=w-pad_l-pad_r; plot_h=h-pad_t-pad_b
    y_max=max(PEAK_PLANT_CAPACITY_KW*1.08,max(curve_kw)*1.12,5000)
    sx=lambda idx:pad_l+(idx/95)*plot_w
    sy=lambda val:pad_t+plot_h-(min(val,y_max)/y_max)*plot_h
    step_pts=[]
    for idx,val in enumerate(curve_kw):
        px,py=sx(idx),sy(val)
        if idx>0: step_pts.append(f"{px:.1f},{sy(curve_kw[idx-1]):.1f}")
        step_pts.append(f"{px:.1f},{py:.1f}")
    poly=" ".join(step_pts); area=f"{sx(0):.1f},{sy(0):.1f} {poly} {sx(95):.1f},{sy(0):.1f}"
    grid=""
    for tick_v in(0,10000,20000,30000):
        gy=sy(tick_v); lbl=f"{tick_v//1000}k" if tick_v>0 else "0"
        grid+=f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w-pad_r}" y2="{gy:.1f}" stroke="{theme["grid"]}" stroke-width="1"/><text x="{pad_l-8}" y="{gy+3.5:.1f}" text-anchor="end" fill="{theme["muted"]}" font-size="10.5">{lbl}</text>'
    xt=""
    for tick_idx,tick_lbl in((0,"00:00"),(24,"06:00"),(48,"12:00"),(72,"18:00"),(95,"24:00")):
        gx=sx(tick_idx); xt+=f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{pad_t+plot_h}" stroke="{theme["grid"]}"/><text x="{gx:.1f}" y="{h-8}" text-anchor="middle" fill="{theme["muted"]}" font-size="10.5">{tick_lbl}</text>'
    ax,ay=sx(active_idx),sy(active_kw); diamond=f"{ax:.1f},{ay-6.5:.1f} {ax+6.5:.1f},{ay:.1f} {ax:.1f},{ay+6.5:.1f} {ax-6.5:.1f},{ay:.1f}"
    night=""
    if irrad<=1e-4:
        bx,by=pad_l+plot_w*.5,pad_t+plot_h*.48
        zero_msg = "No sunlight simulated — Night Standby active" if is_night else "Zero irradiance — Heavy Overcast Daytime"
        night=f'<rect x="{bx-138:.1f}" y="{by-15:.1f}" width="276" height="30" rx="5" fill="{theme["card"]}" stroke="{theme["border"]}"/><text x="{bx:.1f}" y="{by+4:.1f}" text-anchor="middle" fill="{theme["muted"]}" font-size="11.5">{zero_msg}</text>'
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%"><rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="{theme["plot_bg"]}" stroke="{theme["border"]}"/>{grid}{xt}<polygon points="{area}" fill="{theme["accent"]}" fill-opacity="0.18"/><polyline points="{poly}" fill="none" stroke="{theme["accent"]}" stroke-width="2.3"/><line x1="{ax:.1f}" y1="{sy(0):.1f}" x2="{ax:.1f}" y2="{ay:.1f}" stroke="{theme["alert"]}" stroke-dasharray="3 3"/><polygon points="{diamond}" fill="{theme["alert"]}" stroke="{theme["card"]}"/><title>Selected ({time_str}) — {active_kw:,.1f} kW</title>{night}</svg>'


def inject_theme_css(theme, emit_ripple, ripple_id):
    ripple_css = ""
    ripple_div = ""
    if emit_ripple:
        rid = str(ripple_id)
        rbg = theme["ripple_bg"]
        ripple_css = ("@keyframes vcRipple" + rid + "{0%{clip-path:circle(0% at 28% 45%);opacity:.88}" "60%{opacity:.42}100%{clip-path:circle(150% at 28% 45%);opacity:0}}" "#vc-ripple-" + rid + "{position:fixed;inset:0;pointer-events:none;z-index:9999;background:" + rbg + ";animation:vcRipple" + rid + " .55s cubic-bezier(.22,1,.36,1) forwards}")
        ripple_div = '<div id="vc-ripple-' + rid + '" aria-hidden="true"></div>'

    track_col = "#D4C19C" if theme["is_light"] else "#2D4059"
    css = """
    <style>
    header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],#MainMenu,footer{display:none!important;height:0!important}
    html,body,[data-testid="stAppViewContainer"],[data-testid="stAppViewBlockContainer"],.stApp{background-color:__CANVAS__!important;color:__TEXT__!important;font-family:'Inter',-apple-system,BlinkMacSystemFont,sans-serif!important}
    section[data-testid="stMain"] [data-testid="stMainBlockContainer"],[data-testid="stMainBlockContainer"],.block-container{padding-top:1.25rem!important;padding-bottom:1.75rem!important;padding-left:2.2rem!important;padding-right:2.2rem!important;max-width:1280px!important;margin:0 auto!important}
    [data-testid="stMarkdownContainer"] p{margin-bottom:0!important}
    [data-testid="stVerticalBlock"]{gap:.9rem!important}[data-testid="stHorizontalBlock"]{gap:.9rem!important}
    .st-key-ctrl_time_card [data-testid="stVerticalBlock"],.st-key-ctrl_sun_card [data-testid="stVerticalBlock"],.st-key-ctrl_temp_card [data-testid="stVerticalBlock"],.st-key-ctrl_noct_card [data-testid="stVerticalBlock"],.st-key-cycle_curve_card [data-testid="stVerticalBlock"]{gap:.2rem!important}
    __RIPPLE__
    .top-nav-shell{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:1rem;background:__NAVBG__;border:2px solid __BORDER__;border-radius:8px;padding:1.42rem 1.55rem;margin-bottom:1.15rem;box-shadow:0 3px 0 __SHADOW__}
    .nav-left,.nav-right{display:flex;align-items:center}.nav-left{justify-content:flex-start}.nav-right{justify-content:flex-end}
    .nav-logo-box{display:flex;align-items:center;justify-content:center;width:44px;height:44px;border-radius:8px;border:2px solid __BORDER__;background:__NAVBTN__;box-shadow:0 2px 0 __SHADOW__;flex-shrink:0}
    .nav-center{display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;gap:.76rem;margin:0 auto}
    .nav-title{display:inline-flex;align-items:center;justify-content:center;gap:.72rem;font-family:'Outfit','Plus Jakarta Sans',sans-serif;font-size:1.42rem;line-height:1.12;text-transform:uppercase;white-space:nowrap}
    .nav-title-accent{font-weight:800;letter-spacing:.15em;color:__ACCENTTEXT__}
    .nav-title-pipe{color:__BORDER__;font-weight:400;font-size:1.28rem;line-height:1}
    .nav-title-main{font-weight:600;letter-spacing:.11em;color:__TEXT__}
    .nav-rule{width:360px;max-width:82vw;height:1.5px;background:__BORDER__;border-radius:2px;opacity:.92}
    .nav-members{display:inline-flex;align-items:center;justify-content:center;gap:.68rem;font-family:'Plus Jakarta Sans','Inter',sans-serif;font-size:.74rem;font-weight:700;letter-spacing:.13em;text-transform:uppercase;color:__MUTED__;line-height:1.2;white-space:nowrap}
    .nav-pipe{color:__ACCENTTEXT__;font-weight:700;opacity:.8}
    @media(max-width:820px){.top-nav-shell{grid-template-columns:1fr;justify-items:center;gap:.65rem}.nav-left,.nav-right{justify-content:center}}
    .st-key-main_grid [data-testid="stHorizontalBlock"]:first-of-type{align-items:stretch!important;gap:1.15rem!important}
    .solar-scene-frame{position:relative;flex:1 1 auto!important;width:100%;height:782px!important;min-height:782px;border:2px solid __BORDER__;border-radius:8px;overflow:hidden;background:__CARD__;box-shadow:0 3px 0 __SHADOW__;box-sizing:border-box}.solar-scene-frame svg{position:absolute!important;inset:0!important;width:100%!important;height:100%!important;display:block!important}
    @media(max-width:820px){.solar-scene-frame{min-height:460px}}
    .st-key-ctrl_kpi1,.st-key-ctrl_kpi2,.st-key-ctrl_time_card,.st-key-ctrl_sun_card,.st-key-ctrl_temp_card,.st-key-ctrl_noct_card,.st-key-cycle_curve_card{background:__CARD__!important;border:2px solid __BORDER__!important;border-radius:8px!important;padding:.85rem 1.1rem!important;box-shadow:0 3px 0 __SHADOW__!important;margin:0!important;box-sizing:border-box!important}
    .kpi-inner{height:88px;display:flex;flex-direction:column;justify-content:space-between}.kpi-inner-row{height:88px;display:flex;align-items:center;justify-content:space-between;gap:.6rem}
    .pixel-card-label{font-family:'JetBrains Mono',monospace;font-size:.72rem;font-weight:600;letter-spacing:.05em;text-transform:uppercase;color:__MUTED__;white-space:nowrap}.kpi-row{display:flex;align-items:baseline;white-space:nowrap}.kpi-hero-num{font-family:'Plus Jakarta Sans',sans-serif;font-size:1.96rem;font-weight:800;color:__ACCENTTEXT__;line-height:1.06}.kpi-num{font-family:'Plus Jakarta Sans',sans-serif;font-size:1.74rem;font-weight:700;color:__TEXT__;line-height:1.08}.mono-unit{font-family:'JetBrains Mono',monospace;font-size:.88rem;font-weight:600;margin-left:.34rem}.pixel-kpi-sub{font-size:.80rem;color:__MUTED__;white-space:nowrap}
    .ctrl-header{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:.08rem}.ctrl-title{font-size:.84rem;font-weight:600;color:__MUTED__}.ctrl-readout{font-family:'JetBrains Mono',monospace;font-size:.88rem;font-weight:600;color:__TEXT__;white-space:nowrap}
    .slider-bounds{display:flex;justify-content:space-between;align-items:center;margin-top:-.18rem;font-family:'JetBrains Mono',monospace;font-size:.71rem;font-weight:600;color:__MUTED__;opacity:.92}.dim-lock{opacity:.42;transition:opacity .2s ease}
    .page-footer{margin-top:1.15rem;padding:.72rem 1.25rem;background:__NAVBG__;border:2px solid __BORDER__;border-radius:8px;box-shadow:0 3px 0 __SHADOW__;text-align:center;font-family:'JetBrains Mono',monospace;font-size:.76rem;font-weight:600;color:__MUTED__;letter-spacing:.03em}
    [data-testid="stSliderThumbValue"],[data-testid="stSliderTickBar"],[data-testid="stTickBar"]{display:none!important}
    [data-testid="stSlider"] [data-baseweb="slider"]>div>div{height:7px!important;border-radius:999px!important;background-color:__TRACK__!important}[data-testid="stSlider"] [data-baseweb="slider"]>div>div>div:first-child{height:7px!important;border-radius:999px!important;background:__ACCENT__!important}[data-testid="stSlider"] [role="slider"]{background:__ACCENT__!important;border:2px solid __PRIMARYBORDER__!important;width:18px!important;height:18px!important;border-radius:4px!important}
    [data-testid="stCheckbox"] label,[data-testid="stCheckbox"] p{color:__TEXT__!important;font-size:.83rem!important;font-weight:500!important}
    [data-testid="stCheckbox"] label>div:first-of-type,label[data-baseweb="checkbox"]>div:first-of-type{background-color:__TRACK__!important;border:1.5px solid __MUTED__!important}
    [data-testid="stElementContainer"]:has(iframe[height="0"]){display:none!important;height:0!important;margin:0!important}
    .st-key-ctrl_kpi1{border-color:__ACCENT__!important}
    .pixel-status-badge{display:inline-block;font-family:'JetBrains Mono',monospace;font-size:.72rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase;padding:.28rem .68rem;border-radius:5px;white-space:nowrap;box-shadow:0 2px 0 __SHADOW__}
    .badge-normal{background:__SECONDARYSOFT__;color:__SECONDARY__;border:1.5px solid __SECONDARY__}
    .badge-night{background:__CARDALT__;color:__MUTED__;border:1.5px solid __BORDER__}
    .badge-alert{background:__ALERTSOFT__;color:__ALERTTEXT__;border:1.5px solid __ALERT__}
    [data-testid="stSlider"]:has(input:disabled),[data-testid="stSlider"]:has([aria-disabled="true"]),[data-testid="stSlider"]:has([disabled]){opacity:.38!important;filter:grayscale(100%)!important;pointer-events:none!important}
    [data-testid="stSlider"]:has(input:disabled) [role="slider"],[data-testid="stSlider"]:has([aria-disabled="true"]) [role="slider"]{background:#94A3B8!important;border-color:#64748B!important;box-shadow:none!important}
    .nav-left{gap:.62rem!important}
    .nav-tab-btn{display:flex;align-items:center;justify-content:center;width:44px;height:44px;border-radius:8px;border:2px solid __BORDER__;background:__NAVBTN__;box-shadow:0 2px 0 __SHADOW__;cursor:pointer;padding:0;flex-shrink:0;outline:none;transition:transform .16s cubic-bezier(.22,1,.36,1),border-color .18s ease,box-shadow .18s ease,background-color .18s ease}
    .nav-tab-btn:hover{border-color:__ACCENT__;transform:translateY(-1px)}
    .nav-tab-btn:active{transform:translateY(1px);box-shadow:0 1px 0 __SHADOW__}
    .nav-tab-btn.active{border-color:__ACCENT__;background:__CARD__;box-shadow:0 2px 0 __SHADOW__,0 0 0 3px __ACCENTSOFT__}
    @keyframes vcTabFade{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:translateY(0)}}
    .vc-tab-anim{animation:vcTabFade .22s cubic-bezier(.22,1,.36,1) forwards}
    #vc-ai-blank-tab{display:none;width:100%;min-height:782px;box-sizing:border-box}
    .ai-tab-grid{display:grid;grid-template-columns:1fr 1fr;gap:1.15rem;height:inherit;min-height:inherit;box-sizing:border-box}
    @media(max-width:820px){.ai-tab-grid{grid-template-columns:1fr}}
    .ai-scene-card,.ai-chat-card{background:__CARD__;border:2px solid __BORDER__;border-radius:8px;box-shadow:0 3px 0 __SHADOW__;overflow:hidden;box-sizing:border-box;height:inherit;min-height:inherit}
    .ai-scene-card{position:relative}.ai-scene-card svg{position:absolute;inset:0;width:100%;height:100%;display:block}
    @media(max-width:820px){.ai-scene-card{min-height:460px}}
    .ai-chat-card{display:flex;flex-direction:column;justify-content:space-between;padding:1.15rem 1.25rem;gap:1rem}
    .ai-chat-top{display:flex;align-items:center;justify-content:space-between;padding-bottom:.85rem;border-bottom:2px solid __BORDER__}
    .ai-top-dots{display:flex;gap:.4rem;align-items:center}
    .ai-dot-a,.ai-dot-b{width:9px;height:9px;border-radius:2px;display:inline-block}
    .ai-dot-a{background:__ACCENT__}.ai-dot-b{background:__SECONDARY__}
    .ai-top-bar{width:120px;height:8px;border-radius:4px;background:__BORDER__}
    .ai-chat-stream{display:flex;flex-direction:column;justify-content:center;gap:1.15rem;flex:1 1 auto;padding:.5rem 0}
    .ai-msg-row{display:flex;align-items:flex-end;gap:.7rem}
    .ai-msg-user{justify-content:flex-end}
    .ai-av{width:36px;height:36px;border-radius:7px;border:2px solid __BORDER__;background:__NAVBTN__;box-shadow:0 2px 0 __SHADOW__;display:flex;align-items:center;justify-content:center;flex-shrink:0}
    .ai-av-user{border-color:__ACCENT__;background:__ACCENTSOFT__}
    .ai-bubble{display:flex;flex-direction:column;gap:.48rem;padding:.85rem 1rem;border-radius:8px;border:2px solid __BORDER__;box-shadow:0 2px 0 __SHADOW__}
    .ai-bubble-bot{background:__NAVBG__;width:290px;max-width:72vw}
    .ai-bubble-usr{background:__ACCENTSOFT__;border-color:__ACCENT__;width:240px;max-width:65vw}
    .ai-line{height:8px;border-radius:4px;background:__BORDER__}
    .usr-line{background:__ACCENT__;opacity:.45}
    .w-xl{width:230px}.w-lg{width:195px}.w-md{width:140px}.w-sm{width:92px}
    .ai-mini-bars{display:flex;align-items:flex-end;gap:.32rem;height:28px;padding:.35rem .5rem;border-radius:5px;background:__CARD__;border:1.5px solid __BORDER__;width:fit-content}
    .ai-mini-bars span{width:8px;border-radius:2px;display:inline-block;background:__SECONDARY__}
    .ai-mini-bars .b1{height:9px}.ai-mini-bars .b2{height:15px}.ai-mini-bars .b3{height:21px;background:__ACCENT__}.ai-mini-bars .b4{height:13px}
    .ai-typing{width:fit-content;flex-direction:row;align-items:center;gap:.38rem;padding:.72rem .95rem}
    @keyframes vcPulseDot{from{opacity:.28;transform:translateY(0)}to{opacity:1;transform:translateY(-3px)}}
    .t-dot{width:7px;height:7px;border-radius:2px;background:__SECONDARY__;display:inline-block;animation:vcPulseDot .55s ease-in-out infinite alternate}
    .t-dot.d2{animation-delay:.18s}.t-dot.d3{animation-delay:.36s}
    .ai-chat-dock{display:flex;align-items:center;gap:.65rem;padding-top:.85rem;border-top:2px solid __BORDER__}
    .ai-input-mock{flex:1 1 auto;height:42px;border-radius:7px;border:2px solid __BORDER__;background:__NAVBG__;display:flex;align-items:center;padding:0 .9rem}
    @keyframes vcBlink{from{opacity:1}to{opacity:.15}}
    .ai-caret{width:2px;height:18px;background:__ACCENT__;display:inline-block;animation:vcBlink .8s ease-in-out infinite alternate}
    .ai-send-mock{width:42px;height:42px;border-radius:7px;border:2px solid __PRIMARYBORDER__;background:__ACCENT__;box-shadow:0 2px 0 __SHADOW__;display:flex;align-items:center;justify-content:center;flex-shrink:0}
    </style>
    """
    replacements={"__RIPPLE__":ripple_css,"__CANVAS__":theme["canvas"],"__TEXT__":theme["text"],"__MUTED__":theme["muted"],"__NAVBG__":theme["nav_bg"],"__BORDER__":theme["border"],"__SHADOW__":theme["shadow"],"__NAVBTN__":theme["nav_btn_bg"],"__ACCENTTEXT__":theme["accent_text"],"__ACCENTSOFT__":theme["accent_soft"],"__CARD__":theme["card"],"__ACCENT__":theme["accent"],"__SECONDARYSOFT__":theme["secondary_soft"],"__SECONDARY__":theme["secondary"],"__CARDALT__":theme["card_alt"],"__ALERTSOFT__":theme["alert_soft"],"__ALERTTEXT__":theme["alert_text"],"__ALERT__":theme["alert"],"__PRIMARYBORDER__":theme["primary_border"],"__TRACK__":track_col}
    for key,value in replacements.items(): css=css.replace(key,value)
    render_html(css+ripple_div)
render_html(
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700'
    '&family=JetBrains+Mono:wght@500;600;700'
    '&family=Outfit:wght@600;700;800'
    '&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap" rel="stylesheet">'
)

init_state()
net,x_mean,x_scale,y_mean,y_scale=load_engine()
time_str = str(st.session_state["hg_time"])
hh_str, mm_str = time_str.split(":")
frac_hour = int(hh_str) + int(mm_str) / 60.0
active_slot_idx = TIME_SLOTS.index(time_str)

max_sun_cap = solar_clear_sky_limit(frac_hour)
is_night_hour = max_sun_cap <= 0.0
if is_night_hour:
    st.session_state["hg_irrad"] = 0.0
    irrad = 0.0
else:
    if float(st.session_state["hg_irrad"]) > max_sun_cap:
        st.session_state["hg_irrad"] = max_sun_cap
    irrad = float(st.session_state["hg_irrad"])
    st.session_state["hg_sky_ratio"] = min(1.0, max(0.0, irrad / max_sun_cap))

sky_clarity = float(st.session_state.get("hg_sky_ratio", 0.74))
amb_temp = float(st.session_state["hg_amb"])
use_noct = bool(st.session_state["hg_noct"])
mod_temp = estimate_noct_temp(amb_temp, irrad) if use_noct else float(st.session_state["hg_mod"])
if use_noct:
    st.session_state["hg_mod"] = min(75.0, max(15.0, round(mod_temp * 2.0) / 2.0))

is_night = is_night_hour
theme_key = "night" if is_night else ("heat" if (irrad > 1e-4 and (amb_temp >= 35 or mod_temp >= 60)) else "day")
theme = THEMES[theme_key]
emit_ripple = False
if st.session_state["prev_theme"] is not None and st.session_state["prev_theme"] != theme_key:
    st.session_state["ripple_seq"] += 1
    emit_ripple = True
st.session_state["prev_theme"] = theme_key
inject_theme_css(theme, emit_ripple, int(st.session_state["ripple_seq"]))

eff_clarity = 0.0 if (not is_night_hour and irrad <= 1e-4) else sky_clarity
predicted_kw, curve_kw = run_fast_forecast_batch(
    net, x_mean, x_scale, y_mean, y_scale,
    (irrad, amb_temp, mod_temp, frac_hour), eff_clarity, amb_temp, mod_temp, use_noct
)
pct_capacity = predicted_kw / PEAK_PLANT_CAPACITY_KW * 100.0
render_html(
    f"""
    <div class="top-nav-shell">
        <div class="nav-left">
            <button type="button" id="vc-tab-dash" class="nav-tab-btn active" title="Solar Power Forecaster">{logo_svg(theme)}</button>
            <button type="button" id="vc-tab-ai" class="nav-tab-btn" title="AI Assistant">{ai_icon_svg(theme)}</button>
        </div>
        <div class="nav-center">
            <div class="nav-title">
                <span class="nav-title-accent">VOLTCAST</span>
                <span class="nav-title-pipe">|</span>
                <span class="nav-title-main">SOLAR PV POWER FORECASTER</span>
            </div>
            <div class="nav-rule"></div>
            <div class="nav-members">
                <span>BOEY ZHONG HAN</span>
                <span class="nav-pipe">|</span>
                <span>KOK KAR LEONG</span>
                <span class="nav-pipe">|</span>
                <span>LOO JIA JUN</span>
            </div>
        </div>
        <div class="nav-right"><span class="pixel-status-badge {theme['status_cls']}">{html.escape(theme['status_label'])}</span></div>
    </div>
    """
)
with st.container(key="main_grid"):
    left_col, right_col = st.columns((1.0, 1.0), gap="medium")
    with left_col:
        scene_svg = build_solar_scene_svg(predicted_kw, irrad, amb_temp, mod_temp, time_str, is_night, theme)
        render_html(f'<div class="solar-scene-frame">{scene_svg}</div>')
    with right_col:
        kpi1, kpi2 = st.columns(2, gap="small")
        with kpi1:
            zero_cap_lbl = "0.0% capacity (Night Standby)" if is_night else "0.0% capacity (Heavy Overcast)"
            cap_note = f"{pct_capacity:.1f}% of 29.0 MW capacity" if predicted_kw > 0.0 else zero_cap_lbl
            with st.container(key="ctrl_kpi1"):
                render_html(f'''<div class="kpi-inner"><div class="pixel-card-label">Predicted Power Generated</div><div class="kpi-row"><span class="kpi-hero-num">{predicted_kw:,.1f}</span><span class="mono-unit" style="color:{theme['accent_text']};">kW</span></div><div class="pixel-kpi-sub">{html.escape(cap_note)}</div></div>''')
        with kpi2:
            thermo = thermometer_svg(mod_temp, theme)
            temp_delta = max(0.0, mod_temp - amb_temp)
            temp_sub = (
                f"+{temp_delta:.1f} °C above air temperature"
                if temp_delta > 0.05
                else f"Ambient air temperature equilibrium ({amb_temp:.1f} °C)"
            )
            with st.container(key="ctrl_kpi2"):
                render_html(
                    f"""
                    <div class="kpi-inner-row">
                        <div style="display:flex; flex-direction:column; justify-content:space-between; height:100%; min-width:0;">
                            <div class="pixel-card-label">Panel Temperature</div>
                            <div class="kpi-row">
                                <span class="kpi-num">{mod_temp:.1f}</span>
                                <span class="mono-unit" style="color:{theme['muted']};">&deg;C</span>
                            </div>
                            <div class="pixel-kpi-sub">{html.escape(temp_sub)}</div>
                        </div>
                        {thermo}
                    </div>
                    """
                )
        with st.container(key="ctrl_time_card"):
            render_html(f'<div class="ctrl-header"><span class="ctrl-title">Time of Day</span><span class="ctrl-readout">{time_str}</span></div>')
            st.select_slider("Time of Day", options=TIME_SLOTS, key="hg_time", on_change=on_time_change, label_visibility="collapsed")
            render_html('<div class="slider-bounds"><span>00:00</span><span>23:45</span></div>')
        c_sun, c_temp = st.columns(2, gap="small")
        with c_sun:
            sun_dim = " dim-lock" if is_night_hour else ""
            s_max = max_sun_cap if not is_night_hour else 1.25
            b_lbl = f"Max {max_sun_cap:.2f} kW/m²" if not is_night_hour else "Night Locked (0.00)"
            with st.container(key="ctrl_sun_card"):
                render_html(f'<div class="ctrl-header{sun_dim}"><span class="ctrl-title">Sunlight Irradiance</span><span class="ctrl-readout">{irrad:.2f} kW/m²</span></div>')
                st.slider("Sunlight Irradiance", min_value=0.00, max_value=float(s_max), step=0.01, key="hg_irrad", disabled=is_night_hour, on_change=on_irrad_change, label_visibility="collapsed")
                render_html(f'<div class="slider-bounds{sun_dim}"><span>0.00 kW/m²</span><span>{html.escape(b_lbl)}</span></div>')
        with c_temp:
            with st.container(key="ctrl_temp_card"):
                render_html(f'<div class="ctrl-header"><span class="ctrl-title">Ambient Air Temperature</span><span class="ctrl-readout">{amb_temp:.1f} °C</span></div>')
                st.slider("Ambient Air Temp", min_value=15.0, max_value=45.0, step=0.5, key="hg_amb", label_visibility="collapsed")
                render_html('<div class="slider-bounds"><span>15.0 °C</span><span>45.0 °C</span></div>')
        with st.container(key="ctrl_noct_card"):
            st.toggle("Auto-calculate panel temperature from sunlight and air temperature (NOCT physics)", key="hg_noct")
            dim_cls = " dim-lock" if use_noct else ""
            panel_slider_val = mod_temp if use_noct else float(st.session_state["hg_mod"])
            render_html(
                f'<div class="ctrl-header{dim_cls}" style="margin-top:0.25rem;">'
                f'<span class="ctrl-title">Manual Panel Temperature</span>'
                f'<span class="ctrl-readout">{panel_slider_val:.1f} °C</span></div>'
            )
            st.slider("Manual Panel Temperature", min_value=15.0, max_value=75.0, step=0.5, key="hg_mod", disabled=use_noct, label_visibility="collapsed")
            render_html(f'<div class="slider-bounds{dim_cls}"><span>15.0 °C</span><span>75.0 °C</span></div>')
        with st.container(key="cycle_curve_card"):
            render_html('<div class="ctrl-header" style="margin-bottom:0.4rem"><span class="pixel-card-label">24-Hour Power Generation Curve</span>'+f'<span class="ctrl-readout" style="font-size:0.78rem;color:{theme["muted"]}">Selected: {time_str} ({predicted_kw:,.1f} kW)</span></div>'+build_cycle_curve_svg(curve_kw,active_slot_idx,time_str,predicted_kw,irrad,theme,is_night))
# Blank AI Assistant Tab Canvas (Hidden Until AI Icon Clicked; Height Frozen to Match Dashboard)
render_html(f'<div id="vc-ai-blank-tab">{build_ai_assistant_tab_html(theme)}</div>')

# Unfixed Academic Footer Below Workspace
render_html(
    '<div class="page-footer">'
    'SMJE 3203 Artificial Intelligence (MJIIT, UTM &middot; Sem I 2026/2027)'
    '</div>'
)

# Smooth Zero-Reload Tab Transition + Pixel-Exact Height Lock
components.html(
    """<script>
    (function(){
        const d = window.parent.document;
        function sync(){
            const s = d.querySelector('.solar-scene-frame');
            const c = d.querySelector('.st-key-cycle_curve_card');
            const k = d.querySelector('.st-key-ctrl_kpi1');
            const ai = d.getElementById('vc-ai-blank-tab');
            if(s && c && k && window.parent.innerWidth > 820){
                const h = Math.round(c.getBoundingClientRect().bottom - k.getBoundingClientRect().top);
                if(h > 400){
                    if(Math.abs(s.offsetHeight - h) > 1){ s.style.height = h + 'px'; }
                    window.parent.__vcFrozenH = h;
                }
            }
            if(ai && window.parent.__vcFrozenH){
                ai.style.height = window.parent.__vcFrozenH + 'px';
                ai.style.minHeight = window.parent.__vcFrozenH + 'px';
            }
        }
        function switchTab(tab, animate){
            const grid = d.querySelector('.st-key-main_grid');
            const ai = d.getElementById('vc-ai-blank-tab');
            const bDash = d.getElementById('vc-tab-dash');
            const bAi = d.getElementById('vc-tab-ai');
            if(!grid || !ai || !bDash || !bAi) return;
            if(tab === 'ai'){
                sync();
                grid.style.display = 'none';
                ai.style.display = 'block';
                if(animate){ ai.classList.remove('vc-tab-anim'); void ai.offsetWidth; ai.classList.add('vc-tab-anim'); }
                bAi.classList.add('active');
                bDash.classList.remove('active');
            } else {
                ai.style.display = 'none';
                grid.style.display = '';
                if(animate){ grid.classList.remove('vc-tab-anim'); void grid.offsetWidth; grid.classList.add('vc-tab-anim'); }
                bDash.classList.add('active');
                bAi.classList.remove('active');
                setTimeout(sync, 20);
            }
            window.parent.__vcTab = tab;
        }
        const bDash = d.getElementById('vc-tab-dash');
        const bAi = d.getElementById('vc-tab-ai');
        if(bDash && bAi){
            bDash.onclick = function(){ if(window.parent.__vcTab !== 'dash') switchTab('dash', true); };
            bAi.onclick = function(){ if(window.parent.__vcTab !== 'ai') switchTab('ai', true); };
            switchTab(window.parent.__vcTab || 'dash', false);
        }
        sync(); setTimeout(sync, 60); setTimeout(sync, 200);
        if(!window.parent.__vcSync){ window.parent.addEventListener('resize', sync); window.parent.__vcSync = true; }
    })();
    </script>""",
    height=0,
)
