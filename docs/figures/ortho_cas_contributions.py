#!/usr/bin/env python3
"""Generate publication-quality ORTHO-CAS architecture diagram showing
what is reused vs. what is new (AI City Challenge 2026 Track 4).

Outputs:
    docs/figures/ortho_cas_contributions.png (2400 x 1680 px, 200 dpi, white bg)
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

# ---------------------------------------------------------------------------
# Typography & global style (1 data unit == 1 true inch)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica Neue"],
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})

# ---------------------------------------------------------------------------
# Color palette (accessible high-contrast neutral grey + deep teal system)
# ---------------------------------------------------------------------------
C_BG = "#FFFFFF"
C_PANEL_BG = "#F8FAFC"
C_PANEL_EDGE = "#CBD5E1"
C_PANEL_HDR = "#0F172A"
C_PANEL_SUB = "#475569"

# Reused existing method (neutral cool grey, dark slate text)
C_REUSED_BG = "#E5E9F0"
C_REUSED_EDGE = "#7C8A9E"
C_REUSED_TXT = "#1E293B"

# Our contribution (deep teal, crisp white text — >6:1 contrast)
C_CONTRIB_BG = "#0D6E66"
C_CONTRIB_EDGE = "#084C46"
C_CONTRIB_TXT = "#FFFFFF"

# Our engineering / analysis (light teal tint, deep teal text — >10:1 contrast)
C_LIGHT_BG = "#D6F3EE"
C_LIGHT_EDGE = "#0F766E"
C_LIGHT_TXT = "#0D3B38"

# Neutral data / I/O pills
C_IO_BG = "#FFFFFF"
C_IO_EDGE = "#475569"
C_IO_TXT = "#0F172A"

# Diamond router
C_ROUTER_BG = "#FFFBEB"
C_ROUTER_EDGE = "#B45309"
C_ROUTER_TXT = "#1E293B"

# Highlight "NEW" badge
C_NEW_BG = "#FBBF24"
C_NEW_EDGE = "#92400E"
C_NEW_TXT = "#111827"

# Arrows
C_ARROW = "#334155"
C_ARROW_TRAIN = "#0F766E"
C_ARROW_BYPASS = "#475569"

# Bottom band container
C_EVAL_BG = "#F0FDFA"
C_EVAL_EDGE = "#0F766E"


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def draw_box(
    ax,
    x,
    y,
    w,
    h,
    text,
    *,
    kind="reused",
    fontsize=9.3,
    fontweight="medium",
    rounding=0.08,
    lw=1.25,
    ls="-",
    ha="center",
    va="center",
    ty_offset=0.0,
    zorder=4,
    linespacing=1.24,
):
    styles = {
        "reused": (C_REUSED_BG, C_REUSED_EDGE, C_REUSED_TXT),
        "contrib": (C_CONTRIB_BG, C_CONTRIB_EDGE, C_CONTRIB_TXT),
        "light": (C_LIGHT_BG, C_LIGHT_EDGE, C_LIGHT_TXT),
        "io": (C_IO_BG, C_IO_EDGE, C_IO_TXT),
    }
    fc, ec, tc = styles[kind]
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)

    tx = x + w / 2.0 if ha == "center" else x + 0.14
    ty = y + h / 2.0 + ty_offset
    ax.text(
        tx,
        ty,
        text,
        color=tc,
        fontsize=fontsize,
        fontweight=fontweight,
        ha=ha,
        va=va,
        linespacing=linespacing,
        zorder=zorder + 1,
    )
    return patch


def draw_panel(
    ax,
    x,
    y,
    w,
    h,
    title,
    subtitle=None,
    *,
    fc=C_PANEL_BG,
    ec=C_PANEL_EDGE,
    hdr_bg="#E2E8F0",
    hdr_txt=C_PANEL_HDR,
    hdr_h=0.50,
    title_size=10.0,
    zorder=1,
):
    outer = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.11",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.2,
        zorder=zorder,
    )
    ax.add_patch(outer)

    hdr = FancyBboxPatch(
        (x + 0.015, y + h - hdr_h),
        w - 0.03,
        hdr_h - 0.015,
        boxstyle="round,pad=0.0,rounding_size=0.09",
        facecolor=hdr_bg,
        edgecolor="none",
        zorder=zorder + 0.5,
    )
    ax.add_patch(hdr)

    if subtitle:
        ax.text(
            x + 0.14,
            y + h - hdr_h * 0.34,
            title,
            color=hdr_txt,
            fontsize=title_size,
            fontweight="bold",
            ha="left",
            va="center",
            zorder=zorder + 1,
        )
        ax.text(
            x + 0.14,
            y + h - hdr_h * 0.74,
            subtitle,
            color=C_PANEL_SUB,
            fontsize=9.1,
            fontweight="normal",
            ha="left",
            va="center",
            zorder=zorder + 1,
        )
    else:
        ax.text(
            x + 0.14,
            y + h - hdr_h / 2.0,
            title,
            color=hdr_txt,
            fontsize=title_size,
            fontweight="bold",
            ha="left",
            va="center",
            zorder=zorder + 1,
        )


def draw_arrow(ax, p0, p1, *, color=C_ARROW, lw=1.45, ls="-", rad=0.0, zorder=6, mutation_scale=12):
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_poly_arrow(ax, pts, *, color=C_ARROW, lw=1.45, ls="-", zorder=6, mutation_scale=12):
    """Draw a clean orthogonal polyline ending with an arrowhead."""
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=lw,
            linestyle=ls,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder,
        )
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, zorder=zorder, mutation_scale=mutation_scale)


def draw_label_pill(
    ax,
    x,
    y,
    text,
    *,
    color="#1E293B",
    bg="#FFFFFF",
    ec="none",
    fontsize=9.0,
    fontweight="medium",
    pad=0.16,
    zorder=8,
):
    ax.text(
        x,
        y,
        text,
        color=color,
        fontsize=fontsize,
        fontweight=fontweight,
        ha="center",
        va="center",
        bbox=dict(boxstyle=f"round,pad={pad}", facecolor=bg, edgecolor=ec, linewidth=0.85),
        zorder=zorder,
    )


def main():
    # Exact 12.0 x 8.4 inches @ 200 dpi = 2400 x 1680 px
    fig = plt.figure(figsize=(12.0, 8.4), dpi=200)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.0, 8.4)
    ax.axis("off")

    # =======================================================================
    # HEADER: Title, Subtitle, and 3-item Legend
    # =======================================================================
    ax.text(
        0.24,
        8.08,
        "ORTHO-CAS: what is reused vs. what is new",
        color="#0F172A",
        fontsize=15.0,
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax.text(
        0.24,
        7.76,
        "AI City Challenge 2026 Track 4  ·  Text-based person anomaly search (synthetic train → real CCTV test; 36,773 gallery images, 1,978 text queries)",
        color="#475569",
        fontsize=9.3,
        ha="left",
        va="center",
    )

    # Legend (top-right, cleanly separated from title)
    legend_items = [
        ("reused", "Reused existing method", 6.18),
        ("contrib", "Our contribution", 8.28),
        ("light", "Our engineering/analysis", 9.76),
    ]
    sw_w, sw_h = 0.22, 0.20
    ly = 7.98
    for kind, label, lx in legend_items:
        styles = {
            "reused": (C_REUSED_BG, C_REUSED_EDGE),
            "contrib": (C_CONTRIB_BG, C_CONTRIB_EDGE),
            "light": (C_LIGHT_BG, C_LIGHT_EDGE),
        }
        fc, ec = styles[kind]
        ax.add_patch(
            FancyBboxPatch(
                (lx, ly),
                sw_w,
                sw_h,
                boxstyle="round,pad=0.0,rounding_size=0.04",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.15,
                zorder=5,
            )
        )
        ax.text(
            lx + sw_w + 0.08,
            ly + sw_h / 2.0,
            label,
            color="#1E293B",
            fontsize=9.2,
            fontweight="medium",
            ha="left",
            va="center",
            zorder=5,
        )

    ax.plot([0.24, 11.76], [7.56, 7.56], color="#E2E8F0", linewidth=1.0)

    # =======================================================================
    # 0. DATA BAND (feeds Stage 1 training)
    # =======================================================================
    data_x, data_y, data_w, data_h = 0.24, 6.42, 11.52, 1.00
    draw_panel(
        ax,
        data_x,
        data_y,
        data_w,
        data_h,
        "0. DATA  —  Training data curation (feeds Stage 1 training)",
        hdr_bg="#E2E8F0",
        hdr_h=0.32,
        title_size=9.8,
        zorder=1,
    )

    b0_y, b0_h = data_y + 0.10, 0.50
    draw_box(
        ax, 0.40, b0_y, 2.56, b0_h,
        "Synthetic PAB train\n(1.01M imgs)",
        kind="io", fontsize=9.4, fontweight="semibold",
    )
    draw_box(
        ax, 3.38, b0_y, 3.16, b0_h,
        "Action×Scene stratified\ncore-set (200k)",
        kind="light", fontsize=9.4, fontweight="semibold",
    )
    draw_box(
        ax, 6.96, b0_y, 4.64, b0_h,
        "Counterfactual twins: embedding-mined\n(98.9% coverage) + given PAB2025 pairs (25%)",
        kind="contrib", fontsize=9.3, fontweight="semibold",
    )

    draw_arrow(ax, (2.96, b0_y + b0_h / 2), (3.38, b0_y + b0_h / 2))
    draw_arrow(ax, (6.54, b0_y + b0_h / 2), (6.96, b0_y + b0_h / 2))

    # =======================================================================
    # MAIN 3-STAGE PANELS (y = 1.66 .. 6.00, h = 4.34)
    # Left outer corridor (x = 0.00..0.44) hosts the DATA -> Stage 1 training wire
    # =======================================================================
    st_y, st_h = 1.66, 4.34
    hdr_h = 0.50

    s1_x, s1_w = 0.44, 4.24   # 0.44 .. 4.68
    s2_x, s2_w = 5.04, 3.28   # 5.04 .. 8.32  (gap12 = 0.36)
    s3_x, s3_w = 8.76, 3.00   # 8.76 .. 11.76 (gap23 = 0.44)

    # -----------------------------------------------------------------------
    # STAGE 1: WiSE-Ortho-DoRA dual encoder
    # -----------------------------------------------------------------------
    draw_panel(
        ax, s1_x, st_y, s1_w, st_h,
        "STAGE 1 — WiSE-Ortho-DoRA dual encoder",
        subtitle="Single-matmul search",
        hdr_h=hdr_h,
        title_size=9.8,
    )

    # Stage 1 inner geometry:
    # Left pad 0.16, main box width 3.74 (x = 0.60..4.34), right gutter 0.20 (x=4.48), right pad 0.14
    bx = s1_x + 0.16   # 0.60
    bw = 3.74          # 0.60 .. 4.34
    bc = bx + bw / 2.0 # 2.47

    # Row 1: SigLIP2 + DoRA
    r1_y, r1_h = 4.88, 0.50
    w_sig = 2.06
    w_dora = 1.52
    draw_box(
        ax, bx, r1_y, w_sig, r1_h,
        "SigLIP2-SO400M\n(frozen prior $v_0$)",
        kind="reused", fontsize=9.3, fontweight="semibold",
    )
    draw_box(
        ax, bx + w_sig + 0.16, r1_y, w_dora, r1_h,
        "DoRA adapters\n($r=16$)",
        kind="reused", fontsize=9.3, fontweight="semibold",
    )

    # Row 2: WiSE-FT residual gate
    r2_y, r2_h = 4.28, 0.40
    draw_box(
        ax, bx, r2_y, bw, r2_h,
        r"WiSE-FT residual gate $\beta$",
        kind="reused", fontsize=9.4, fontweight="semibold",
    )
    draw_arrow(ax, (bx + w_sig / 2, r1_y), (bx + w_sig / 2, r2_y + r2_h))
    draw_arrow(ax, (bx + w_sig + 0.16 + w_dora / 2, r1_y), (bx + w_sig + 0.16 + w_dora / 2, r2_y + r2_h))

    # Row 3: Gram-Schmidt orthogonal split
    r3_y, r3_h = 3.54, 0.56
    draw_box(
        ax, bx, r3_y, bw, r3_h,
        "Gram-Schmidt orthogonal split:\n"
        r"$z_{\mathrm{app}} \perp \tilde{z}_{\mathrm{act}}$, query gate $\alpha(T)$",
        kind="contrib", fontsize=9.3, fontweight="semibold",
    )
    draw_arrow(ax, (bc, r2_y), (bc, r3_y + r3_h))

    # Row 4: Asymmetric loss (training)
    r4_y, r4_h = 2.76, 0.60
    draw_box(
        ax, bx, r4_y, bw, r4_h,
        r"Asymmetric loss: $\mathcal{L}_{\mathrm{app}}$ (twins masked)" + "\n"
        r"$+ \lambda_1\!\cdot\!\mathcal{L}_{\mathrm{act}}$ (margin on twins) $+ \lambda_2\!\cdot\!\mathrm{KL}$ to frozen",
        kind="contrib", fontsize=9.1, fontweight="semibold",
    )
    # Dashed upward supervision arrow from Asymmetric loss -> Gram-Schmidt
    draw_arrow(ax, (bc, r4_y + r4_h), (bc, r3_y), color=C_ARROW_TRAIN, lw=1.4, ls="--", mutation_scale=11)

    # DATA -> Asymmetric loss via clean left outer margin (x = 0.22, zero header overlap)
    draw_poly_arrow(
        ax,
        [
            (9.31, b0_y),
            (9.31, 6.21),
            (0.22, 6.21),
            (0.22, r4_y + r4_h / 2),
            (bx, r4_y + r4_h / 2),
        ],
        color=C_ARROW_TRAIN,
        lw=1.6,
        ls="--",
    )
    draw_label_pill(
        ax, 4.76, 6.21, "feeds Stage 1 training (adapters + ortho head)",
        color=C_CONTRIB_EDGE, bg="#FFFFFF", ec=C_LIGHT_EDGE, fontsize=9.1, fontweight="semibold",
    )

    # Row 5: Hubness suppression
    r5_y, r5_h = 2.20, 0.40
    draw_box(
        ax, bx, r5_y, bw, r5_h,
        "Hubness suppression: QB-Norm / Dual-Softmax",
        kind="reused", fontsize=9.2, fontweight="semibold",
    )
    # Inference flow bypasses Asymmetric loss cleanly down right gutter
    draw_poly_arrow(
        ax,
        [
            (bx + bw, r3_y + r3_h / 2),
            (4.52, r3_y + r3_h / 2),
            (4.52, r5_y + r5_h / 2),
            (bx + bw, r5_y + r5_h / 2),
        ],
        color=C_ARROW,
        lw=1.45,
    )

    # Row 6: Output pill
    r6_y, r6_h = 1.74, 0.34
    draw_box(
        ax, bx + 0.14, r6_y, bw - 0.28, r6_h,
        "Top-K=12 candidates + margins",
        kind="io", fontsize=9.3, fontweight="bold", rounding=0.14, lw=1.3,
    )
    draw_arrow(ax, (bc, r5_y), (bc, r6_y + r6_h))

    # -----------------------------------------------------------------------
    # STAGE 2: Uncertainty-routed verification
    # -----------------------------------------------------------------------
    draw_panel(
        ax, s2_x, st_y, s2_w, st_h,
        "STAGE 2 — Uncertainty-routed",
        subtitle="Selective verification (~30–35% queries)",
        hdr_h=hdr_h,
        title_size=9.8,
    )

    # Triggers group box
    trg_x, trg_y, trg_w, trg_h = s2_x + 0.14, 3.64, s2_w - 0.28, 1.76
    ax.add_patch(
        FancyBboxPatch(
            (trg_x, trg_y),
            trg_w,
            trg_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor="#FFFFFF",
            edgecolor="#94A3B8",
            linewidth=1.0,
            linestyle="--",
            zorder=2,
        )
    )
    ax.text(
        trg_x + 0.10,
        trg_y + trg_h - 0.14,
        "Triggers (any fires → route):",
        color="#334155",
        fontsize=9.1,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=3,
    )

    tx = trg_x + 0.10
    tw = trg_w - 0.20

    # Trigger 1 [REUSED]
    t1_y, t1_h = 4.82, 0.34
    draw_box(
        ax, tx, t1_y, tw, t1_h,
        "Low batch-quantile margin",
        kind="reused", fontsize=9.1, fontweight="semibold", rounding=0.06,
    )

    # Trigger 2 [CONTRIB + NEW tag]
    t2_y, t2_h = 4.16, 0.56
    draw_box(
        ax, tx, t2_y, tw, t2_h,
        "Subspace disagreement\n"
        r"$z_{\mathrm{app}}$ vs $\tilde{z}_{\mathrm{act}}$ (Top-5 Jaccard)",
        kind="contrib", fontsize=9.1, fontweight="semibold", rounding=0.06, ty_offset=-0.03,
    )
    # "NEW" pill perched cleanly at top-right corner above text
    nb_w, nb_h = 0.52, 0.21
    nb_x, nb_y = tx + tw - nb_w + 0.03, t2_y + t2_h - 0.12
    ax.add_patch(
        FancyBboxPatch(
            (nb_x, nb_y),
            nb_w,
            nb_h,
            boxstyle="round,pad=0.0,rounding_size=0.06",
            facecolor=C_NEW_BG,
            edgecolor=C_NEW_EDGE,
            linewidth=1.0,
            zorder=8,
        )
    )
    ax.text(
        nb_x + nb_w / 2.0,
        nb_y + nb_h / 2.0,
        "NEW",
        color=C_NEW_TXT,
        fontsize=9.0,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=9,
    )

    # Trigger 3 [CONTRIB-light]
    t3_y, t3_h = 3.74, 0.34
    draw_box(
        ax, tx, t3_y, tw, t3_h,
        "Top-1 collision / >64-token query",
        kind="light", fontsize=9.1, fontweight="semibold", rounding=0.06,
    )

    # Router diamond
    dm_cx, dm_cy = s2_x + 1.32, 2.94
    dm_hw, dm_hh = 1.08, 0.46
    diamond = Polygon(
        [
            (dm_cx, dm_cy + dm_hh),
            (dm_cx + dm_hw, dm_cy),
            (dm_cx, dm_cy - dm_hh),
            (dm_cx - dm_hw, dm_cy),
        ],
        closed=True,
        facecolor=C_ROUTER_BG,
        edgecolor=C_ROUTER_EDGE,
        linewidth=1.5,
        zorder=5,
    )
    ax.add_patch(diamond)
    ax.text(
        dm_cx,
        dm_cy,
        "Route?\n(~30–35%\nof queries)",
        color=C_ROUTER_TXT,
        fontsize=9.0,
        fontweight="bold",
        ha="center",
        va="center",
        linespacing=1.12,
        zorder=6,
    )

    # Triggers -> Diamond top vertex
    draw_arrow(ax, (dm_cx, trg_y), (dm_cx, dm_cy + dm_hh))

    # Stage 1 Output -> Diamond left vertex (clean elbow in Gap 1->2)
    draw_poly_arrow(
        ax,
        [
            (bx + bw - 0.14, r6_y + r6_h / 2),
            (4.86, r6_y + r6_h / 2),
            (4.86, dm_cy),
            (dm_cx - dm_hw, dm_cy),
        ],
        color=C_ARROW,
        lw=1.5,
    )

    # Qwen3-VL-Reranker-2B [REUSED]
    q_x, q_y, q_w, q_h = s2_x + 0.18, 1.74, 2.28, 0.50
    draw_box(
        ax, q_x, q_y, q_w, q_h,
        "Qwen3-VL-Reranker-2B\non Top-12",
        kind="reused", fontsize=9.2, fontweight="semibold",
    )

    # Diamond bottom -> Qwen3-VL
    draw_arrow(ax, (dm_cx, dm_cy - dm_hh), (dm_cx, q_y + q_h))
    draw_label_pill(
        ax, dm_cx + 0.25, 2.38, "Yes",
        color="#0F172A", bg=C_PANEL_BG, fontsize=9.0, fontweight="bold", pad=0.10,
    )

    # -----------------------------------------------------------------------
    # STAGE 3: Calibrated assignment
    # -----------------------------------------------------------------------
    draw_panel(
        ax, s3_x, st_y, s3_w, st_h,
        "STAGE 3 — Calibrated assignment",
        subtitle="Dual-protocol output",
        hdr_h=hdr_h,
        title_size=9.8,
    )

    s3_bx = s3_x + 0.16
    s3_bw = s3_w - 0.32

    # Platt scaling [REUSED]
    p_y, p_h = 4.48, 0.72
    draw_box(
        ax, s3_bx, p_y, s3_bw, p_h,
        "Per-source Platt scaling\n(cosine vs VLM logits)",
        kind="reused", fontsize=9.3, fontweight="semibold",
    )

    # Non-crossing arrows Stage 2 -> Platt scaling:
    # 1) Bypass (No, cosine) from diamond right vertex -> Platt upper-left
    draw_poly_arrow(
        ax,
        [
            (dm_cx + dm_hw, dm_cy),
            (8.48, dm_cy),
            (8.48, p_y + p_h * 0.70),
            (s3_bx, p_y + p_h * 0.70),
        ],
        color=C_ARROW_BYPASS,
        lw=1.45,
        ls="--",
    )
    draw_label_pill(
        ax, 7.84, dm_cy + 0.26, "No\n(bypass)",
        color="#334155", bg=C_PANEL_BG, fontsize=9.0, fontweight="semibold", pad=0.10,
    )

    # 2) Routed VLM logits from Qwen3-VL right side -> Platt lower-left
    draw_poly_arrow(
        ax,
        [
            (q_x + q_w, q_y + q_h / 2),
            (8.62, q_y + q_h / 2),
            (8.62, p_y + p_h * 0.28),
            (s3_bx, p_y + p_h * 0.28),
        ],
        color=C_ARROW,
        lw=1.5,
    )
    draw_label_pill(
        ax, 7.90, q_y + q_h / 2 + 0.21, "VLM logits",
        color="#0F172A", bg=C_PANEL_BG, fontsize=9.0, fontweight="medium", pad=0.08,
    )

    # CH-SIA [CONTRIB] — shifted right to create clean left lane for streaming-safe path
    ch_x = s3_x + 0.54
    ch_w = s3_w - 0.70
    ch_y, ch_h = 2.90, 1.14
    draw_box(
        ax, ch_x, ch_y, ch_w, ch_h,
        "CH-SIA: min-cost flow\n"
        "with entropy-weighted slack\n"
        r"$\Delta_q = \Delta_0(1 - \hat{H}(p_q))$",
        kind="contrib", fontsize=9.1, fontweight="semibold", linespacing=1.28,
    )

    # Two outputs side-by-side at bottom of Stage 3
    o_y, o_h = 1.74, 0.54
    o_w = 1.28
    o1_x = s3_x + 0.14
    o2_x = s3_x + s3_w - 0.14 - o_w

    draw_box(
        ax, o1_x, o_y, o_w, o_h,
        "Streaming-safe\nranking",
        kind="io", fontsize=9.1, fontweight="bold", rounding=0.14, lw=1.3,
    )
    draw_box(
        ax, o2_x, o_y, o_w, o_h,
        "Batch-injective\nranking",
        kind="io", fontsize=9.1, fontweight="bold", rounding=0.14, lw=1.3,
    )

    # Platt -> Streaming-safe (straight down left lane)
    stream_x = s3_x + 0.34
    draw_poly_arrow(
        ax,
        [
            (stream_x, p_y),
            (stream_x, o_y + o_h),
        ],
        color=C_ARROW,
        lw=1.45,
    )

    # Platt -> CH-SIA -> Batch-injective
    batch_x = ch_x + ch_w / 2.0
    draw_arrow(ax, (batch_x, p_y), (batch_x, ch_y + ch_h), lw=1.45)
    draw_poly_arrow(
        ax,
        [
            (batch_x, ch_y),
            (batch_x, 2.58),
            (o2_x + o_w / 2.0, 2.58),
            (o2_x + o_w / 2.0, o_y + o_h),
        ],
        color=C_ARROW,
        lw=1.45,
    )

    # =======================================================================
    # BOTTOM BAND — Evaluation & analysis [CONTRIB-light]
    # =======================================================================
    ev_x, ev_y, ev_w, ev_h = 0.24, 0.20, 11.52, 1.28
    draw_panel(
        ax,
        ev_x,
        ev_y,
        ev_w,
        ev_h,
        "EVALUATION & ANALYSIS  —  Our engineering, protocols & empirical findings",
        fc=C_EVAL_BG,
        ec=C_EVAL_EDGE,
        hdr_bg=C_LIGHT_BG,
        hdr_txt=C_LIGHT_TXT,
        hdr_h=0.31,
        title_size=9.8,
        zorder=1,
    )

    cy, ch = ev_y + 0.11, 0.76
    c_gap = 0.16
    c1_x, c1_w = ev_x + 0.16, 2.06
    c2_x, c2_w = c1_x + c1_w + c_gap, 2.12
    c3_x, c3_w = c2_x + c2_w + c_gap, 2.14
    c4_x, c4_w = c3_x + c3_w + c_gap, 4.40

    draw_box(
        ax, c1_x, cy, c1_w, ch,
        "Leak-free synthetic val\n(18.6:1 distractors)",
        kind="light", fontsize=9.2, fontweight="semibold", rounding=0.07, lw=1.15,
    )
    draw_box(
        ax, c2_x, cy, c2_w, ch,
        "Dual-protocol reporting\n(streaming vs batch)",
        kind="light", fontsize=9.2, fontweight="semibold", rounding=0.07, lw=1.15,
    )
    draw_box(
        ax, c3_x, cy, c3_w, ch,
        "mAP vs VRAM / FLOPs\nPareto (≤ 24 GB)",
        kind="light", fontsize=9.2, fontweight="semibold", rounding=0.07, lw=1.15,
    )
    draw_box(
        ax, c4_x, cy, c4_w, ch,
        "Findings: 4.6× real margin collapse;\n"
        "SigLIP2 padding / lowercase pitfalls;\n"
        "PAB2025 test ⊂ PAB2026 gallery (leakage warning)",
        kind="light", fontsize=9.1, fontweight="semibold", rounding=0.07, lw=1.15, linespacing=1.22,
    )

    out_path = Path(__file__).resolve().parent / "ortho_cas_contributions.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=C_BG)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
