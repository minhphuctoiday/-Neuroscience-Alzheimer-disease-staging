"""Altair charts of the app.

Light theme only (App/.streamlit/config.toml). Colours follow one rule per job:
- magnitude (probability, recall, confusion share): one blue ramp, light -> dark, text labels on the cells;
- train vs validation: blue solid vs orange dashed, named at the line ends (orange is low-contrast on white,
  so it is never the only cue);
- text stays in grey inks, never in a series colour.
"""
from __future__ import annotations

import altair as alt
import pandas as pd

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
BLUES = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
         "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
DARK_TEXT_FROM = 0.6  # share of the colour scale above which cell text turns white


def styled(chart):
    return (chart.configure(font=FONT, background="white", padding=4)
            .configure_view(stroke=None)
            .configure_axis(labelColor=INK2, titleColor=INK2, gridColor=GRID, domainColor=AXIS, tickColor=AXIS,
                            labelFontSize=12, titleFontSize=12, titleFontWeight="normal", labelLimit=180)
            .configure_title(color=INK, fontSize=13, fontWeight=600, anchor="start", offset=8)
            .configure_legend(labelColor=INK2, titleColor=INK2, labelFontSize=12, titleFontSize=12,
                              titleFontWeight="normal", orient="top"))


def _heat(df, x, y, value, x_order, y_order, lo=0.0, hi=1.0, fmt=".0%", tooltip=None, title=None,
          cell=44, legend_title=None, show_text=None):
    """Cell heatmap: sequential blue, 2 px white gaps, value written in each cell."""
    df = df.copy()
    df["_t"] = (df[value] - lo) / ((hi - lo) or 1)
    base = alt.Chart(df, **({"title": title} if title else {})).encode(
        x=alt.X(f"{x}:N", sort=x_order, title=None, axis=alt.Axis(orient="top", labelAngle=0, ticks=False,
                                                                  domain=False, labelPadding=6)),
        y=alt.Y(f"{y}:N", sort=y_order, title=None, axis=alt.Axis(ticks=False, domain=False, labelPadding=6)),
    )
    rect = base.mark_rect(stroke="white", strokeWidth=2, cornerRadius=3).encode(
        color=alt.Color(f"{value}:Q", scale=alt.Scale(domain=[lo, hi], range=BLUES, clamp=True),
                        legend=alt.Legend(title=legend_title, format=fmt, gradientLength=160) if legend_title
                        else None),
        tooltip=tooltip or [x, y, alt.Tooltip(f"{value}:Q", format=fmt)],
    )
    text_src = base.transform_filter(show_text) if show_text else base
    text = text_src.mark_text(fontSize=12).encode(
        text=alt.Text(f"{value}:Q", format=fmt),
        color=alt.condition(f"datum._t >= {DARK_TEXT_FROM}", alt.value("white"), alt.value(INK)),
        tooltip=tooltip or [x, y, alt.Tooltip(f"{value}:Q", format=fmt)],
    )
    return (rect + text).properties(width=alt.Step(cell * 1.6), height=alt.Step(cell))


def probability_heatmap(df: pd.DataFrame, class_order: list, model_order: list):
    """df: Mô hình, Lớp, p. One row per model, one column per class."""
    return _heat(df, "Lớp", "Mô hình", "p", class_order, model_order, fmt=".1%", cell=40,
                 tooltip=["Mô hình", "Lớp", alt.Tooltip("p:Q", title="xác suất", format=".2%")])


def class_metric_heatmap(df: pd.DataFrame, field: str, class_order: list, model_order: list):
    """df: Mô hình, Lớp (with n), <field>. Scale starts below the lowest value so differences stay visible;
    the legend states the range."""
    lo = max(0.0, float(int(df[field].min() * 10)) / 10 - 0.1)   # e.g. lowest 0.93 -> scale 0.80..1.00
    return _heat(df, "Lớp", "Mô hình", field, class_order, model_order, lo=lo, fmt=".2f", cell=40,
                 legend_title=field, tooltip=["Mô hình", "Lớp", alt.Tooltip(f"{field}:Q", format=".3f"),
                                              alt.Tooltip("n:Q", title="số ảnh của lớp")]
                 ).properties(width=alt.Step(118))  # room for "Very mild (n=224)"


def confusion_heatmap(df: pd.DataFrame, order: list, title: str):
    """df from app_core.confusion_frame (rows normalised by the true class). Empty cells stay unlabelled."""
    tip = [alt.Tooltip("Thật:N", title="lớp thật"), alt.Tooltip("Dự đoán:N", title="dự đoán"),
           alt.Tooltip("n:Q", title="số ảnh"), alt.Tooltip("n lớp:Q", title="ảnh của lớp thật"),
           alt.Tooltip("tỉ lệ:Q", format=".1%")]
    chart = _heat(df, "Dự đoán", "Thật", "tỉ lệ", order, order, fmt=".0%", cell=46, tooltip=tip, title=title,
                  show_text="datum.n > 0")
    return chart.properties(width=alt.Step(56))


def ci_dots(df: pd.DataFrame, metric: str, model_order: list, lo: float):
    """One dot per model with its 95% bootstrap interval. df columns: Mô hình, <metric>, <metric> low/high."""
    d = df[["Mô hình", metric, f"{metric} low", f"{metric} high"]].rename(
        columns={metric: "v", f"{metric} low": "low", f"{metric} high": "high"})
    tip = ["Mô hình", alt.Tooltip("v:Q", title=metric, format=".3f"),
           alt.Tooltip("low:Q", title="CI 95% thấp", format=".3f"),
           alt.Tooltip("high:Q", title="CI 95% cao", format=".3f")]
    x = alt.X("v:Q", title=None, scale=alt.Scale(domain=[lo, 1.0], zero=False, nice=False),
              axis=alt.Axis(format=".2f", tickCount=4, grid=True))
    y = alt.Y("Mô hình:N", sort=model_order, title=None, axis=alt.Axis(ticks=False, domain=False))
    base = alt.Chart(d, title=metric)
    rule = base.mark_rule(color=BLUE, strokeWidth=2, opacity=0.45).encode(x="low:Q", x2="high:Q", y=y,
                                                                         tooltip=tip)
    dot = base.mark_point(filled=True, size=90, color=BLUE, stroke="white", strokeWidth=2, opacity=1).encode(
        x=x, y=y, tooltip=tip)
    hit = base.mark_point(size=500, opacity=0).encode(x=x, y=y, tooltip=tip)  # larger hover target
    return (rule + dot + hit).properties(height=alt.Step(34))


def training_chart(df: pd.DataFrame, metric: str, title: str, stage_starts: list, kept_epoch: int | None):
    """df: epoch, set (train / val), value, for ONE metric. stage_starts: [(epoch, label)], kept_epoch: the
    epoch whose weights were kept (lowest val_loss of the last stage)."""
    sets = ["train", "val"]
    color = alt.Color("set:N", scale=alt.Scale(domain=sets, range=[BLUE, ORANGE]),
                      legend=alt.Legend(title=None, symbolStrokeWidth=2, symbolType="stroke"))
    dash = alt.StrokeDash("set:N", scale=alt.Scale(domain=sets, range=[[1, 0], [6, 4]]), legend=None)
    y_scale = alt.Scale(domain=[0, 1]) if metric == "accuracy" else alt.Scale(zero=True)
    x = alt.X("epoch:Q", title="epoch", axis=alt.Axis(tickMinStep=1, format="d", grid=False))
    y = alt.Y("value:Q", title=None, scale=y_scale, axis=alt.Axis(tickCount=5, format=".2f"))
    base = alt.Chart(df, title=title)
    line = base.mark_line(strokeWidth=2).encode(x=x, y=y, color=color, strokeDash=dash)

    # end labels in grey ink next to each line; moved apart when the two ends are close
    ends = df.sort_values("epoch").groupby("set").tail(1).reset_index(drop=True)
    span = (df["value"].max() - min(0, df["value"].min())) or 1
    ends["dy"] = 0
    if len(ends) == 2 and abs(ends["value"].iloc[0] - ends["value"].iloc[1]) < 0.08 * span:
        hi_set = ends.loc[ends["value"].idxmax(), "set"]   # both above the lines, the higher line's on top
        ends["dy"] = [-17 if s == hi_set else -5 for s in ends["set"]]
    labels = alt.layer(*[alt.Chart(ends[ends["set"] == s]).mark_text(
        align="left", dx=6, dy=int(ends.loc[ends["set"] == s, "dy"].iloc[0]), color=INK2, fontSize=12).encode(
        x="epoch:Q", y="value:Q", text="set:N") for s in ends["set"]])

    # crosshair: nearest epoch -> rule + both values in one tooltip
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["epoch"], empty=False, clear="pointerout")
    wide = base.transform_pivot("set", value="value", groupby=["epoch"])
    tip = [alt.Tooltip("epoch:Q"), alt.Tooltip("train:Q", format=".3f"), alt.Tooltip("val:Q", format=".3f")]
    catcher = wide.mark_rule(opacity=0, strokeWidth=12).encode(x="epoch:Q", tooltip=tip).add_params(nearest)
    cross = wide.mark_rule(color=AXIS).encode(x="epoch:Q").transform_filter(nearest)
    points = base.mark_point(filled=True, size=70, stroke="white", strokeWidth=2, opacity=1).encode(
        x=x, y=y, color=alt.Color("set:N", scale=alt.Scale(domain=sets, range=[BLUE, ORANGE]), legend=None)
    ).transform_filter(nearest)

    layers = [line, labels, cross, points, catcher]
    # vertical rules only (text inside the plot would collide with the lines; the caption under the chart names
    # them): dashed = start of a training stage, solid = the epoch whose weights were kept
    marks = []
    if stage_starts:
        starts = pd.DataFrame(stage_starts, columns=["epoch", "giai đoạn"])
        marks.append(alt.Chart(starts).mark_rule(color=INK2, strokeDash=[3, 3]).encode(
            x="epoch:Q", tooltip=["giai đoạn:N", "epoch:Q"]))
    if kept_epoch is not None:
        k = pd.DataFrame({"epoch": [kept_epoch], "ghi chú": ["trọng số được giữ (val_loss thấp nhất)"]})
        marks.append(alt.Chart(k).mark_rule(color=INK2, strokeWidth=1).encode(x="epoch:Q",
                                                                            tooltip=["ghi chú:N", "epoch:Q"]))
    # the height is fixed and only the width follows the page (Streamlit would shrink the plot to fit otherwise)
    return alt.layer(*marks, *layers).properties(
        height=200, autosize=alt.AutoSizeParams(type="fit-x", contains="padding"))


HEAT_LEGEND = (
    "<div style='display:flex;align-items:center;gap:8px;font-size:13px;color:#666666'>"
    "<span>mô hình dùng ít</span>"
    "<span style='display:inline-block;width:180px;height:12px;border-radius:3px;"
    "background:linear-gradient(90deg,#7f7f7f,#ec4647)'></span>"
    "<span>mô hình dùng nhiều (theo ước lượng của phương pháp)</span></div>"
)
