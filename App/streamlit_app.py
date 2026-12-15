"""Ứng dụng Streamlit: phân loại 4 giai đoạn Alzheimer từ ảnh MRI bằng 4 mô hình của pipeline.

Ba trang: Dự đoán (một hoặc nhiều ảnh, nhiều mô hình), Vùng mô hình dựa vào (Grad-CAM, Grad-CAM++, SHAP-CAM,
Eigen-CAM), Kết quả sau train (số liệu đã lưu trong outputs/).

Chạy trong môi trường riêng của app (xem App/requirements.txt), từ thư mục gốc của repo:
    .cache\\app-venv\\Scripts\\streamlit run App\\streamlit_app.py
Logic (nạp mô hình, đọc ảnh, heatmap, số liệu) nằm ở app_core.py; biểu đồ ở charts.py.
"""
from __future__ import annotations

import base64
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))  # `streamlit run` does this, AppTest does not
import app_core as core  # noqa: E402
import charts  # noqa: E402

st.set_page_config(page_title="Alzheimer MRI · 4 mô hình", page_icon="🧠", layout="wide")

CLASS_ORDER = [core.class_label(c) for c in core.ORDER]          # Non, Very mild, Mild, Moderate
STATUS_ICON = {"ok": "✅", "bad": "⚠️", "info": "ℹ️", "untested": "❔"}
NOT_A_CAUSE = (
    "**Heatmap không chỉ ra nguyên nhân gây bệnh, cũng không phải vị trí tổn thương.** Nó tô vùng ảnh mà phương "
    "pháp *ước lượng* là mô hình dùng để dự đoán, và ước lượng này có thể sai: với ResNet50/VGG16, che vùng được "
    "tô không làm dự đoán thay đổi rõ hơn so với che một vùng ngẫu nhiên (xem `docs/XAI.md`). Mô hình cũng có thể "
    "dựa vào những thứ không liên quan đến bệnh (viền ảnh, độ sáng, kích thước não)."
)


# ------------------------------------------------------------------------------------------------- cache
def digest(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()


@st.cache_resource(show_spinner=False)
def get_predictor(key: str):
    return core.load_predictor(key)


@st.cache_data(show_spinner=False, max_entries=64)
def predict(key: str, dig: str, _X: np.ndarray) -> np.ndarray:
    return get_predictor(key).predict(_X)


@st.cache_data(show_spinner=False, max_entries=512)
def explain(key: str, dig: str, cls: int, _x: np.ndarray) -> dict:
    return get_predictor(key).explain(_x, cls)


@st.cache_data(show_spinner=False, max_entries=4000)
def prepare(data: bytes, name: str, label_from_name: bool):
    label = core.label_from_filename(name) if label_from_name else None
    return core.prepare_image(data, name, label, "tên file" if label is not None else None)


@st.cache_data(show_spinner=False)
def sample(per_class: int, seed: int):
    return core.sample_test_images(per_class, seed)


@st.cache_data(show_spinner=False, max_entries=4000)
def thumbnail(dig: str, _x: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.clip(_x, 0, 255).astype("uint8")).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@st.cache_data(show_spinner=False)
def xai_summary():
    return core.xai_summary()


def all_probs(models: list, images: list) -> dict:
    """{model key: (n_images, 4) probabilities, columns in core.CLASS_NAMES order}."""
    X = np.stack([im.x for im in images])
    dig = digest(X)
    out = {}
    for key in models:
        label = core.SPECS[key].label
        with st.spinner(f"{label}: đang dự đoán {len(images)} ảnh (lần đầu phải nạp mô hình, ResNet50 ~20 giây)…"):
            try:
                out[key] = predict(key, dig, X)
            except Exception as e:  # weights from another split, broken file, ...
                st.error(f"Không chạy được {label}: {e}")
    return out


# ------------------------------------------------------------------------------------------------- sidebar
def _next_seed():
    st.session_state["seed"] = int(st.session_state.get("seed", 0)) + 1


def sidebar():
    with st.sidebar:
        st.markdown("### Đầu vào")
        avail = core.available_models()
        models = st.multiselect("Mô hình", avail, default=avail, key="models",
                                format_func=lambda k: core.SPECS[k].label,
                                help="Có thể chọn nhiều mô hình để so sánh trên cùng các ảnh.")
        missing = [m.label for m in core.MODELS if m.key not in avail]
        if missing:
            st.caption("Thiếu file trọng số trong `weights/` (chạy notebook train trước): " + ", ".join(missing))

        source = st.radio("Nguồn ảnh", ["upload", "sample"], key="source",
                          format_func={"upload": "Tải ảnh lên", "sample": "Lấy ngẫu nhiên từ tập test"}.get)
        images, errors = [], []
        if source == "upload":
            files = st.file_uploader("Một hoặc nhiều ảnh MRI", type=["jpg", "jpeg", "png", "bmp", "gif"],
                                     accept_multiple_files=True, key="files",
                                     help="Chọn nhiều file cùng lúc (Ctrl+A trong thư mục) để test cả lô.")
            use_name = st.checkbox("Đọc nhãn thật từ tên file", value=True, key="label_from_name",
                                   help="Tên file của bộ dữ liệu bắt đầu bằng non_, verymild_, mild_, moderate_. "
                                        "Có nhãn thật thì app đếm được số ảnh mỗi mô hình đoán đúng.")
            for f in files or []:
                try:
                    images.append(prepare(f.getvalue(), f.name, use_name))
                except Exception:
                    errors.append(f.name)
        else:
            st.session_state.setdefault("per_class", 2)
            st.session_state.setdefault("seed", 0)
            st.slider("Số ảnh mỗi lớp", 1, 10, key="per_class", help="Lớp Moderate chỉ có 7 ảnh trong tập test.")
            st.number_input("Seed", 0, 100_000, step=1, key="seed")
            st.button("Lấy bộ ảnh khác", on_click=_next_seed, width="stretch")
            images = sample(int(st.session_state["per_class"]), int(st.session_state["seed"]))
            st.caption("Ảnh lấy từ `data/Splitted/test`: không mô hình nào được train hay chọn tham số trên chúng.")

        st.divider()
        st.caption("Công cụ học tập trên bộ dữ liệu MRI công khai (Mendeley 3r8hw8wmmk), **không dùng để chẩn "
                   "đoán**. Xem `docs/LIMITATIONS.md`.")
    return models, images, errors


# ------------------------------------------------------------------------------------------------- page: predict
def page_predict():
    models, images, errors = CTX["models"], CTX["images"], CTX["errors"]
    st.title("Dự đoán giai đoạn Alzheimer từ ảnh MRI")
    st.caption("4 lớp: **Non** (không sa sút trí tuệ) · **Very mild** (rất nhẹ) · **Mild** (nhẹ) · "
               "**Moderate** (trung bình).")
    if errors:
        st.error("Không đọc được: " + ", ".join(errors))
    if not models:
        st.warning("Chọn ít nhất một mô hình ở thanh bên trái.")
        return
    if not images:
        st.info("**Chưa có ảnh.** Ở thanh bên trái:\n\n"
                "- **Tải ảnh lên**: một ảnh, hoặc chọn nhiều ảnh cùng lúc. Ảnh từ `data/Splitted/test/<lớp>/` "
                "có sẵn nhãn thật trong tên file.\n"
                "- **Lấy ngẫu nhiên từ tập test**: app tự lấy vài ảnh mỗi lớp.")
        return

    probs = all_probs(models, images)
    models = [k for k in models if k in probs]
    if not models:
        return
    changed = [(im.name, ", ".join(im.notes)) for im in images if im.notes]
    if changed:
        with st.expander(f"⚠️ {len(changed)} ảnh phải đổi để vừa mô hình (mô hình được train trên ảnh MRI xám "
                         "128×128)"):
            st.dataframe(pd.DataFrame(changed, columns=["Ảnh", "Đã đổi"]), hide_index=True)

    labelled = [i for i, im in enumerate(images) if im.label is not None]
    if labelled:
        y = np.array([images[i].label for i in labelled])
        cols = st.columns(len(models))
        for c, key in zip(cols, models):
            right = int((probs[key][labelled].argmax(1) == y).sum())
            c.metric(core.SPECS[key].label, f"{right}/{len(labelled)} đúng", border=True,
                     help=f"Trên {len(labelled)} ảnh có nhãn thật ({right / len(labelled):.0%}).")
    else:
        st.caption("Ảnh chưa có nhãn thật nên chỉ hiện dự đoán, không chấm đúng/sai.")

    rows = []
    for i, im in enumerate(images):
        row = {"Ảnh": thumbnail(digest(im.x), im.x), "Tên file": im.name,
               "Nhãn thật": core.class_label(im.label) if im.label is not None else "—"}
        preds = []
        for key in models:
            p = probs[key][i]
            k = int(p.argmax())
            preds.append(k)
            mark = "" if im.label is None else (" ✓" if k == im.label else " ✗")
            row[core.SPECS[key].label] = f"{core.class_label(k)} · {p[k]:.0%}{mark}"
        top = max(set(preds), key=preds.count)
        n_top = preds.count(top)
        row["Đồng thuận"] = (f"{n_top}/{len(preds)}: {core.class_label(top)}" if n_top > len(preds) / 2
                             else f"{n_top}/{len(preds)}: không thống nhất") if len(preds) > 1 else "—"
        rows.append(row)
    table = pd.DataFrame(rows)

    st.markdown("#### Kết quả từng ảnh")
    st.caption("Mỗi ô: lớp dự đoán · xác suất của lớp đó, ✓ đúng / ✗ sai so với nhãn thật. "
               "Bấm vào một dòng để xem chi tiết bên dưới.")
    event = st.dataframe(
        table, hide_index=True, on_select="rerun", selection_mode="single-row", key="pred_table", row_height=56,
        height=min(56 * len(table) + 40, 460),
        column_config={"Ảnh": st.column_config.ImageColumn("Ảnh", width=56),
                       "Tên file": st.column_config.TextColumn(width=140),
                       "Nhãn thật": st.column_config.TextColumn(width=80),
                       **{core.SPECS[k].label: st.column_config.TextColumn(width=128) for k in models},
                       "Đồng thuận": st.column_config.TextColumn(
                           width=120, help="Bao nhiêu mô hình chọn cùng một lớp (lớp được chọn nhiều nhất).")})
    sel = event.selection.rows if event and event.selection else []
    idx = sel[0] if sel and sel[0] < len(images) else 0

    st.download_button("Tải bảng xác suất (CSV)", export_csv(models, images, probs).encode("utf-8-sig"),
                       file_name="du_doan.csv", mime="text/csv")

    im = images[idx]
    st.markdown(f"#### Chi tiết: `{im.name}`")
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        st.image(im.x / 255.0, width=260)
        st.caption(f"Nhãn thật: **{core.class_label(im.label)}** (theo {im.label_source})" if im.label is not None
                   else "Nhãn thật: chưa biết")
        if im.notes:
            st.caption("Đã đổi: " + ", ".join(im.notes))
        # only this link tells the heatmap page which image to open (the top navigation keeps the image chosen
        # there); a page_link, not st.switch_page, keeps the uploaded files
        st.page_link(PAGES["xai"], label="Xem vùng ảnh mô hình dựa vào →", icon="🔥", query_params={"img": str(idx)})
    with right:
        df = pd.DataFrame([{"Mô hình": core.SPECS[k].label, "Lớp": core.class_label(c), "p": float(probs[k][idx][c])}
                           for k in models for c in core.ORDER])
        st.altair_chart(charts.styled(charts.probability_heatmap(
            df, CLASS_ORDER, [core.SPECS[k].label for k in models]).properties(
            title="Xác suất mỗi lớp theo từng mô hình")), theme=None, width="content")
        st.caption("Ô càng đậm, mô hình càng chắc. Xác suất cao không có nghĩa là đúng: các mô hình đều có thể "
                   "rất tự tin khi sai, nhất là với ảnh khác bộ dữ liệu train.")


def export_csv(models, images, probs) -> str:
    rows = []
    for i, im in enumerate(images):
        row = {"file": im.name, "nhan_that": core.CLASS_NAMES[im.label] if im.label is not None else ""}
        for key in models:
            p = probs[key][i]
            row[f"{key}_du_doan"] = core.CLASS_NAMES[int(p.argmax())]
            for c in core.ORDER:
                row[f"{key}_p_{core.CLASS_NAMES[c]}"] = round(float(p[c]), 6)
        rows.append(row)
    return pd.DataFrame(rows).to_csv(index=False)


# ------------------------------------------------------------------------------------------------- page: XAI
def page_xai():
    models, images = CTX["models"], CTX["images"]
    st.title("Vùng ảnh mô hình dựa vào")
    st.warning(NOT_A_CAUSE, icon="⚠️")
    if not models or not images:
        st.info("Chọn mô hình và ảnh ở thanh bên trái trước.")
        return
    probs = all_probs(models, images)
    models = [k for k in models if k in probs]
    if not models:
        return

    if "img" in st.query_params:  # coming from the link in the detail view of the prediction page
        img = st.query_params.pop("img")
        if img.isdecimal():
            st.session_state["xai_img"] = int(img)
    if st.session_state.get("xai_img", 0) >= len(images):
        st.session_state["xai_img"] = 0
    if st.session_state.get("xai_cls_model") not in models:
        st.session_state.pop("xai_cls_model", None)
    c1, c2, c3 = st.columns([1.4, 1.2, 1], gap="large")
    idx = c1.selectbox("Ảnh", range(len(images)), key="xai_img", format_func=lambda i: (
        f"{images[i].name}" + (f"  (nhãn thật: {core.class_label(images[i].label)})"
                               if images[i].label is not None else "")))
    target = c2.radio("Heatmap cho lớp", ["pred", "fixed"], horizontal=True, key="xai_target",
                      format_func={"pred": "lớp mỗi mô hình dự đoán", "fixed": "một lớp cố định"}.get)
    fixed = c2.selectbox("Lớp cố định", core.ORDER, format_func=core.class_label, key="xai_cls",
                         disabled=target == "pred", label_visibility="collapsed")
    compare = c3.toggle("Thêm phương pháp so sánh", key="xai_compare",
                        help="Grad-CAM++ (CNN, ResNet50, VGG16) và Eigen-CAM (CNN + XGBoost). "
                             "Xem nhãn độ tin cậy dưới mỗi heatmap.")
    strength = c3.slider("Độ đậm heatmap", 0.2, 1.0, step=0.05, key="xai_strength")
    st.markdown(charts.HEAT_LEGEND, unsafe_allow_html=True)

    im = images[idx]
    dig = digest(im.x)
    rel = core.method_reliability(xai_summary())
    for key in models:
        spec = core.SPECS[key]
        p = probs[key][idx]
        pred = int(p.argmax())
        cls = pred if target == "pred" else int(fixed)
        methods = spec.methods if compare else spec.methods[:1]
        with st.spinner(f"{spec.label}: đang tính heatmap…"):
            maps = explain(key, dig, cls, im.x)
        verdict = "" if im.label is None else (" ✓ đúng" if pred == im.label else " ✗ sai")
        with st.container(border=True):
            st.markdown(f"**{spec.label}** · dự đoán **{core.class_label(pred)}** ({p[pred]:.0%}){verdict} · "
                        f"heatmap cho lớp **{core.class_label(cls)}** (p = {p[cls]:.0%})")
            n = 1 + len(methods)
            cols = st.columns([1] * n + [max(4.6 - n, 1.4)], gap="medium")
            cols[0].image(im.x / 255.0, caption="Ảnh đưa vào mô hình", width="stretch")
            for c, m in zip(cols[1:], methods):
                c.image(core.overlay(im.x, maps[m], strength), caption=m, width="stretch")
            with cols[-1]:
                for m in methods:
                    status, short, detail = rel.get((key, m), ("untested", "chưa có kết quả kiểm tra", ""))
                    st.markdown(f"{STATUS_ICON[status]} **{m}**: {short}", help=detail or None)
                st.caption(spec.note)

    with st.expander("So sánh heatmap của cả 4 lớp cho một mô hình"):
        st.caption("Một heatmap đáng tin phải đổi khi đổi lớp cần giải thích. Grad-CAM++ và Eigen-CAM gần như "
                   "không đổi: đó là lý do chúng bị gắn nhãn cảnh báo.")
        key = st.selectbox("Mô hình", models, format_func=lambda k: core.SPECS[k].label, key="xai_cls_model")
        p = probs[key][idx]
        methods = core.SPECS[key].methods if compare else core.SPECS[key].methods[:1]
        with st.spinner("Đang tính heatmap cho 4 lớp…"):
            per_class = {c: explain(key, dig, c, im.x) for c in core.ORDER}
        for m in methods:
            st.markdown(f"**{m}**")
            for c, col in zip(core.ORDER, st.columns(4)):
                col.image(core.overlay(im.x, per_class[c][m], strength), width="stretch",
                          caption=f"{core.class_label(c)} (p = {p[c]:.0%})")

    with st.expander("Các phương pháp này làm gì"):
        st.markdown(
            "- **Grad-CAM**: lấy gradient của điểm số lớp theo tầng conv cuối, trung bình thành trọng số cho từng "
            "kênh, cộng có trọng số rồi giữ phần dương.\n"
            "- **Grad-CAM++**: như Grad-CAM nhưng trọng số theo từng vị trí. Với các mô hình ở đây (global average "
            "pooling), nó gần như bỏ qua lớp được chọn: `docs/XAI.md` có phần toán.\n"
            "- **SHAP-CAM** (CNN + XGBoost, T09): SHAP cho biết 10 đặc trưng nào của CNN đẩy XGBoost về lớp đó; "
            "mỗi đặc trưng được chiếu lên ảnh bằng Grad-CAM của nó, cộng theo giá trị SHAP.\n"
            "- **Eigen-CAM**: thành phần chính thứ nhất của tầng conv cuối. Không dùng lớp nào.\n\n"
            "Các kiểm tra (sanity check, xóa/chèn vùng ảnh, độ nhạy theo lớp) nằm ở trang *Kết quả sau train* "
            "và `docs/XAI.md`.")


# ------------------------------------------------------------------------------------------------- page: dashboard
def page_dashboard():
    st.title("Kết quả sau khi train")
    st.caption("Đọc từ `outputs/` do các notebook ghi ra; app không tính lại. Mọi lựa chọn cấu hình dùng tập "
               "validation, tập test chỉ dùng để báo cáo.")
    split = st.segmented_control("Tập dữ liệu", ["test", "val"], required=True, key="dash_split",
                                 format_func={"test": "Test (640 ảnh)", "val": "Validation (640 ảnh)"}.get)
    metrics = core.load_metrics(split)
    if not metrics:
        st.info(f"Chưa có `outputs/metrics/*_{split}.json`: chạy các notebook train trước.")
        return
    order = [m.label for m in core.MODELS if m.key in metrics]
    if split == "val":
        st.caption("CNN + XGBoost không có số liệu riêng trên validation (validation dùng để dừng sớm và chọn "
                   "tham số XGBoost).")
    frame = core.metrics_frame(metrics)

    st.markdown("#### Các chỉ số tổng")
    show = ["Mô hình", "n"] + list(core.METRIC_LABELS.values())
    help_ = {"Accuracy": "Tỉ lệ ảnh đoán đúng.",
             "Balanced accuracy": "Trung bình recall của 4 lớp: không bị lớp đông ảnh lấn át.",
             "Macro-F1": "Trung bình F1 của 4 lớp.",
             "QWK": "Quadratic weighted kappa: phạt nặng hơn khi đoán lệch xa giai đoạn (Non ↔ Moderate).",
             "MCC": "Matthews correlation coefficient, đa lớp.",
             "ROC-AUC": "ROC-AUC one-vs-rest, trung bình 4 lớp."}
    st.dataframe(frame[show], hide_index=True, column_config={
        "n": st.column_config.NumberColumn("Số ảnh", format="%d"),
        **{k: st.column_config.NumberColumn(k, format="%.3f", help=v) for k, v in help_.items()}})

    st.markdown("#### Khoảng tin cậy 95% (bootstrap)")
    st.caption("Chấm: giá trị đo được. Vạch: khoảng tin cậy 95%. Hai khoảng chồng nhau nhiều thì chưa đủ bằng "
               "chứng để nói mô hình nào tốt hơn.")
    ci_metrics = [m for m in ("Accuracy", "Balanced accuracy", "Macro-F1") if frame[f"{m} low"].notna().any()]
    if ci_metrics:
        lo = float(np.floor(min(frame[f"{m} low"].min() for m in ci_metrics) * 50) / 50)
        for m, col in zip(ci_metrics, st.columns(len(ci_metrics))):
            with col:
                st.altair_chart(charts.styled(charts.ci_dots(frame, m, order, lo)), theme=None, width="stretch")

    st.markdown("#### Theo từng lớp")
    field = st.segmented_control("Chỉ số", ["recall", "precision", "f1-score"], required=True, key="dash_field")
    pc = core.per_class_frame(metrics, field)
    n_of = pc.groupby("Lớp")["n"].first().to_dict()
    pc["Lớp"] = pc["Lớp"].map(lambda c: f"{c} (n={n_of[c]})")
    st.altair_chart(charts.styled(charts.class_metric_heatmap(
        pc, field, [f"{c} (n={n_of[c]})" for c in CLASS_ORDER], order)), theme=None, width="content")
    st.caption("Lớp Moderate chỉ có vài ảnh trong mỗi tập: một ảnh sai làm recall của nó tụt hơn 10 điểm.")

    preds = core.load_predictions(split)
    if preds:
        st.markdown("#### Ma trận nhầm lẫn")
        st.caption("Mỗi hàng là một lớp thật, chia theo tỉ lệ của hàng (hàng cộng lại 100%). Rê chuột để xem số ảnh.")
        keys = [m.key for m in core.MODELS if m.key in preds]
        for i in range(0, len(keys), 2):
            for key, col in zip(keys[i:i + 2], st.columns(2)):
                y, p = preds[key]
                acc = float((p.argmax(1) == y).mean())
                with col:
                    st.altair_chart(charts.styled(charts.confusion_heatmap(
                        core.confusion_frame(y, p), CLASS_ORDER,
                        f"{core.SPECS[key].label} · accuracy {acc:.3f}")), theme=None, width="content")
        mc = core.mcnemar_frame(preds)
        if len(mc):
            st.markdown("#### Kiểm định McNemar giữa các cặp mô hình")
            st.caption("Chỉ đếm những ảnh mà hai mô hình bất đồng. p (Holm) đã hiệu chỉnh cho số cặp so sánh; "
                       "p < 0.05 mới coi là khác biệt có ý nghĩa.")
            mc = mc.rename(columns={"Chỉ A đúng": "Chỉ mô hình đầu đúng", "Chỉ B đúng": "Chỉ mô hình sau đúng"})
            st.dataframe(mc, hide_index=True, column_config={
                "p": st.column_config.NumberColumn(format="%.3g"),
                "p (Holm)": st.column_config.NumberColumn(format="%.3g")})

    st.markdown("#### Quá trình train")
    keys = [k for k in core.TRAINING_LOGS if not core.training_curves(k).empty]
    if keys:
        if st.session_state.get("dash_curve") not in keys:
            st.session_state["dash_curve"] = keys[0]
        key = st.segmented_control("Mô hình", keys, required=True, key="dash_curve",
                                   format_func=lambda k: core.SPECS[k].label)
        curves = core.training_curves(key)
        stages = curves.drop_duplicates("stage")[["epoch", "stage"]]
        starts = [(int(e), s) for e, s in stages.iloc[1:].itertuples(index=False)]  # later stages only
        last = curves[(curves["stage"] == curves["stage"].iloc[-1]) & (curves["metric"] == "loss")
                      & (curves["set"] == "val")]
        kept = int(last.loc[last["value"].idxmin(), "epoch"])  # fit_best keeps the lowest val_loss epoch
        c1, c2 = st.columns(2)
        for metric, col, title in (("loss", c1, "Loss (thấp hơn là tốt)"), ("accuracy", c2, "Accuracy")):
            with col:
                st.altair_chart(charts.styled(charts.training_chart(
                    curves[curves["metric"] == metric], metric, title, starts, kept)), theme=None, width="stretch")
        text = f"Vạch liền: epoch {kept}, có val_loss thấp nhất"
        if starts:
            text = (f"Epoch 1–{starts[0][0] - 1}: chỉ train phần head trên đặc trưng ImageNet (backbone đóng băng). "
                    f"Vạch đứt: bắt đầu fine-tune block cuối (epoch {starts[0][0]}). "
                    + text + " của giai đoạn fine-tune")
        st.caption(text + ": trọng số của epoch này được giữ lại. CNN + XGBoost dùng lại CNN ở trên, "
                          "XGBoost không train theo epoch.")

    with st.expander("Cách chọn cấu hình (chỉ dùng tập validation)"):
        sel = core.selection_tables()
        names = {"cnn": "CNN: thử augmentation và class weight", "resnet50": "ResNet50: kích thước ảnh và kiểu head",
                 "vgg16": "VGG16: kích thước ảnh và kiểu head", "cnn_xgb": "XGBoost: tham số đã chọn"}
        for k, df in sel.items():
            st.markdown(f"**{names.get(k, k)}**")
            st.dataframe(df, hide_index=True)

    with st.expander("Độ tin cậy của heatmap (T07, T08, T09)"):
        xs = xai_summary()
        if "gradcam" in xs:
            st.markdown("**Grad-CAM và Grad-CAM++ trên ResNet50, VGG16** (`outputs/xai/gradcam/summary.csv`)")
            st.caption("sanity: Spearman ρ giữa heatmap trước và sau khi xáo trộn trọng số, gần 0 là tốt. "
                       "class sensitivity: ρ giữa heatmap lớp dự đoán và lớp đứng thứ hai, thấp là tốt.")
            st.dataframe(xs["gradcam"], hide_index=True)
        if "hybrid" in xs:
            st.markdown("**SHAP-CAM và Eigen-CAM trên CNN + XGBoost** (`xai_hybrid/outputs/faithfulness.json`)")
            st.dataframe(xs["hybrid"], hide_index=True)
            st.dataframe(xs["hybrid_tests"], hide_index=True)
        st.caption("Chi tiết cách đo và cách đọc: `docs/XAI.md`.")

    st.info("**Đọc các con số này thế nào.** Bộ dữ liệu không có mã bệnh nhân nên chỉ chia được theo từng ảnh: "
            "các lát cắt của cùng một người có thể nằm ở cả train lẫn test, nên độ chính xác ở đây có thể cao hơn "
            "thực tế với bệnh nhân mới. Lớp Moderate chỉ có 7 ảnh test. Xem `docs/LIMITATIONS.md`.")


# ------------------------------------------------------------------------------------------------- navigation
PAGES = {
    "predict": st.Page(page_predict, title="Dự đoán", icon="🔎", url_path="du-doan", default=True),
    "xai": st.Page(page_xai, title="Vùng mô hình dựa vào", icon="🔥", url_path="heatmap"),
    "dashboard": st.Page(page_dashboard, title="Kết quả sau train", icon="📊", url_path="ket-qua"),
}
# Widgets of a page lose their value when another page is shown; writing the keys back every run keeps the
# user's choices (Streamlit's documented workaround). Their defaults are set here, not in the widget calls.
DEFAULTS = {"xai_target": "pred", "xai_compare": False, "xai_strength": 0.65, "dash_split": "test",
            "dash_field": "recall"}
for _k in ("xai_img", "xai_cls", "xai_cls_model", "dash_curve", *DEFAULTS):
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]
    elif _k in DEFAULTS:
        st.session_state[_k] = DEFAULTS[_k]

nav = st.navigation(list(PAGES.values()), position="top")
models_, images_, errors_ = sidebar()
CTX = {"models": models_, "images": images_, "errors": errors_}
nav.run()
