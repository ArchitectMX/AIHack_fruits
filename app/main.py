"""Run from the repository root with python -m streamlit run app/main.py."""
import base64
import io
import os
import sqlite3
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st

from app import store
from app.nutrition import VALUES as NUTRITION, portion
from app.scenes import FRUITS, analyze, counts, preview, read_image

ROOT = Path(__file__).resolve().parents[1]
MODE = os.getenv("FRUITS_MODE", "model" if (ROOT / "ml/detector.py").exists() else "pretrained")
DB = Path(os.getenv("FRUITS_DB", store.DEFAULT_DB))
state = st.session_state


def date_label(scene):
    return datetime.fromisoformat(scene["created_at"]).astimezone().strftime("%d.%m.%Y · %H:%M")


def heading(text):
    st.html(f"<h1>{escape(text)}</h1>")


def download(data, label="Скачать CSV"):
    st.download_button(label, data or b"", file_name="fruits.csv", mime="text/csv",
                       disabled=not data, icon=":material/download:", width="stretch",
                       on_click="ignore")


def current_portion(scene, location):
    stored = scene.get("portion", {}).get("grams", {})
    grams = {}
    for name, count in counts(scene["detections"]).items():
        value = state.get(f'mass_{location}_{scene["id"]}_{name}', stored.get(name, 0))
        if count and value is not None and value > 0:
            grams[name] = value
    return portion(grams)


def current_filename(scene, location):
    original = Path(scene["filename"])
    name = state.get(f'name_{location}_{scene["id"]}', original.stem).strip()
    name = "".join("_" if ch in '<>:"/\\|?*' or ord(ch) < 32 else ch for ch in name)
    name = name.rstrip(". ") or original.stem
    return name + original.suffix


def editable_record(scene, location):
    return dict(scene, filename=current_filename(scene, location),
                portion=current_portion(scene, location))


def name_input(scene, location):
    st.text_input("Имя записи", value=Path(scene["filename"]).stem, max_chars=160,
                  key=f'name_{location}_{scene["id"]}')


def save_scene(scene, location):
    updated = editable_record(scene, location)
    if location == "history" or state.get("saved_id") == scene["id"]:
        store.update_portion(DB, scene["id"], updated["portion"], filename=updated["filename"])
    else:
        store.save(DB, updated)
    scene.update(updated)
    state.saved_id = scene["id"]


def download_preview(scene):
    buffer = io.BytesIO()
    preview(scene, True).save(buffer, format="PNG")
    st.download_button("Скачать фото с рамками", buffer.getvalue(),
                       file_name=Path(scene["filename"]).stem + "_result.png",
                       mime="image/png", icon=":material/image:", width="stretch",
                       on_click="ignore")


def nutrition(scene, location):
    amounts = counts(scene["detections"])
    stored = scene.get("portion", {}).get("grams", {})
    key = f'mass_{location}_{scene["id"]}'
    with st.container(border=True):
        st.markdown("#### КБЖУ по массе")
        st.caption("Введите общую массу съедобной части для каждого вида. "
                   "Расчёт обновится по справочным значениям на 100 г.")
        sources = []
        for name, title, _ in FRUITS.values():
            if not amounts[name]:
                continue
            st.number_input(f"{title} · масса, г", min_value=0,
                                    value=stored.get(name, 0), step=10, key=f"{key}_{name}")
            fdc = NUTRITION[name][0]
            sources.append(f"[{title}](https://fdc.nal.usda.gov/food-details/{fdc}/nutrients)")
        selected = current_portion(scene, location)
        if selected["grams"]:
            kcal, protein, fat, carbs = selected["totals"].values()
            summary = (f"{kcal:.1f} ккал · Белки {protein:.2f} г · "
                       f"Жиры {fat:.2f} г · Углеводы {carbs:.2f} г")
            st.write(summary.replace(".", ","))
        st.caption("USDA FoodData Central · " + " · ".join(sources))


def result(scene, show_boxes):
    with st.container(key="preview"):
        st.image(preview(scene, show_boxes), width="stretch", output_format="PNG")
    total = len(scene["detections"])
    heading(f"Фруктов на фото — {total}" if total else "Фрукты не обнаружены")
    amounts = counts(scene["detections"])
    items = [
        f'<div class="count-card{" zero" if not amounts[name] else ""}" '
        f'style="--fruit-color:{color}"><span>{title}</span><b>{amounts[name]}</b></div>'
        for name, title, color in FRUITS.values()
    ]
    st.html('<div class="counts">' + "".join(items) + "</div>")
    if total:
        titles = {"apple": "Яблоко", "banana": "Банан", "pear": "Груша", "orange": "Апельсин"}
        numbers = dict.fromkeys(titles, 0)
        rows = []
        for detection in scene["detections"]:
            name = detection["class_name"]
            numbers[name] += 1
            percent = detection["confidence"] * 100
            rows.append(
                f'<div class="confidence-row" role="row"><span role="cell">{titles[name]} {numbers[name]}</span>'
                f'<div class="confidence-cell" role="cell"><div class="confidence-track" role="meter" '
                f'aria-label="Уверенность" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{percent:.1f}">'
                f'<div class="confidence-fill" style="clip-path:inset(0 {100-percent:.2f}% 0 0)"></div></div>'
                f'<span class="confidence-value">{percent:.0f}%</span></div></div>')
        st.html('<div class="confidence-table" role="table" aria-label="Найденные фрукты">'
                '<div class="confidence-head" role="row"><span role="columnheader">Фрукт</span>'
                '<span role="columnheader">Уверенность</span></div>' + "".join(rows) + '</div>')


def result_controls(scene, location):
    key = f'{location}_{scene["id"]}'
    show_boxes = st.checkbox("Показать рамки", value=True,
                             key=f"boxes_{key}", disabled=not scene["detections"])
    if scene["detections"]:
        nutrition(scene, location)
    return show_boxes


def clear_upload():
    state.pop("result", None)
    state.pop("problem", None)


def intake():
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.html('<div class="brand">Фрукты на фото</div>')
        st.page_link(history_page, label="История", icon=":material/history:")
    photo, actions = st.columns([1.75, 1], gap="large")
    with actions, st.container(key="actions"):
        upload = st.file_uploader("Загрузить фото", ["jpg", "jpeg", "png"],
                                  label_visibility="collapsed", key="upload", on_change=clear_upload)
        if upload and "result" not in state and "problem" not in state:
            try:
                with st.spinner("Распознаём фрукты…"):
                    state.result = analyze(upload.getvalue(), upload.name, MODE)
            except ImportError as exc:
                state.problem = f"Не удалось подключить детектор. Проверьте установку по README. {exc}"
            except Exception as exc:
                # A failed prediction must not become a record with zero objects.
                state.problem = f"Не удалось обработать фото. {exc}"
        scene = state.get("result")
        if scene:
            name_input(scene, "upload")
            saved = state.get("saved_id") == scene["id"]
            updated = editable_record(scene, "upload")
            unchanged = saved and updated["portion"] == scene.get("portion") and updated["filename"] == scene["filename"]
            st.button("Сохранено" if unchanged else "Сохранить изменения" if saved else "Сохранить в историю", disabled=unchanged,
                         icon=":material/check:" if saved else ":material/bookmark_add:",
                         type="primary" if not unchanged else "secondary", width="stretch",
                         on_click=save_scene, args=(scene, "upload"))
            download(store.as_csv([updated]))
            download_preview(scene)
            show_boxes = result_controls(scene, "upload")
            st.caption(f'Модель · {scene["detector"]}')
            if scene["detector"] == "YOLO11n-COCO":
                st.caption("Базовая модель COCO распознаёт яблоки, бананы и апельсины. "
                           "Для груш подключите веса команды.")
        if "problem" in state:
            st.error(state.problem)
            if upload:
                st.button("Повторить", on_click=clear_upload)
    with photo:
        if scene:
            result(scene, show_boxes)
        elif upload:
            try:
                image = read_image(upload.getvalue())
                image.thumbnail((1100, 800))
                st.image(image, width="stretch")
            except ValueError:
                pass  # The upload error is already shown beside the file.
        else:
            icon = base64.b64encode((ROOT / "app/fruit.svg").read_bytes()).decode()
            st.html(f'<div class="empty"><img src="data:image/svg+xml;base64,{icon}" alt=""></div>')
            heading("Посчитайте фрукты на снимке")
            st.html('<div class="muted">Загрузите фото с яблоками, бананами, грушами или апельсинами.</div>')


@st.dialog("Результат", width="large")
def detail(key):
    scene = store.load(DB, key)
    st.text(f'{scene["filename"]}  ·  {date_label(scene)}  ·  {scene["detector"]}')
    photo, actions = st.columns([1.75, 1], gap="large")
    with actions:
        name_input(scene, "history")
        st.download_button("Скачать оригинал", scene["image"], file_name=scene["filename"],
                           icon=":material/image:", on_click="ignore")
        download(store.as_csv([editable_record(scene, "history")]))
        download_preview(scene)
        show_boxes = result_controls(scene, "history")
        st.button("Сохранить изменения", icon=":material/save:",
                  disabled=(current_portion(scene, "history") == scene.get("portion")
                            and current_filename(scene, "history") == scene["filename"]),
                  on_click=save_scene, args=(scene, "history"), width="stretch")
    with photo:
        result(scene, show_boxes)


def choose(key):
    if state["pick_" + key]:
        state.chosen.add(key)
    else:
        state.chosen.discard(key)


def gallery():
    st.page_link(home_page, label="К загрузке", icon=":material/arrow_back:")
    heading("История")
    records = store.history(DB)
    if not records:
        st.caption("Пока нет фотографий. После загрузки нажмите «Сохранить в историю».")
        return
    search_col, fruit_col, order_col = st.columns([1.3, 1, 1])
    search = search_col.text_input("Поиск по имени файла", key="history_search", icon=":material/search:")
    fruit = fruit_col.selectbox("Фрукты", [None, *FRUITS],
                                format_func=lambda c: "Все виды" if c is None else FRUITS[c][1], filter_mode=None)
    order = order_col.selectbox("Сортировка", ["Сначала новые", "Сначала старые"], filter_mode=None)
    with st.expander("Фильтр по дате"):
        start_col, end_col = st.columns(2)
        start = start_col.date_input("С даты", value=None, format="DD/MM/YYYY")
        end = end_col.date_input("По дату", value=None, format="DD/MM/YYYY")
    records = store.history(DB, search=search, class_id=fruit,
                            order="oldest" if order == "Сначала старые" else "newest")
    if start and end and start > end:
        st.warning("Начальная дата должна быть раньше конечной.")
        return
    records = [r for r in records
               if (not start or datetime.fromisoformat(r["created_at"]).astimezone().date() >= start)
               and (not end or datetime.fromisoformat(r["created_at"]).astimezone().date() <= end)]
    if not records:
        st.info("По выбранным условиям записей нет.")
        return
    if "chosen" not in state:
        state.chosen = set()
    ids = [r["id"] for r in records]
    state.chosen.intersection_update(ids)
    page_size = 9
    pages = (len(ids) + page_size - 1) // page_size
    page = st.selectbox("Страница", range(1, pages + 1), width=140, filter_mode=None) if pages > 1 else 1
    visible = ids[(page-1)*page_size:page*page_size]
    with st.container(horizontal=True, vertical_alignment="center"):
        all_selected = len(ids) == len(state.chosen)
        if st.button("Снять выбор" if all_selected else "Выбрать найденные"):
            state.chosen = set() if all_selected else set(ids)
            for key in visible:
                state["pick_" + key] = key in state.chosen
            st.rerun()
        chosen = [key for key in ids if key in state.chosen]
        with st.container(width=230):
            download(store.export(DB, chosen) if chosen else None,
                     f"Скачать CSV ({len(chosen)})" if chosen else "Скачать CSV")
    with st.container(key="gallery"):
        for i, key in enumerate(visible):
            if i % 3 == 0:
                columns = st.columns(3)
            with columns[i % 3], st.container(border=True):
                scene = store.load(DB, key)
                thumb = preview(scene, True)
                thumb.thumbnail((540, 350))
                st.image(thumb, width="stretch")
                st.html(f'<div class="filename">{escape(scene["filename"])}</div>')
                st.caption(date_label(scene))
                summary = " · ".join(f"{title} {scene['counts'][name]}" for name, title, _ in
                                     FRUITS.values() if scene["counts"][name])
                st.write(summary or "Фрукты не обнаружены")
                saved_portion = scene.get("portion", {})
                if saved_portion.get("grams"):
                    mass = sum(saved_portion["grams"].values())
                    st.caption(f'{mass:g} г · {saved_portion["totals"]["kcal"]:.1f} ккал')
                with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                    widget = "pick_" + key
                    if widget not in state:
                        state[widget] = key in state.chosen
                    st.checkbox("В CSV", key=widget, on_change=choose, args=(key,))
                    if st.button("Открыть", key="open_" + key):
                        detail(key)


st.set_page_config(page_title="Фрукты на фото", page_icon="🍐", layout="wide")
st.html(ROOT / "app/style.css")
home_page = st.Page(intake, title="Фрукты на фото", default=True)
history_page = st.Page(gallery, title="История", url_path="history")
page = st.navigation([home_page, history_page], position="hidden")
try:
    page.run()
except (sqlite3.Error, OSError, ValueError) as exc:
    st.error(f"Не удалось завершить операцию. {exc}")
